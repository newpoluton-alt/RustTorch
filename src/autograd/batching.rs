use super::invalid;
use crate::{Result, Tensor};

fn axis(index: i64, rank: usize) -> Result<i64> {
    let n = rank as i64;
    if index < -n || index >= n {
        return Err(invalid("axis", "batch dimension is out of range"));
    }
    Ok(if index < 0 { index + n } else { index })
}

/// Apply a pure tensor function once over one shared batch dimension.
///
/// Requires `native-runtime`. Pair each input with a mapped axis or `None`
/// for an argument shared by all examples. Supply one output axis per tensor.
/// Negative axes count from the end. Mapped axes must have the same size.
/// A constant output is expanded across the batch. The closure runs once on
/// the calling thread under LibTorch's batching dispatcher. Do not retain
/// intermediate batched tensors or move them to other threads. Use deterministic
/// kernels with native batching rules. Randomness policies and arbitrary
/// Python object trees are outside this interface.
///
/// ```
/// use rusttorch::{Tensor, autograd::vmap};
/// let items = Tensor::from_slice(&[1_f32, 2., 3., 4.]).reshape([2, 2]);
/// let weights = Tensor::from_slice(&[0.5_f32, 2.]);
/// let scores = vmap(|args| Ok(vec![args[0].f_dot(&args[1])?]),
///     &[(&items, Some(0)), (&weights, None)], &[0])?;
/// assert_eq!(Vec::<f32>::try_from(&scores[0])?, [4.5, 9.5]);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn vmap(
    function: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
    inputs: &[(&Tensor, Option<i64>)],
    out_dims: &[i64],
) -> Result<Vec<Tensor>> {
    if out_dims.is_empty() {
        return Err(invalid("out_dims", "expected at least one output"));
    }
    let mut count = None;
    let mut axes = Vec::with_capacity(inputs.len());
    for &(input, mapped) in inputs {
        if !input.defined() || input.is_sparse() || input.dim() > 64 {
            return Err(invalid("inputs", "expected defined dense tensors"));
        }
        let dim = mapped.map(|index| axis(index, input.dim())).transpose()?;
        if let Some(dim) = dim {
            // Validate that this tensor has a rectangular shape before the
            // infallible size query. Reading a scalar out of the shape tensor
            // would invoke aten::item inside an enclosing vmap.
            let _ = input.f_internal_shape_as_tensor()?;
            let n = input.size()[dim as usize];
            if count.is_some_and(|size| size != n) {
                return Err(invalid(
                    "inputs",
                    "mapped dimensions must have equal length",
                ));
            }
            count = Some(n);
        }
        axes.push(dim);
    }
    let count =
        count.ok_or_else(|| invalid("inputs", "at least one mapped dimension is required"))?;
    crate::native::with_batch_level(|level| {
        let batched = inputs
            .iter()
            .zip(axes)
            .map(|((input, _), dim)| match dim {
                Some(index) => Ok(input.f_internal_add_batch_dim(index, level)?),
                None => Ok(input.shallow_clone()),
            })
            .collect::<Result<Vec<_>>>()?;
        let outputs = function(&batched)?;
        if outputs.len() != out_dims.len() {
            return Err(invalid("out_dims", "expected one batch axis per output"));
        }
        outputs
            .iter()
            .zip(out_dims)
            .map(|(output, &dim)| {
                if !output.defined() || output.is_sparse() || output.dim() >= 64 {
                    return Err(invalid("output", "expected a defined dense tensor"));
                }
                let out = axis(dim, output.dim() + 1)?;
                // Legacy removal expands unbatched constants with trailing
                // broadcasting. Insert the mapped dimension at the front
                // first, then move it to the caller's requested position.
                let front = output.f_internal_remove_batch_dim(level, count, 0)?;
                Ok(if out == 0 {
                    front
                } else {
                    front.f_movedim_int(0, out)?
                })
            })
            .collect()
    })
}
