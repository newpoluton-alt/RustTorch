//! Reverse derivative blocks and Hessian products for dense real tensors.

use super::{GradOptions, derivative_or_zero, invalid, jvp, prepare, real, reverse, same, scalar};
use crate::{Result, Tensor};

/// Query a tracked scalar loss, representing unused inputs by `None`.
/// Inputs still need to require gradients. No leaf buffers are updated.
///
/// ```
/// use rusttorch::{Tensor, autograd::grad_allow_unused};
/// let x = Tensor::from(1_f64).set_requires_grad(true);
/// let y = Tensor::from(2_f64).set_requires_grad(true);
/// let derivatives = grad_allow_unused(&x.f_square()?, &[&x, &y], Default::default())?;
/// assert!(derivatives[0].is_some() && derivatives[1].is_none());
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn grad_allow_unused(
    loss: &Tensor,
    inputs: &[&Tensor],
    options: GradOptions,
) -> Result<Vec<Option<Tensor>>> {
    Ok(reverse(loss, inputs, options)?
        .into_iter()
        .map(|g| g.defined().then_some(g))
        .collect())
}

fn row(loss: &Tensor, inputs: &[Tensor], create_graph: bool) -> Result<Vec<Tensor>> {
    if !loss.requires_grad() {
        return Ok(inputs
            .iter()
            .map(Tensor::f_zeros_like)
            .collect::<std::result::Result<_, _>>()?);
    }
    let grads = Tensor::f_run_backward(&[loss], inputs, true, create_graph)?;
    inputs
        .iter()
        .zip(grads)
        .map(|(input, g)| {
            if g.defined() {
                Ok(g)
            } else {
                Ok(input.f_zeros_like()?)
            }
        })
        .collect()
}

/// Return Jacobian blocks indexed by output and then input. Each block has
/// shape `output_shape + input_shape` and uses its input's dtype and device.
/// The closure runs once. Each output element costs one reverse traversal.
/// A disconnected pair has zero derivative. Both lists must be nonempty.
///
/// ```
/// use rusttorch::{Tensor, autograd::jacobian_many};
/// let x = Tensor::from_slice(&[1_f64, 2.]);
/// let y = Tensor::from(3_f64);
/// let blocks = jacobian_many(|args| Ok(vec![args[0].f_mul(&args[1])?]), &[&x,&y], false)?;
/// assert_eq!(blocks[0][0].size(), [2,2]);
/// assert!(blocks[0][1].f_equal(&x)?);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn jacobian_many(
    function: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
    inputs: &[&Tensor],
    create_graph: bool,
) -> Result<Vec<Vec<Tensor>>> {
    if inputs.is_empty() {
        return Err(invalid("inputs", "expected at least one tensor"));
    }
    crate::with_grad(|| {
        // A distinct view for each argument treats repeated input tensors as
        // independent variables while retaining links for higher derivatives.
        let xs = inputs
            .iter()
            .map(|input| {
                let tracked = prepare(input, create_graph)?;
                Ok(tracked.f_view_as(&tracked)?)
            })
            .collect::<Result<Vec<_>>>()?;
        let outputs = function(&xs)?;
        if outputs.is_empty() {
            return Err(invalid("outputs", "expected at least one tensor"));
        }
        let mut blocks = Vec::with_capacity(outputs.len());
        for output in outputs {
            real(&output)?;
            let flat = output.f_reshape([-1])?;
            let mut columns: Vec<Vec<Tensor>> = xs.iter().map(|_| Vec::new()).collect();
            for index in 0..flat.size()[0] {
                let gradients = row(&flat.f_select(0, index)?, &xs, create_graph)?;
                for (column, g) in columns.iter_mut().zip(gradients) {
                    column.push(g);
                }
            }
            let mut result = Vec::with_capacity(xs.len());
            for (input, grads) in xs.iter().zip(columns) {
                let mut shape = output.size();
                shape.extend(input.size());
                let block = if grads.is_empty() {
                    Tensor::f_zeros(shape.as_slice(), (input.kind(), input.device()))?
                } else {
                    Tensor::f_stack(&grads, 0)?.f_reshape(shape.as_slice())?
                };
                result.push(if create_graph {
                    block
                } else {
                    block.f_detach()?
                });
            }
            blocks.push(result);
        }
        Ok(blocks)
    })
}

/// Differentiate a scalar objective twice. Block `[i][j]` differentiates
/// gradient `i` with respect to input `j`. Linear and unused blocks are zero.
///
/// ```
/// use rusttorch::{Tensor, autograd::hessian_many};
/// let x = Tensor::from(2_f64);
/// let y = Tensor::from(3_f64);
/// let h = hessian_many(|args| Ok(args[0].f_mul(&args[1])?), &[&x,&y], false)?;
/// assert_eq!(h[0][1].double_value(&[]), 1.);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn hessian_many(
    function: impl FnOnce(&[Tensor]) -> Result<Tensor>,
    inputs: &[&Tensor],
    create_graph: bool,
) -> Result<Vec<Vec<Tensor>>> {
    jacobian_many(
        |xs| {
            let loss = function(xs)?;
            scalar(&loss)?;
            row(&loss, xs, true)
        },
        inputs,
        create_graph,
    )
}

/// Return the objective and its Hessian-vector product without allocating a
/// Hessian. This uses a JVP of the gradient and needs higher-order support.
/// The direction is held fixed. See [`vhp`] for the opposite contraction.
///
/// ```
/// use rusttorch::{Tensor, autograd::hvp};
/// let (value, product) = hvp(|t| Ok(t.f_square()?), &Tensor::from(3_f64), &Tensor::from(2_f64), false)?;
/// assert_eq!(value.double_value(&[]), 9.);
/// assert_eq!(product.double_value(&[]), 4.);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn hvp(
    function: impl FnOnce(&Tensor) -> Result<Tensor>,
    input: &Tensor,
    direction: &Tensor,
    create_graph: bool,
) -> Result<(Tensor, Tensor)> {
    crate::with_grad(|| {
        let mut objective = None;
        let (_, product) = jvp(
            |x| {
                let loss = function(x)?;
                scalar(&loss)?;
                let first = derivative_or_zero(&loss, x, true, true)?;
                objective = Some(if create_graph { loss } else { loss.f_detach()? });
                Ok(first)
            },
            input,
            direction,
            create_graph,
        )?;
        Ok((
            objective.expect("jvp evaluates the objective once"),
            product,
        ))
    })
}

/// Compute a vector-Hessian product using two reverse traversals.
/// The function must return a scalar. The result also includes that scalar.
///
/// ```
/// use rusttorch::{Tensor, autograd::vhp};
/// let (_, product) = vhp(|t| Ok(t.f_square()?), &Tensor::from(3_f64), &Tensor::from(2_f64), false)?;
/// assert_eq!(product.double_value(&[]), 4.);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn vhp(
    function: impl FnOnce(&Tensor) -> Result<Tensor>,
    input: &Tensor,
    direction: &Tensor,
    create_graph: bool,
) -> Result<(Tensor, Tensor)> {
    same(input, direction, "direction")?;
    crate::with_grad(|| {
        let x = prepare(input, create_graph)?;
        let loss = function(&x)?;
        scalar(&loss)?;
        let gradient = derivative_or_zero(&loss, &x, true, true)?;
        let contraction = gradient.f_mul(&direction.f_detach()?)?.f_sum(x.kind())?;
        let product = derivative_or_zero(&contraction, &x, create_graph, create_graph)?;
        if create_graph {
            Ok((loss, product))
        } else {
            Ok((loss.f_detach()?, product.f_detach()?))
        }
    })
}
