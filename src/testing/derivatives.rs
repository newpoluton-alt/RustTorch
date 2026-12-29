//! Tuple Jacobians and explicit-seed reverse-over-reverse checks.

use super::{
    GradcheckOptions, Kind, Result, Tensor, gradcheck, invalid, validate, validate_options,
};
use std::cell::OnceCell;

// Bound the total before flattening noncontiguous tensors or allocating a finite mask.
fn count<'a>(items: impl IntoIterator<Item = &'a Tensor>, limit: usize) -> Result<usize> {
    let mut total = 0usize;
    for item in items {
        if !item.defined() || item.numel() == 0 {
            return Err(invalid(
                "gradient checks require defined, nonempty components",
            ));
        }
        total = total
            .checked_add(item.numel())
            .filter(|&n| n <= limit && i64::try_from(n).is_ok())
            .ok_or_else(|| invalid("gradient-check tuple exceeds the Jacobian allocation limit"))?;
    }
    if total == 0 {
        return Err(invalid("gradient checks require at least one component"));
    }
    Ok(total)
}

fn pack<'a>(items: impl IntoIterator<Item = &'a Tensor>) -> Result<Tensor> {
    let parts = items
        .into_iter()
        .map(|item| {
            validate(item)?;
            Ok(item.f_reshape([-1])?)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Tensor::f_cat(&parts, 0)?)
}

// Use views to preserve the derivative graph from the flat Jacobian argument.
fn unpack(flat: &Tensor, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
    let mut offset = 0;
    inputs
        .iter()
        .map(|input| {
            let n = input.numel() as i64;
            let view = flat.f_narrow(0, offset, n)?.f_reshape(input.size())?;
            offset += n;
            Ok(view)
        })
        .collect()
}

/// Checks every input-output Jacobian block of a deterministic tensor function.
///
/// Each argument is treated as an independent variable. Inputs and outputs
/// must satisfy [`gradcheck`]'s CPU Float64 requirements. The budget counts
/// the product of the total input and output element counts. Output order
/// and individual shapes must remain fixed across evaluations.
///
/// ```
/// use rusttorch::{Tensor, testing::{gradcheck_many, GradcheckOptions}};
/// let x = Tensor::from_slice(&[0.2_f64, -0.5]);
/// let y = Tensor::from(1.3_f64);
/// gradcheck_many(
///     |a| Ok(vec![a[0].f_mul(&a[1])?, a[1].f_square()?]),
///     &[&x, &y], GradcheckOptions::default(),
/// )?;
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn gradcheck_many(
    function: impl Fn(&[Tensor]) -> Result<Vec<Tensor>>,
    inputs: &[&Tensor],
    options: GradcheckOptions,
) -> Result<()> {
    validate_options(options)?;
    let n = count(inputs.iter().copied(), options.max_jacobian_elements)?;
    let flat = crate::no_grad(|| pack(inputs.iter().copied()))?;
    let shapes = OnceCell::new();
    gradcheck(
        |arg| {
            let outputs = function(&unpack(arg, inputs)?)?;
            count(&outputs, options.max_jacobian_elements / n)?;
            let expected =
                shapes.get_or_init(|| outputs.iter().map(Tensor::size).collect::<Vec<_>>());
            if outputs
                .iter()
                .map(Tensor::size)
                .ne(expected.iter().cloned())
            {
                return Err(invalid(
                    "gradient-check output count or component shapes changed",
                ));
            }
            pack(&outputs)
        },
        &flat,
        options,
    )
}

/// Checks the Jacobian of the first derivatives with respect to inputs and seeds.
///
/// Supply one `grad_outputs` seed matching each output exactly. This differentiates
/// the input gradient of the sum of output-seed inner products. Run
/// [`gradcheck_many`] separately to check the original first derivatives.
/// For `n` input and `m` seed elements, the budget must admit `n * (n + m)`
/// entries. All tensors follow [`gradcheck`]'s CPU Float64 restrictions and the
/// operations must support double backward. Caller gradients are preserved.
///
/// ```
/// use rusttorch::{Tensor, testing::{gradgradcheck, GradcheckOptions}};
/// let x = Tensor::from_slice(&[0.2_f64, -0.5]);
/// let seed = Tensor::from_slice(&[0.7_f64, 0.1]);
/// gradgradcheck(
///     |a| Ok(vec![a[0].f_sin()?]),
///     &[&x], &[&seed], GradcheckOptions::default(),
/// )?;
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn gradgradcheck(
    function: impl Fn(&[Tensor]) -> Result<Vec<Tensor>>,
    inputs: &[&Tensor],
    grad_outputs: &[&Tensor],
    options: GradcheckOptions,
) -> Result<()> {
    validate_options(options)?;
    let n = count(inputs.iter().copied(), options.max_jacobian_elements)?;
    let max_seeds = (options.max_jacobian_elements / n).saturating_sub(n);
    let m = count(grad_outputs.iter().copied(), max_seeds)?;
    let flat = crate::no_grad(|| pack(inputs.iter().chain(grad_outputs).copied()))?;
    gradcheck(
        |arg| {
            // Numerical evaluations also need an inner gradient. On the analytical
            // pass both slices must remain attached to the outer Jacobian argument.
            let x = arg.f_narrow(0, 0, n as i64)?.f_set_requires_grad(true)?;
            let seeds = arg.f_narrow(0, n as i64, m as i64)?;
            let outputs = function(&unpack(&x, inputs)?)?;
            if outputs.len() != grad_outputs.len()
                || outputs
                    .iter()
                    .zip(grad_outputs)
                    .any(|(output, seed)| !output.defined() || output.size() != seed.size())
            {
                return Err(invalid("provide one matching gradient seed per output"));
            }
            let loss = pack(&outputs)?.f_mul(&seeds)?.f_sum(Kind::Double)?;
            if loss.requires_grad() {
                let gradient = Tensor::f_run_backward(&[loss], &[&x], true, true)?.remove(0);
                if gradient.defined() {
                    return Ok(gradient);
                }
            }
            Ok(x.f_zeros_like()?)
        },
        &flat,
        options,
    )
}
