//! Differentiate calculations without changing parameter `.grad()` buffers.
//!
//! Use [`grad`] for a scalar objective, [`vjp`] for sensitivities to a weighted
//! output, [`jvp`] for a directional derivative, and [`jacobian`] or [`hessian`]
//! when you need every derivative entry. The default JVP uses two reverse
//! passes. The optional `native-runtime` feature adds `forward_jvp` and
//! `forward_jvp_many` using native forward AD. Inputs are dense real tensors.
//!
//! ```
//! use rusttorch::{Tensor, Kind, autograd::{grad, GradOptions}};
//! let x = Tensor::from_slice(&[2_f64, 3.]).set_requires_grad(true);
//! let loss = x.f_square()?.f_sum(Kind::Double)?;
//! let derivative = grad(&loss, &[&x], GradOptions::default())?;
//! assert_eq!(Vec::<f64>::try_from(&derivative[0])?, [4., 6.]);
//! assert!(!x.grad().defined());
//! # Ok::<(), rusttorch::RustTorchError>(())
//! ```

use crate::{Kind, Result, RustTorchError, Tensor};

#[cfg(feature = "native-runtime")]
pub use crate::native::callbacks::{GradientHook, custom_backward, register_hook};
mod checkpoint;
pub use checkpoint::{ActivationCheckpoint, activation_checkpoint};
mod transforms;
pub use transforms::{grad_allow_unused, hessian_many, hvp, jacobian_many, vhp};
#[cfg(feature = "native-runtime")]
mod batching;
#[cfg(feature = "native-runtime")]
pub use batching::vmap;

/// Controls graph lifetime for [`grad`] and [`vjp`].
///
/// Enable `create_graph` when differentiating the returned derivative again.
/// Enable `retain_graph` when another derivative will reuse the same forward
/// calculation. Creating a derivative graph also retains the forward graph.
///
/// ```
/// let options = rusttorch::autograd::GradOptions { create_graph: true,
///     ..Default::default() };
/// assert!(options.create_graph);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GradOptions {
    /// Retain the forward graph for another gradient query.
    pub retain_graph: bool,
    /// Record derivative operations for higher-order differentiation.
    pub create_graph: bool,
}

/// Returns the derivatives of a scalar loss with respect to each input.
///
/// Inputs must already require gradients and participate in the loss. Unused
/// inputs return an error; functional [`jacobian`] and [`hessian`] instead
/// materialize their mathematically zero entries. This does not populate or
/// clear input `.grad()` buffers. See the module example for a scalar objective.
pub fn grad(loss: &Tensor, inputs: &[&Tensor], options: GradOptions) -> Result<Vec<Tensor>> {
    grad_allow_unused(loss, inputs, options)?
        .into_iter()
        .map(|gradient| {
            gradient.ok_or_else(|| invalid("inputs", "an input does not participate in the loss"))
        })
        .collect()
}

fn reverse(loss: &Tensor, inputs: &[&Tensor], options: GradOptions) -> Result<Vec<Tensor>> {
    scalar(loss)?;
    if inputs.is_empty() {
        return Err(invalid("inputs", "at least one input is required"));
    }
    for input in inputs {
        tracked(input)?;
    }
    if !loss.requires_grad() {
        return Err(invalid("loss", "the loss has no recorded gradient graph"));
    }
    let values = Tensor::f_run_backward(
        &[loss],
        inputs,
        options.retain_graph || options.create_graph,
        options.create_graph,
    )?;
    Ok(values)
}

/// Computes a vector-Jacobian product for one tracked input.
///
/// The cotangent must match the output shape, dtype and device. It is treated
/// as a fixed seed: its own gradient graph is detached. Enable `create_graph`
/// to differentiate the result with respect to the input again.
///
/// ```
/// use rusttorch::{Tensor, autograd::{vjp, GradOptions}};
/// let x = Tensor::from_slice(&[2_f64, 3.]).set_requires_grad(true);
/// let weights = Tensor::from_slice(&[1_f64, 2.]);
/// let sensitivity = vjp(&x.f_square()?, &x, &weights, GradOptions::default())?;
/// assert_eq!(Vec::<f64>::try_from(&sensitivity)?, [4., 12.]);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn vjp(
    output: &Tensor,
    input: &Tensor,
    cotangent: &Tensor,
    options: GradOptions,
) -> Result<Tensor> {
    Ok(vjp_many(&[output], &[input], &[cotangent], options)?.remove(0))
}

/// Compute the vector-Jacobian product of several outputs in one backward pass.
///
/// Each output has its own fixed cotangent of the same shape, kind and device.
/// Outputs must share a device. Contributions from shared subgraphs add up.
/// Results follow input order. As with [`grad`], each input must be tracked and
/// participate in at least one of the outputs.
///
/// ```
/// use rusttorch::{Tensor, autograd::vjp_many};
/// let x = Tensor::from(2_f64).set_requires_grad(true);
/// let y = Tensor::from(3_f64).set_requires_grad(true);
/// let gradients = vjp_many(&[&x.f_mul(&y)?, &x.f_square()?], &[&x, &y],
///     &[&Tensor::from(1_f64), &Tensor::from(2_f64)], Default::default())?;
/// assert_eq!(gradients[0].double_value(&[]), 11.);
/// assert_eq!(gradients[1].double_value(&[]), 2.);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn vjp_many(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    cotangents: &[&Tensor],
    options: GradOptions,
) -> Result<Vec<Tensor>> {
    if outputs.len() != cotangents.len() {
        return Err(invalid(
            "outputs",
            "provide at least one output and one cotangent per output",
        ));
    }
    let mut total: Option<Tensor> = None;
    for (&output, &seed) in outputs.iter().zip(cotangents) {
        same(output, seed, "cotangent")?;
        if output.device() != outputs[0].device() {
            return Err(invalid("outputs", "all outputs must share a device"));
        }
        let contribution = output.f_mul(&seed.f_detach()?)?.f_sum(output.kind())?;
        total = Some(match total {
            Some(previous) => previous.f_add(&contribution)?,
            None => contribution,
        });
    }
    let loss = total.ok_or_else(|| invalid("outputs", "at least one output is required"))?;
    grad(&loss, inputs, options)
}

/// Returns a function value and its directional derivative along `tangent`.
///
/// Evaluates the function once, then uses two reverse passes. Unlike a native
/// forward-mode implementation this requires double-backward support for the
/// chosen operators. Constant functions return a zero derivative. The tangent
/// is a fixed seed. With `create_graph`, an already tracked input stays connected
/// to results that depend on it; constant derivatives may have no graph.
/// Otherwise both outputs are detached.
///
/// ```
/// use rusttorch::{Tensor, autograd::jvp};
/// let x = Tensor::from_slice(&[2_f64, 3.]);
/// let direction = Tensor::from_slice(&[0.5_f64, -1.]);
/// let (value, derivative) = jvp(|x| Ok(x.f_square()?), &x, &direction, false)?;
/// assert_eq!(Vec::<f64>::try_from(&value)?, [4., 9.]);
/// assert_eq!(Vec::<f64>::try_from(&derivative)?, [2., -6.]);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn jvp(
    function: impl FnOnce(&Tensor) -> Result<Tensor>,
    input: &Tensor,
    tangent: &Tensor,
    create_graph: bool,
) -> Result<(Tensor, Tensor)> {
    same(input, tangent, "tangent")?;
    let x = prepare(input, create_graph)?;
    let output = function(&x)?;
    real(&output)?;
    let seed = output.f_zeros_like()?.f_set_requires_grad(true)?;
    let weighted = output.f_mul(&seed)?.f_sum(output.kind())?;
    let first = derivative_or_zero(&weighted, &x, true, true)?;
    let contracted = first.f_mul(&tangent.f_detach()?)?.f_sum(x.kind())?;
    let result = derivative_or_zero(&contracted, &seed, create_graph, create_graph)?;
    if create_graph {
        Ok((output, result))
    } else {
        Ok((output.f_detach()?, result.f_detach()?))
    }
}

/// Evaluate a function once with native forward-mode automatic differentiation.
///
/// Enable the `native-runtime` feature. The dense real primal and tangent must
/// match in shape, dtype and device. An independent result has zero tangent.
/// Unpacking keeps reverse-mode history when gradients are enabled. A single
/// process-wide level is supported. Nested or concurrent calls return errors,
/// and leaving the closure clears the dual level even during panic unwinding.
///
/// ```
/// use rusttorch::{Tensor, autograd::forward_jvp};
/// let x = Tensor::from_slice(&[2_f64, 3.]);
/// let dx = Tensor::from_slice(&[0.5_f64, -1.]);
/// let (y, dy) = forward_jvp(|t| Ok(t.f_square()?), &x, &dx)?;
/// assert_eq!(Vec::<f64>::try_from(&dy)?, [2., -6.]);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[cfg(feature = "native-runtime")]
pub fn forward_jvp(
    function: impl FnOnce(&Tensor) -> Result<Tensor>,
    input: &Tensor,
    tangent: &Tensor,
) -> Result<(Tensor, Tensor)> {
    same(input, tangent, "tangent")?;
    crate::native::with_level(|level| {
        let dual = Tensor::f_internal_make_dual(input, tangent, level)?;
        unpack(&function(&dual)?, level)
    })
}

#[cfg(feature = "native-runtime")]
fn unpack(output: &Tensor, level: i64) -> Result<(Tensor, Tensor)> {
    real(output)?;
    let (value, derivative) = Tensor::f_internal_unpack_dual(output, level)?;
    let derivative = if derivative.defined() {
        derivative
    } else {
        value.f_zeros_like()?
    };
    Ok((value, derivative))
}

/// Evaluate a function of several tensors with one tangent per input.
///
/// Enable `native-runtime`. Inputs may differ in shape. Each tangent must
/// match its associated input exactly in shape, kind and device. The function
/// runs once inside one dual level and returns a nonempty list of outputs.
/// The returned lists give their values and derivatives in the same order.
///
/// ```
/// use rusttorch::{Tensor, autograd::forward_jvp_many};
/// let (values, derivatives) = forward_jvp_many(
///     |xs| Ok(vec![xs[0].f_mul(&xs[1])?, xs[0].f_add(&xs[1])?]),
///     &[&Tensor::from(2_f64), &Tensor::from(3_f64)],
///     &[&Tensor::from(1_f64), &Tensor::from(2_f64)])?;
/// assert_eq!(values[0].double_value(&[]), 6.);
/// assert_eq!(derivatives[0].double_value(&[]), 7.);
/// assert_eq!(derivatives[1].double_value(&[]), 3.);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[cfg(feature = "native-runtime")]
pub fn forward_jvp_many(
    function: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
    inputs: &[&Tensor],
    tangents: &[&Tensor],
) -> Result<(Vec<Tensor>, Vec<Tensor>)> {
    if inputs.is_empty() || inputs.len() != tangents.len() {
        return Err(invalid(
            "inputs",
            "provide at least one input and one tangent per input",
        ));
    }
    for (input, tangent) in inputs.iter().zip(tangents) {
        same(input, tangent, "tangent")?;
    }
    crate::native::with_level(|level| {
        let duals = inputs
            .iter()
            .zip(tangents)
            .map(|(input, tangent)| Tensor::f_internal_make_dual(input, tangent, level))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let outputs = function(&duals)?;
        if outputs.is_empty() {
            return Err(invalid("outputs", "at least one output is required"));
        }
        outputs
            .iter()
            .map(|output| unpack(output, level))
            .collect::<Result<Vec<_>>>()
            .map(|pairs| pairs.into_iter().unzip())
    })
}

/// Materializes the Jacobian with shape `output.shape + input.shape`.
///
/// The function is evaluated once. One reverse pass per output element gives
/// explicit derivatives for small functions, sensitivity analysis and tests.
/// For large outputs, use [`jvp`] or [`vjp`] to avoid allocating the full matrix.
/// Constant or unused input components have zero derivatives.
///
/// ```
/// use rusttorch::{Tensor, autograd::jacobian};
/// let x = Tensor::from_slice(&[2_f64, 3.]);
/// let matrix = jacobian(|x| Ok(x.f_square()?), &x, false)?;
/// assert_eq!(matrix.size(), [2, 2]);
/// assert_eq!(matrix.double_value(&[1, 1]), 6.0);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn jacobian(
    function: impl FnOnce(&Tensor) -> Result<Tensor>,
    input: &Tensor,
    create_graph: bool,
) -> Result<Tensor> {
    let x = prepare(input, create_graph)?;
    let output = function(&x)?;
    real(&output)?;
    let mut shape = output.size();
    shape.extend(x.size());
    if output.numel() == 0 {
        return Ok(Tensor::f_zeros(shape.as_slice(), (x.kind(), x.device()))?);
    }
    let flat = output.f_reshape([-1])?;
    // ponytail: one reverse pass per output; use JVP/VJP when a full Jacobian is too large.
    let rows = (0..output.numel())
        .map(|index| {
            let item = flat.f_select(0, index as i64)?;
            derivative_or_zero(
                &item,
                &x,
                index + 1 < output.numel() || create_graph,
                create_graph,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let result = Tensor::f_stack(&rows, 0)?.f_reshape(shape.as_slice())?;
    if create_graph {
        Ok(result)
    } else {
        Ok(result.f_detach()?)
    }
}

/// Computes the Hessian of a scalar function with shape `input.shape + input.shape`.
///
/// This differentiates a gradient using [`jacobian`], so the operators must
/// support double backward. Linear and constant functions yield zero matrices.
///
/// ```
/// use rusttorch::{Tensor, Kind, autograd::hessian};
/// let x = Tensor::from_slice(&[2_f64, 3.]);
/// let matrix = hessian(|x| Ok(x.f_pow_tensor_scalar(3)?.f_sum(Kind::Double)?), &x, false)?;
/// assert_eq!(matrix.double_value(&[0, 0]), 12.0);
/// assert_eq!(matrix.double_value(&[1, 1]), 18.0);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn hessian(
    function: impl FnOnce(&Tensor) -> Result<Tensor>,
    input: &Tensor,
    create_graph: bool,
) -> Result<Tensor> {
    jacobian(
        |x| {
            let loss = function(x)?;
            scalar(&loss)?;
            derivative_or_zero(&loss, x, true, true)
        },
        input,
        create_graph,
    )
}

/// Uses `value` in the forward pass and `surrogate` for all recorded derivatives.
///
/// This composes a custom derivative from ordinary tensor operations without
/// Python hooks. For a straight-through rounding estimator, pass `x.round()`
/// as the value and `x` as the surrogate. Both tensors must have matching dense
/// real metadata; the surrogate must be finite to make its zero-valued correction
/// exact. The value's own gradient graph is intentionally detached.
///
/// ```
/// use rusttorch::{Tensor, Kind, autograd::{with_surrogate_gradient, grad, GradOptions}};
/// let x = Tensor::from_slice(&[0.2_f32, 1.7]).set_requires_grad(true);
/// let rounded = with_surrogate_gradient(&x.f_round()?, &x)?;
/// assert_eq!(Vec::<f32>::try_from(&rounded)?, [0., 2.]);
/// let derivative = grad(&rounded.f_sum(Kind::Float)?, &[&x], GradOptions::default())?;
/// assert_eq!(Vec::<f32>::try_from(&derivative[0])?, [1., 1.]);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn with_surrogate_gradient(value: &Tensor, surrogate: &Tensor) -> Result<Tensor> {
    same(value, surrogate, "surrogate")?;
    if surrogate.f_isfinite()?.f_all()?.f_int64_value(&[])? == 0 {
        return Err(invalid(
            "surrogate",
            "must be finite to preserve the forward value",
        ));
    }
    Ok(value
        .f_detach()?
        .f_add(&surrogate.f_sub(&surrogate.f_detach()?)?)?)
}

fn derivative_or_zero(loss: &Tensor, input: &Tensor, keep: bool, create: bool) -> Result<Tensor> {
    if !loss.requires_grad() {
        return Ok(input.f_zeros_like()?);
    }
    let gradient = Tensor::f_run_backward(&[loss], &[input], keep, create)?.remove(0);
    if gradient.defined() {
        Ok(gradient)
    } else {
        Ok(input.f_zeros_like()?)
    }
}

fn prepare(input: &Tensor, create_graph: bool) -> Result<Tensor> {
    real(input)?;
    if create_graph && input.requires_grad() {
        Ok(input.shallow_clone())
    } else {
        Ok(input.f_detach()?.f_set_requires_grad(true)?)
    }
}

fn tracked(input: &Tensor) -> Result<()> {
    real(input)?;
    if !input.requires_grad() {
        return Err(invalid(
            "input",
            "must require gradients before the forward pass",
        ));
    }
    Ok(())
}
fn scalar(input: &Tensor) -> Result<()> {
    real(input)?;
    if !input.size().is_empty() {
        return Err(invalid("loss", "expected a scalar; reduce the loss first"));
    }
    Ok(())
}
fn real(input: &Tensor) -> Result<()> {
    if !input.defined() {
        return Err(invalid("tensor", "must be defined"));
    }
    if !matches!(
        input.kind(),
        Kind::Float | Kind::Double | Kind::Half | Kind::BFloat16
    ) || input.is_sparse()
    {
        return Err(invalid(
            "tensor",
            "expected a dense real floating-point tensor",
        ));
    }
    // A fallible strided operation rejects compressed sparse/other unsupported layouts.
    let _ = input.f_as_strided([0], [1], None)?;
    Ok(())
}
fn same(input: &Tensor, other: &Tensor, name: &'static str) -> Result<()> {
    real(input)?;
    real(other)?;
    if input.size() != other.size()
        || input.kind() != other.kind()
        || input.device() != other.device()
    {
        return Err(invalid(name, "shape, dtype and device must match"));
    }
    Ok(())
}
fn invalid(field: &'static str, reason: &str) -> RustTorchError {
    RustTorchError::InvalidConfiguration {
        field,
        reason: reason.into(),
    }
}
