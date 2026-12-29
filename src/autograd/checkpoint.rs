//! Explicit block recomputation with a Rust-owned, single-use reverse pass.
//! Reference behavior: torch.utils.checkpoint.checkpoint, torch/utils/checkpoint.py,
//! PyTorch v2.13.0 (cf30153c4c131c8164ee7798e5022d810682e2cb).

use super::{GradOptions, invalid, real, vjp_many};
use crate::{Device, Kind, Result, Tensor, no_grad, with_grad};

struct Metadata {
    shape: Vec<i64>,
    kind: Kind,
    device: Device,
}

impl Metadata {
    fn check(&self, value: &Tensor) -> Result<()> {
        real(value)?;
        if self.shape != value.size() || self.kind != value.kind() || self.device != value.device()
        {
            return Err(invalid(
                "checkpoint",
                "output or seed shape, dtype or device changed",
            ));
        }
        Ok(())
    }
}

/// A saved block invocation for one explicit reverse pass.
///
/// Obtain this handle from [`activation_checkpoint`]. It owns the closure,
/// independent copies of its inputs and output metadata. The forward
/// activations are released when the block returns. Avoid capturing tensors
/// in the closure if you want to release their graphs.
pub struct ActivationCheckpoint<F> {
    function: F,
    inputs: Vec<Tensor>,
    metadata: Vec<Metadata>,
    elements: usize,
}

impl<F> ActivationCheckpoint<F>
where
    F: Fn(&[Tensor]) -> Result<Vec<Tensor>>,
{
    /// Number of scalar elements in the input snapshots, excluding closure captures.
    pub fn saved_input_elements(&self) -> usize {
        self.elements
    }

    fn evaluate(&self) -> Result<Vec<Tensor>> {
        let versions = self
            .inputs
            .iter()
            .map(Tensor::f_internal_version)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let outputs = (self.function)(&self.inputs)?;
        for (input, version) in self.inputs.iter().zip(versions) {
            if input.f_internal_version()? != version {
                return Err(invalid("checkpoint", "the block modified an input"));
            }
        }
        Ok(outputs)
    }

    fn validate(&self, values: &[&Tensor]) -> Result<()> {
        if values.len() != self.metadata.len() {
            return Err(invalid(
                "checkpoint",
                "expected one tensor per forward output",
            ));
        }
        for (meta, value) in self.metadata.iter().zip(values) {
            meta.check(value)?;
        }
        Ok(())
    }

    /// Recomputes the block once, then returns gradients in input order.
    ///
    /// Supply one matching fixed cotangent per output as in [`vjp_many`].
    /// Every input must participate in the recorded computation. This consumes
    /// the checkpoint and leaves caller `.grad()` buffers untouched.
    pub fn backward(self, cotangents: &[&Tensor]) -> Result<Vec<Tensor>> {
        self.validate(cotangents)?;
        with_grad(|| {
            for x in &self.inputs {
                let _ = x.f_set_requires_grad(true)?;
            }
            let outputs = self.evaluate()?;
            let outputs = outputs.iter().collect::<Vec<_>>();
            self.validate(&outputs)?;
            vjp_many(
                &outputs,
                &self.inputs.iter().collect::<Vec<_>>(),
                cotangents,
                GradOptions::default(),
            )
        })
    }
}

fn snapshot(x: &Tensor) -> Result<Tensor> {
    real(x)?;
    let mut copy = x.f_zeros_like()?;
    copy.f_copy_(x)?;
    Ok(copy)
}

/// Runs a deterministic block without recording a graph and saves it for replay.
///
/// Pass each differentiable argument, including any weights, explicitly as a
/// dense real tensor on one device. The result contains independent detached
/// outputs and a single-use [`ActivationCheckpoint::backward`] handle. Supply
/// output gradients explicitly. A regular `Tensor::backward` call on the
/// returned values cannot trigger recomputation.
///
/// This first-order API checks replay metadata. The caller must guarantee
/// identical values on replay. Avoid input mutation, RNG draws, mutable
/// buffers, training dropout, and other side effects. RNG state is not saved.
/// Copying inputs can outweigh the discarded intermediates for small blocks.
///
/// ```
/// use rusttorch::{Tensor, autograd::activation_checkpoint};
/// let x = Tensor::from_slice(&[2_f64, 3.]);
/// let (outputs, saved) = activation_checkpoint(
///     |a| Ok(vec![a[0].f_square()?]), &[&x],
/// )?;
/// assert!(!outputs[0].requires_grad());
/// let gradients = saved.backward(&[&Tensor::from_slice(&[1_f64, 2.])])?;
/// assert_eq!(Vec::<f64>::try_from(&gradients[0])?, [4., 12.]);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn activation_checkpoint<F>(
    function: F,
    inputs: &[&Tensor],
) -> Result<(Vec<Tensor>, ActivationCheckpoint<F>)>
where
    F: Fn(&[Tensor]) -> Result<Vec<Tensor>>,
{
    if inputs.is_empty() {
        return Err(invalid("checkpoint", "at least one input is required"));
    }
    no_grad(|| {
        let mut elements = 0usize;
        let mut copies = Vec::with_capacity(inputs.len());
        for x in inputs {
            real(x)?;
            if x.device() != inputs[0].device() {
                return Err(invalid("checkpoint", "inputs must share a device"));
            }
            elements = elements
                .checked_add(x.numel())
                .ok_or_else(|| invalid("checkpoint", "input element count overflow"))?;
            copies.push(snapshot(x)?);
        }
        let mut saved = ActivationCheckpoint {
            function,
            inputs: copies,
            metadata: Vec::new(),
            elements,
        };
        let outputs = saved.evaluate()?;
        if outputs.is_empty() {
            return Err(invalid("checkpoint", "at least one output is required"));
        }
        let mut values = Vec::with_capacity(outputs.len());
        for output in outputs {
            real(&output)?;
            if output.device() != inputs[0].device() {
                return Err(invalid("checkpoint", "outputs must be on the input device"));
            }
            saved.metadata.push(Metadata {
                shape: output.size(),
                kind: output.kind(),
                device: output.device(),
            });
            // A returned view may alias a saved input.
            values.push(snapshot(&output)?);
        }
        Ok((values, saved))
    })
}
