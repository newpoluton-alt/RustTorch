//! Layers whose input dimensions are learned on the first forward pass.
//!
//! Use [`LazyLinearConfig`] to defer an affine projection until the input
//! width is known. Materialize before building an optimizer or saving the
//! model. The borrowed parameter path can be released with
//! [`LazyLinear::into_linear`] before loading an existing checkpoint.

use crate::{
    Kind, Result, RustTorchError, Tensor,
    nn::{Linear, LinearConfig, Module, ParameterPath},
};
use std::cell::OnceCell;

fn invalid(reason: &str) -> RustTorchError {
    RustTorchError::InvalidConfiguration {
        field: "lazy linear",
        reason: reason.into(),
    }
}

/// A projection with fixed output width and optional bias, enabled by default.
///
/// ```
/// use rusttorch::{Device, Tensor, lazy::LazyLinearConfig, nn::{Module, VarStore}};
/// let store = VarStore::new(Device::Cpu);
/// let head = LazyLinearConfig::new(2).build(&(store.root() / "head"))?;
/// assert!(store.variables().is_empty());
/// let input = Tensor::from_slice(&[0.1_f32, 0.3, -0.5]);
/// let output = head.forward(&input)?;
/// assert_eq!(output.size(), [2]);
/// assert_eq!(head.in_features(), Some(3));
/// assert_eq!(store.variables()["head.weight"].size(), [2,3]);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct LazyLinearConfig {
    output: i64,
    bias: bool,
}

impl LazyLinearConfig {
    /// Selects the positive output width.
    pub const fn new(out_features: i64) -> Self {
        Self {
            output: out_features,
            bias: true,
        }
    }

    /// Enables or disables the additive bias.
    #[must_use]
    pub const fn bias(mut self, enabled: bool) -> Self {
        self.bias = enabled;
        self
    }

    /// Borrows a real floating-point parameter path without allocating weights.
    /// Reserve this path exclusively for the layer until initialization.
    pub fn build<'a>(self, path: &ParameterPath<'a>) -> Result<LazyLinear<'a>> {
        if self.output <= 0
            || !matches!(
                path.kind(),
                Kind::Float | Kind::Double | Kind::Half | Kind::BFloat16
            )
        {
            return Err(invalid(
                "expected positive output width and real floating-point parameters",
            ));
        }
        Ok(LazyLinear {
            path: path.clone(),
            config: self,
            layer: OnceCell::new(),
        })
    }
}

/// An affine layer that infers its width once from the last input axis.
///
/// The first valid input registers `weight` and optional `bias`. Subsequent
/// calls accept different leading dimensions while retaining the same final
/// dimension. See [`LazyLinearConfig`] for a complete example. Use a named
/// field in a custom model while the layer borrows its [`crate::nn::VarStore`].
#[derive(Debug)]
pub struct LazyLinear<'a> {
    path: ParameterPath<'a>,
    config: LazyLinearConfig,
    layer: OnceCell<Linear>,
}

impl LazyLinear<'_> {
    /// Inferred input width, or `None` before materialization.
    pub fn in_features(&self) -> Option<i64> {
        self.weight().map(|w| w.size()[1])
    }

    /// Registered weight with shape `[out_features, in_features]`, once present.
    pub fn weight(&self) -> Option<&Tensor> {
        self.layer.get().map(Linear::weight)
    }

    /// Registered bias, absent before initialization or when disabled.
    pub fn bias(&self) -> Option<&Tensor> {
        self.layer.get().and_then(Linear::bias)
    }

    /// Initializes from a dense example without computing a prediction.
    /// Matching subsequent calls reuse the same parameters and consume no RNG.
    ///
    /// The example must have a positive last dimension and match the path's
    /// dtype and device. Name conflicts and incompatible examples return errors
    /// before registration. Reserve one distinct path per layer.
    pub fn initialize_parameters(&self, input: &Tensor) -> Result<&Linear> {
        if !input.defined()
            || input.f_kind()? != self.path.kind()
            || input.device() != self.path.device()
        {
            return Err(invalid("example must match the parameter dtype and device"));
        }
        let _ = input.f_as_strided([0], [1], None)?;
        let width = input
            .size()
            .last()
            .copied()
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("expected a positive last dimension"))?;
        if let Some(layer) = self.layer.get() {
            if self.in_features() != Some(width) {
                return Err(invalid("input width differs from the initialized width"));
            }
            return Ok(layer);
        }
        if self.path.get("weight").is_some() || self.path.get("bias").is_some() {
            return Err(invalid("parameter path is already occupied"));
        }
        width
            .checked_mul(self.config.output)
            .and_then(|n| n.checked_mul(self.path.kind().elt_size_in_bytes() as i64))
            .ok_or_else(|| invalid("weight byte count overflow"))?;
        // torch.nn.LazyLinear.initialize_parameters, torch/nn/modules/linear.py,
        // PyTorch v2.13.0 (cf30153c4c131c8164ee7798e5022d810682e2cb).
        // Delegate to the eager initializer for the same fan-in and draw order.
        let layer = LinearConfig::new(width, self.config.output)
            .bias(self.config.bias)
            .build(&self.path)?;
        self.layer
            .set(layer)
            .map_err(|_| invalid("layer already initialized"))?;
        Ok(self.layer.get().expect("initialized above"))
    }

    /// Consume the initialized layer and release its borrow of the store.
    /// This preserves parameter storage and returns an error before first use.
    pub fn into_linear(self) -> Result<Linear> {
        self.layer
            .into_inner()
            .ok_or_else(|| invalid("layer has not been initialized"))
    }
}

impl Module for LazyLinear<'_> {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.initialize_parameters(input)?.forward(input)
    }
}
