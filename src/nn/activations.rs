//! Trainable and stateless nonlinearities and probability transformations.

use super::Module;
use crate::{Result, RustTorchError};
use tch::Tensor;

fn defined(input: &Tensor) -> Result<()> {
    if input.defined() {
        Ok(())
    } else {
        Err(RustTorchError::InvalidConfiguration {
            field: "activation input",
            reason: "must be a defined tensor".to_owned(),
        })
    }
}

fn floating(input: &Tensor) -> Result<()> {
    defined(input)?;
    if input.f_is_floating_point()? {
        Ok(())
    } else {
        Err(RustTorchError::InvalidConfiguration {
            field: "activation dtype",
            reason: "requires a real floating-point tensor".to_owned(),
        })
    }
}

macro_rules! activation {
    ($name:ident, $operation:ident, $description:literal) => {
        #[doc = $description]
        ///
        /// ```
        /// use rusttorch::{Tensor, nn::Module};
        #[doc = concat!("let output = rusttorch::nn::", stringify!($name), ".forward(&Tensor::from_slice(&[-1_f32, 0., 1.]))?;")]
        /// assert_eq!(output.size(), [3]);
        /// # Ok::<(), rusttorch::RustTorchError>(())
        /// ```
        #[derive(Debug, Default, Clone, Copy)]
        pub struct $name;
        impl Module for $name {
            fn forward(&self, input: &Tensor) -> Result<Tensor> { defined(input)?; Ok(input.$operation()?) }
        }
    };
}
activation!(
    Sigmoid,
    f_sigmoid,
    "Maps logits into `[0, 1]` with `1 / (1 + exp(-x))`; useful for binary predictions."
);
activation!(
    Tanh,
    f_tanh,
    "Maps real features into `[-1, 1]`; useful in bounded predictions and recurrent models."
);
activation!(
    SiLU,
    f_silu,
    "Applies `x * sigmoid(x)`, a smooth nonlinearity for hidden image or token features."
);

macro_rules! softmax {
    ($name:ident, $operation:ident, $description:literal) => {
        #[doc = $description]
        ///
        /// Negative dimensions count from the end. Input shape is preserved;
        /// an invalid dimension or unsupported dtype returns an error.
        ///
        /// ```
        /// use rusttorch::{Tensor, nn::Module};
        #[doc = concat!("let layer = rusttorch::nn::", stringify!($name), "::new(-1);")]
        /// let scores = Tensor::from_slice(&[1_f32, 2., 3.]).reshape([1, 3]);
        /// assert_eq!(layer.forward(&scores)?.size(), [1, 3]);
        /// # Ok::<(), rusttorch::RustTorchError>(())
        /// ```
        #[derive(Debug, Clone, Copy)]
        pub struct $name {
            dim: i64,
        }
        impl $name {
            /// Selects the class/feature axis. See the layer example.
            pub const fn new(dim: i64) -> Self {
                Self { dim }
            }
        }
        impl Module for $name {
            fn forward(&self, input: &Tensor) -> Result<Tensor> {
                defined(input)?;
                Ok(input.$operation(self.dim, None)?)
            }
        }
    };
}
softmax!(
    Softmax,
    f_softmax,
    "Converts scores to probabilities that sum to one along the selected axis."
);
softmax!(
    LogSoftmax,
    f_log_softmax,
    "Converts scores to stable log probabilities for likelihood-based models."
);

/// Preserves positive features and multiplies nonpositive features by a slope.
///
/// Useful when negative activations should retain a gradient. The default
/// negative slope is `0.01`; custom slopes must be finite.
///
/// ```
/// use rusttorch::{Tensor, nn::{LeakyReLU, Module}};
/// let layer = LeakyReLU::new(0.2)?;
/// let output = layer.forward(&Tensor::from_slice(&[-1_f32, 2.]))?;
/// assert_eq!(Vec::<f32>::try_from(&output)?, [-0.2, 2.]);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct LeakyReLU {
    negative_slope: f64,
}

impl Default for LeakyReLU {
    fn default() -> Self {
        Self {
            negative_slope: 0.01,
        }
    }
}

impl LeakyReLU {
    /// Creates a leaky rectifier; rejects non-finite slopes.
    pub fn new(negative_slope: f64) -> Result<Self> {
        if !negative_slope.is_finite() {
            return Err(RustTorchError::InvalidConfiguration {
                field: "negative_slope",
                reason: "must be finite".to_owned(),
            });
        }
        Ok(Self { negative_slope })
    }
}

impl Module for LeakyReLU {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        floating(input)?;
        Ok(input.f_where_self(&input.f_gt(0.0)?, &input.f_mul_scalar(self.negative_slope)?)?)
    }
}

/// Applies `x` to positive values and `alpha * (exp(x) - 1)` otherwise.
///
/// Use for hidden features with a smooth, saturating negative branch. Alpha
/// defaults to one and must be finite. Output preserves the input shape.
///
/// ```
/// use rusttorch::{Tensor, nn::{ELU, Module}};
/// let output = ELU::new(1.2)?.forward(&Tensor::from_slice(&[-1_f32, 0., 2.]))?;
/// assert!(output.double_value(&[0]) < 0.0);
/// assert_eq!(output.double_value(&[2]), 2.0);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ELU {
    alpha: f64,
}

impl Default for ELU {
    fn default() -> Self {
        Self { alpha: 1.0 }
    }
}

impl ELU {
    /// Creates an exponential linear unit; rejects non-finite alpha.
    pub fn new(alpha: f64) -> Result<Self> {
        if !alpha.is_finite() {
            return Err(RustTorchError::InvalidConfiguration {
                field: "alpha",
                reason: "must be finite".to_owned(),
            });
        }
        Ok(Self { alpha })
    }
}

impl Module for ELU {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        floating(input)?;
        // Clamp before exponentiation so large positive inputs cannot create
        // infinities and NaN gradients in the unselected negative branch.
        let negative = input
            .f_clamp_max(0.0)?
            .f_expm1()?
            .f_mul_scalar(self.alpha)?;
        Ok(input.f_where_self(&input.f_gt(0.0)?, &negative)?)
    }
}

// Out-of-place behavior follows torch.nn.modules.activation in
// torch/nn/modules/activation.py, PyTorch v2.13.0
// (cf30153c4c131c8164ee7798e5022d810682e2cb). See THIRD_PARTY_NOTICES.md.
activation!(
    ReLU6,
    f_relu6,
    "Clamps activations to the interval from zero to six."
);
activation!(
    SELU,
    f_selu,
    "Applies the scaled exponential linear unit with PyTorch's fixed constants."
);
activation!(
    Mish,
    f_mish,
    "Smoothly gates each feature by the hyperbolic tangent of its softplus."
);
activation!(
    Hardsigmoid,
    f_hardsigmoid,
    "Applies a linear sigmoid approximation between -3 and 3."
);
activation!(
    Hardswish,
    f_hardswish,
    "Multiplies each feature by its hard sigmoid."
);
activation!(
    LogSigmoid,
    f_log_sigmoid,
    "Computes the logarithm of the sigmoid directly for numerical stability."
);

/// Maps features to `x / (1 + |x|)`.
///
/// ```
/// use rusttorch::{Tensor, nn::{Module, Softsign}};
/// assert_eq!(Softsign.forward(&Tensor::from(1_f64))?.double_value(&[]), 0.5);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Debug, Default, Clone, Copy)]
pub struct Softsign;

impl Module for Softsign {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        floating(input)?;
        Ok(input.f_div(&input.f_abs()?.f_add_scalar(1.)?)?)
    }
}

/// Subtracts each feature's hyperbolic tangent from the original feature.
///
/// ```
/// use rusttorch::{Tensor, nn::{Module, Tanhshrink}};
/// assert_eq!(Tanhshrink.forward(&Tensor::from(0_f64))?.double_value(&[]), 0.);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Debug, Default, Clone, Copy)]
pub struct Tanhshrink;

impl Module for Tanhshrink {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        floating(input)?;
        Ok(input.f_sub(&input.f_tanh()?)?)
    }
}

/// Smooth approximation to a rectifier, with a linear branch for large inputs.
///
/// Defaults to beta one and threshold twenty. The linear branch is selected
/// when `beta * input > threshold`.
///
/// ```
/// use rusttorch::{Tensor, nn::{Module, Softplus}};
/// let layer = Softplus::new(2., 6.)?;
/// assert_eq!(layer.forward(&Tensor::from(5_f64))?.double_value(&[]), 5.);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Softplus {
    beta: f64,
    threshold: f64,
}

impl Default for Softplus {
    fn default() -> Self {
        Self {
            beta: 1.,
            threshold: 20.,
        }
    }
}

impl Softplus {
    /// Selects a positive finite slope and finite transition threshold.
    pub fn new(beta: f64, threshold: f64) -> Result<Self> {
        if beta <= 0. || !beta.is_finite() || !threshold.is_finite() {
            return Err(RustTorchError::InvalidConfiguration {
                field: "softplus",
                reason: "beta must be positive and both settings finite".into(),
            });
        }
        Ok(Self { beta, threshold })
    }
}

impl Module for Softplus {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        floating(input)?;
        if self.beta == 1. && self.threshold == 20. {
            return Ok(input.f_softplus()?);
        }
        let scaled = input.f_mul_scalar(self.beta)?;
        let smooth = scaled
            .f_logaddexp(&scaled.f_zeros_like()?)?
            .f_div_scalar(self.beta)?;
        Ok(input.f_where_self(&scaled.f_gt(self.threshold)?, &smooth)?)
    }
}

/// Gated linear unit. Splits a feature axis into halves and multiplies the
/// first half by the sigmoid of the second. Defaults to the last axis.
///
/// ```
/// use rusttorch::{Tensor, nn::{Module, GLU}};
/// let output = GLU::default().forward(&Tensor::from_slice(&[4_f32, 0.]))?;
/// assert_eq!(output.double_value(&[0]), 2.);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct GLU {
    dim: i64,
}

impl Default for GLU {
    fn default() -> Self {
        Self::new(-1)
    }
}

impl GLU {
    /// Chooses the axis to split. Its length must be even at evaluation.
    pub const fn new(dim: i64) -> Self {
        Self { dim }
    }
}

impl Module for GLU {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        floating(input)?;
        Ok(input.f_glu(self.dim)?)
    }
}

/// Configures a trainable negative slope shared across channels or learned
/// separately for each channel on axis one. The default is one slope of 0.25.
///
/// ```
/// use rusttorch::{Device, Tensor, nn::{Module, PReLUConfig, VarStore}};
/// let store = VarStore::new(Device::Cpu);
/// let layer = PReLUConfig::new(2).init(0.1).build(&store.root())?;
/// let x = Tensor::from_slice(&[-2_f32, 0.5]).reshape([1, 2]);
/// assert_eq!(layer.forward(&x)?.size(), [1, 2]);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct PReLUConfig {
    num_parameters: i64,
    init: f64,
}

impl Default for PReLUConfig {
    fn default() -> Self {
        Self::new(1)
    }
}

impl PReLUConfig {
    /// Chooses one shared coefficient or one coefficient per channel.
    pub const fn new(num_parameters: i64) -> Self {
        Self {
            num_parameters,
            init: 0.25,
        }
    }

    /// Sets the finite initial value for every coefficient.
    #[must_use]
    pub const fn init(mut self, init: f64) -> Self {
        self.init = init;
        self
    }

    /// Registers `weight` with a positive length and a real floating dtype.
    pub fn build(self, path: &super::ParameterPath<'_>) -> Result<PReLU> {
        if self.num_parameters <= 0
            || !self.init.is_finite()
            || !matches!(
                path.kind(),
                tch::Kind::Float | tch::Kind::Double | tch::Kind::Half | tch::Kind::BFloat16
            )
        {
            return Err(RustTorchError::InvalidConfiguration {
                field: "prelu",
                reason: "requires positive channel count, finite initializer and real floating parameter dtype".into(),
            });
        }
        let weight = path.f_var(
            "weight",
            &[self.num_parameters],
            tch::nn::Init::Const(self.init),
        )?;
        Ok(PReLU {
            weight,
            init: self.init,
        })
    }
}

/// A rectifier with trainable negative slopes. Build it with [`PReLUConfig`].
/// Gradients at exactly zero follow the learned negative branch.
#[derive(Debug)]
pub struct PReLU {
    weight: Tensor,
    init: f64,
}

impl PReLU {
    /// Returns the shared or per-channel slope vector registered as `weight`.
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Restores the initial slopes in place, preserving optimizer references.
    pub fn reset_parameters(&mut self) -> Result<()> {
        let _ = crate::no_grad(|| self.weight.f_fill_(self.init))?;
        Ok(())
    }
}

impl Module for PReLU {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        floating(input)?;
        Ok(input.f_prelu(&self.weight)?)
    }
}
