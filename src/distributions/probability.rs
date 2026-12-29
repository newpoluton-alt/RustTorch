//! Scalar KL, constraints and changes of variables for PyTorch 2.13.0,
//! cf30153c4c131c8164ee7798e5022d810682e2cb, torch/distributions/{kl,
//! constraints,transforms,transformed_distribution}.py. See THIRD_PARTY_NOTICES.md.

use super::{Bernoulli, Categorical, Normal, all, compatible, invalid, real};
use crate::{Kind, Result, Tensor, no_grad};

/// An analytical same-family Kullback–Leibler divergence.
/// See [`kl_divergence`] for usage.
pub trait KlDivergence {
    /// Returns KL(self || other), retaining broadcast batch axes.
    fn kl_divergence(&self, other: &Self) -> Result<Tensor>;
}

/// Computes KL(p || q) in nats for two Normals, Bernoullis or Categoricals.
/// Positive probability under p and zero probability under q give infinity.
///
/// ```
/// use rusttorch::{Tensor, distributions::{Normal, kl_divergence}};
/// let p = Normal::new(&Tensor::from(1_f64), &Tensor::from(1_f64))?;
/// let q = Normal::new(&Tensor::from(0_f64), &Tensor::from(1_f64))?;
/// assert_eq!(kl_divergence(&p, &q)?.double_value(&[]), 0.5);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn kl_divergence<D: KlDivergence>(p: &D, q: &D) -> Result<Tensor> {
    p.kl_divergence(q)
}

impl KlDivergence for Normal {
    fn kl_divergence(&self, other: &Self) -> Result<Tensor> {
        compatible(&self.location, &other.location)?;
        let ratio = self.scale.f_div(&other.scale)?.f_square()?;
        let delta = self
            .location
            .f_sub(&other.location)?
            .f_div(&other.scale)?
            .f_square()?;
        Ok(ratio
            .f_add(&delta)?
            .f_sub_scalar(1.)?
            .f_sub(&ratio.f_log()?)?
            .f_mul_scalar(0.5)?)
    }
}

fn contribution(mass: &Tensor, zero: &Tensor, log_ratio: &Tensor) -> Result<Tensor> {
    Ok(mass
        .f_mul(log_ratio)?
        .f_masked_fill(zero, f64::INFINITY)?
        .f_masked_fill(&mass.f_eq(0.)?, 0.)?)
}

impl KlDivergence for Bernoulli {
    fn kl_divergence(&self, other: &Self) -> Result<Tensor> {
        compatible(&self.probabilities, &other.probabilities)?;
        let success = other
            .logits
            .f_neg()?
            .f_softplus()?
            .f_sub(&self.logits.f_neg()?.f_softplus()?)?;
        let failure = other
            .logits
            .f_softplus()?
            .f_sub(&self.logits.f_softplus()?)?;
        let a = contribution(
            &self.probabilities,
            &other.probabilities.f_eq(0.)?,
            &success,
        )?;
        let b = contribution(
            &self.probabilities.f_neg()?.f_add_scalar(1.)?,
            &other.probabilities.f_eq(1.)?,
            &failure,
        )?;
        Ok(a.f_add(&b)?)
    }
}

impl KlDivergence for Categorical {
    fn kl_divergence(&self, other: &Self) -> Result<Tensor> {
        compatible(&self.probabilities, &other.probabilities)?;
        if self.probabilities.size().last() != other.probabilities.size().last() {
            return Err(invalid(
                "classes",
                "categorical KL needs matching class counts",
            ));
        }
        let ratio = self.log_probabilities.f_sub(&other.log_probabilities)?;
        let terms = contribution(&self.probabilities, &other.probabilities.f_eq(0.)?, &ratio)?;
        Ok(terms.f_sum_dim_intlist([-1].as_slice(), false, terms.kind())?)
    }
}

/// Elementwise membership tests with scalar bounds.
///
/// ```
/// use rusttorch::{Tensor, distributions::Constraint};
/// let mask = Constraint::HalfOpenInterval(0., 1.).check(&Tensor::from_slice(&[0_f32, 1.]))?;
/// assert_eq!(Vec::<bool>::try_from(mask)?, [true, false]);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Constraint {
    /// Strict lower bound.
    GreaterThan(f64),
    /// Inclusive lower bound.
    GreaterThanEq(f64),
    /// Strict upper bound.
    LessThan(f64),
    /// Both bounds inclusive.
    Interval(f64, f64),
    /// Lower bound inclusive and upper bound exclusive.
    HalfOpenInterval(f64, f64),
    /// Integer-valued elements within both bounds, inclusive.
    IntegerInterval(i64, i64),
}

impl Constraint {
    /// Checks each dense real floating-point value independently, returning a Boolean tensor.
    /// NaN observations are outside all these sets.
    pub fn check(&self, value: &Tensor) -> Result<Tensor> {
        if !value.defined()
            || value.is_sparse()
            || !matches!(
                value.kind(),
                Kind::Float | Kind::Double | Kind::Half | Kind::BFloat16
            )
        {
            return Err(invalid(
                "value",
                "expected dense real floating-point tensor",
            ));
        }
        Ok(match *self {
            Self::GreaterThan(x) if x.is_finite() => value.f_gt(x)?,
            Self::GreaterThanEq(x) if x.is_finite() => value.f_ge(x)?,
            Self::LessThan(x) if x.is_finite() => value.f_lt(x)?,
            Self::Interval(a, b) if a.is_finite() && b.is_finite() && a <= b => {
                value.f_ge(a)?.f_logical_and(&value.f_le(b)?)?
            }
            Self::HalfOpenInterval(a, b) if a.is_finite() && b.is_finite() && a < b => {
                value.f_ge(a)?.f_logical_and(&value.f_lt(b)?)?
            }
            Self::IntegerInterval(a, b) if a <= b => value
                .f_eq_tensor(&value.f_floor()?)?
                .f_logical_and(&value.f_ge(a)?)?
                .f_logical_and(&value.f_le(b)?)?,
            _ => {
                return Err(invalid(
                    "bounds",
                    "expected finite, ordered constraint bounds",
                ));
            }
        })
    }
}

/// Invertible scalar transformations of dense Float or Double tensors.
/// See [`TransformedDistribution`] for an example.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Transform {
    /// Exponential, mapping to positive values.
    Exp,
    /// Logistic sigmoid, mapping to the open unit interval.
    Sigmoid,
    /// Smooth positive transform, log(1 + exp(x)).
    Softplus,
    /// Hyperbolic tangent, mapping into (-1, 1).
    Tanh,
    /// Translation after a nonzero rescaling.
    Affine {
        /// Finite shift.
        loc: f64,
        /// Finite nonzero slope.
        scale: f64,
    },
}
impl Transform {
    /// Orientation of the transformation, +1 for increasing and -1 for decreasing.
    pub fn sign(&self) -> Result<i64> {
        if let Self::Affine { loc, scale } = *self {
            if !loc.is_finite() || !scale.is_finite() || scale == 0. {
                return Err(invalid(
                    "affine",
                    "finite shift and nonzero finite scale required",
                ));
            }
            return Ok(if scale < 0. { -1 } else { 1 });
        }
        Ok(1)
    }
    fn validate(&self, x: &Tensor) -> Result<()> {
        self.sign()?;
        real(x)?;
        if !matches!(x.kind(), Kind::Float | Kind::Double) {
            return Err(invalid("transform", "expected Float or Double"));
        }
        Ok(())
    }
    /// Applies this transform independently to each element.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.validate(x)?;
        Ok(match *self {
            Self::Exp => x.f_exp()?,
            Self::Sigmoid => {
                let tiny = if x.kind() == Kind::Float {
                    f32::MIN_POSITIVE as f64
                } else {
                    f64::MIN_POSITIVE
                };
                x.f_sigmoid()?
                    .f_clamp(tiny, 1. - super::epsilon(x.kind()))?
            }
            Self::Softplus => x.f_softplus()?,
            Self::Tanh => x.f_tanh()?,
            Self::Affine { loc, scale } => x.f_mul_scalar(scale)?.f_add_scalar(loc)?,
        })
    }
    /// Inverts a finite observation strictly inside the transform's range.
    pub fn inverse(&self, y: &Tensor) -> Result<Tensor> {
        self.validate(y)?;
        Ok(match *self {
            Self::Exp if all(&y.f_gt(0.)?)? => y.f_log()?,
            Self::Softplus if all(&y.f_gt(0.)?)? => {
                y.f_add(&y.f_neg()?.f_expm1()?.f_neg()?.f_log()?)?
            }
            Self::Sigmoid if all(&y.f_gt(0.)?.f_logical_and(&y.f_lt(1.)?)?)? => y.f_logit(None)?,
            Self::Tanh if all(&y.f_abs()?.f_lt(1.)?)? => y.f_atanh()?,
            Self::Affine { loc, scale } => y.f_sub_scalar(loc)?.f_div_scalar(scale)?,
            _ => return Err(invalid("value", "outside the open transform range")),
        })
    }
    /// Returns the elementwise log absolute derivative at a preimage.
    pub fn log_abs_det_jacobian(&self, x: &Tensor) -> Result<Tensor> {
        self.validate(x)?;
        Ok(match *self {
            Self::Exp => x.shallow_clone(),
            Self::Softplus => x.f_neg()?.f_softplus()?.f_neg()?,
            Self::Sigmoid => x.f_neg()?.f_softplus()?.f_neg()?.f_sub(&x.f_softplus()?)?,
            Self::Tanh => x
                .f_neg()?
                .f_add_scalar(std::f64::consts::LN_2)?
                .f_sub(&x.f_mul_scalar(-2.)?.f_softplus()?)?
                .f_mul_scalar(2.)?,
            Self::Affine { scale, .. } => x.f_full_like(scale.abs().ln())?,
        })
    }
}

/// A Normal distribution transformed through an ordered list of scalar bijections.
/// The inverse path subtracts each forward log absolute derivative for density scoring.
///
/// ```
/// use rusttorch::{Tensor, distributions::{Normal, Transform, TransformedDistribution}};
/// let gaussian = Normal::new(&Tensor::from(0_f64), &Tensor::from(1_f64))?;
/// let positive = TransformedDistribution::new(gaussian, vec![Transform::Exp])?;
/// assert_eq!(positive.cdf(&Tensor::from(1_f64))?.double_value(&[]), 0.5);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Debug)]
pub struct TransformedDistribution {
    base: Normal,
    transforms: Vec<Transform>,
    decreasing: bool,
}
impl TransformedDistribution {
    /// Validates a Float or Double Normal base and each transform.
    pub fn new(base: Normal, transforms: Vec<Transform>) -> Result<Self> {
        if !matches!(base.location.kind(), Kind::Float | Kind::Double) {
            return Err(invalid("base", "expected Float or Double Normal"));
        }
        let mut decreasing = false;
        for t in &transforms {
            decreasing ^= t.sign()? < 0;
        }
        Ok(Self {
            base,
            transforms,
            decreasing,
        })
    }
    /// The batch shape remains that of the base distribution.
    pub fn batch_shape(&self) -> Vec<i64> {
        self.base.batch_shape()
    }
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        self.transforms.iter().try_fold(x, |z, t| t.forward(&z))
    }
    /// Draws detached transformed samples.
    pub fn sample(&self, shape: &[i64]) -> Result<Tensor> {
        no_grad(|| self.rsample(shape))
    }
    /// Draws transformed samples with gradients to the base parameters.
    pub fn rsample(&self, shape: &[i64]) -> Result<Tensor> {
        self.forward(self.base.rsample(shape)?)
    }
    /// Scores observations by change of variables, keeping all sample and batch axes.
    pub fn log_prob(&self, value: &Tensor) -> Result<Tensor> {
        compatible(value, &self.base.location)?;
        let mut x = value.shallow_clone();
        let mut correction = value.f_zeros_like()?;
        for t in self.transforms.iter().rev() {
            x = t.inverse(&x)?;
            correction = correction.f_add(&t.log_abs_det_jacobian(&x)?)?;
        }
        Ok(self.base.log_prob(&x)?.f_sub(&correction)?)
    }
    fn orient(&self, p: Tensor) -> Result<Tensor> {
        if self.decreasing {
            Ok(p.f_neg()?.f_add_scalar(1.)?)
        } else {
            Ok(p)
        }
    }
    /// Cumulative probability inside the transformed support.
    pub fn cdf(&self, value: &Tensor) -> Result<Tensor> {
        let x = self
            .transforms
            .iter()
            .rev()
            .try_fold(value.shallow_clone(), |y, t| t.inverse(&y))?;
        self.orient(self.base.cdf(&x)?)
    }
    /// Quantile at an interior probability, accounting for negative slopes.
    pub fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        compatible(p, &self.base.location)?;
        if !all(&p.f_gt(0.)?.f_logical_and(&p.f_lt(1.)?)?)? {
            return Err(invalid(
                "probability",
                "expected probability strictly between zero and one",
            ));
        }
        self.forward(self.base.icdf(&self.orient(p.shallow_clone())?)?)
    }
}
