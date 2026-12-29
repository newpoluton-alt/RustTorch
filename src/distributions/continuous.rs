//! Scalar families matched to PyTorch 2.13.0, cf30153c4c131c8164ee7798e5022d810682e2cb,
//! torch/distributions/{normal,exponential,uniform,laplace,cauchy}.py.
//! Sampling uses the corresponding LibTorch kernels on fresh noise tensors.

use super::{Normal, all, compatible, epsilon, extended, invalid, real};
use crate::{Result, Tensor, no_grad};
use std::f64::consts::{PI, SQRT_2};

fn probability(value: &Tensor, parameter: &Tensor) -> Result<()> {
    compatible(value, parameter)?;
    if !all(&value.f_ge(0.)?.f_logical_and(&value.f_le(1.)?)?)? {
        return Err(invalid("probability", "must be in [0, 1]"));
    }
    Ok(())
}

fn noise(sample_shape: &[i64], parameter: &Tensor) -> Result<Tensor> {
    let shape = extended(sample_shape, &parameter.size())?;
    Ok(Tensor::f_empty(
        shape.as_slice(),
        (parameter.kind(), parameter.device()),
    )?)
}

impl Normal {
    /// Most likely value, sharing the broadcast location.
    pub fn mode(&self) -> Tensor {
        self.mean()
    }
    /// Standard deviation, sharing the broadcast scale.
    pub fn stddev(&self) -> Tensor {
        self.scale.shallow_clone()
    }
    /// Cumulative probability through a finite real observation.
    pub fn cdf(&self, value: &Tensor) -> Result<Tensor> {
        compatible(value, &self.location)?;
        let z = value
            .f_sub(&self.location)?
            .f_mul(&self.scale.f_reciprocal()?)?;
        Ok(z.f_div_scalar(SQRT_2)?
            .f_erf()?
            .f_add_scalar(1.)?
            .f_mul_scalar(0.5)?)
    }
    /// Quantile at a probability in [0, 1]. The endpoints give signed infinities.
    pub fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        probability(p, &self.location)?;
        let z = p.f_mul_scalar(2.)?.f_sub_scalar(1.)?.f_erfinv()?;
        Ok(self
            .location
            .f_add(&self.scale.f_mul(&z)?.f_mul_scalar(SQRT_2)?)?)
    }
}

/// Waiting times from independent exponential distributions with positive rates.
///
/// The rate is the inverse mean waiting time. Use [`Self::rsample`] to
/// differentiate through a draw, or [`Self::sample`] for detached observations.
#[derive(Debug)]
pub struct Exponential {
    rate: Tensor,
}

impl Exponential {
    /// Shares a finite, strictly positive floating-point rate tensor.
    pub fn new(rate: &Tensor) -> Result<Self> {
        real(rate)?;
        if !all(&rate.f_gt(0.)?)? {
            return Err(invalid("rate", "must be positive"));
        }
        Ok(Self {
            rate: rate.shallow_clone(),
        })
    }
    /// Parameter dimensions after any sample dimensions.
    pub fn batch_shape(&self) -> Vec<i64> {
        self.rate.size()
    }
    /// Mean waiting time.
    pub fn mean(&self) -> Result<Tensor> {
        Ok(self.rate.f_reciprocal()?)
    }
    /// The density is maximal at zero.
    pub fn mode(&self) -> Result<Tensor> {
        Ok(self.rate.f_zeros_like()?)
    }
    /// Standard deviation, equal to the mean.
    pub fn stddev(&self) -> Result<Tensor> {
        self.mean()
    }
    /// Inverse squared rate.
    pub fn variance(&self) -> Result<Tensor> {
        Ok(self.rate.f_pow_tensor_scalar(-2.)?)
    }
    /// Draws detached waiting times.
    pub fn sample(&self, sample_shape: &[i64]) -> Result<Tensor> {
        no_grad(|| self.rsample(sample_shape))
    }
    /// Scales unit exponential noise by the reciprocal rate, retaining gradients.
    pub fn rsample(&self, sample_shape: &[i64]) -> Result<Tensor> {
        Ok(noise(sample_shape, &self.rate)?
            .f_exponential_(1.)?
            .f_div(&self.rate)?)
    }
    fn observation(&self, value: &Tensor) -> Result<Tensor> {
        compatible(value, &self.rate)?;
        if !all(&value.f_ge(0.)?)? {
            return Err(invalid("value", "waiting times must be nonnegative"));
        }
        Ok(self.rate.f_mul(value)?)
    }
    /// Log density for finite nonnegative waiting times.
    pub fn log_prob(&self, value: &Tensor) -> Result<Tensor> {
        Ok(self.rate.f_log()?.f_sub(&self.observation(value)?)?)
    }
    /// Probability of waiting at most the specified nonnegative time.
    pub fn cdf(&self, value: &Tensor) -> Result<Tensor> {
        Ok(self.observation(value)?.f_neg()?.f_expm1()?.f_neg()?)
    }
    /// Quantile at a probability in [0, 1]. Probability one gives infinity.
    pub fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        probability(p, &self.rate)?;
        Ok(p.f_neg()?.f_log1p()?.f_neg()?.f_div(&self.rate)?)
    }
    /// Differential entropy in nats.
    pub fn entropy(&self) -> Result<Tensor> {
        Ok(self.rate.f_log()?.f_neg()?.f_add_scalar(1.)?)
    }
}

/// Continuous uniform distributions on half-open intervals `[low, high)`.
///
/// The upper endpoint is accepted for scoring and has zero density.
#[derive(Debug)]
pub struct Uniform {
    low: Tensor,
    high: Tensor,
}

impl Uniform {
    /// Broadcasts finite bounds on one device and dtype. Every low must be below its high.
    pub fn new(low: &Tensor, high: &Tensor) -> Result<Self> {
        compatible(low, high)?;
        let mut bounds = Tensor::f_broadcast_tensors(&[low, high])?;
        let high = bounds.pop().unwrap();
        let low = bounds.pop().unwrap();
        if !all(&low.f_lt_tensor(&high)?)? {
            return Err(invalid("bounds", "low must be strictly less than high"));
        }
        Ok(Self { low, high })
    }
    fn width(&self) -> Result<Tensor> {
        Ok(self.high.f_sub(&self.low)?)
    }
    /// Broadcast dimensions of the two bounds.
    pub fn batch_shape(&self) -> Vec<i64> {
        self.low.size()
    }
    /// Interval midpoint.
    pub fn mean(&self) -> Result<Tensor> {
        Ok(self.low.f_add(&self.high)?.f_div_scalar(2.)?)
    }
    /// No unique mode. Returns NaN at every batch position.
    pub fn mode(&self) -> Result<Tensor> {
        Ok(self.high.f_mul_scalar(f64::NAN)?)
    }
    /// Interval width divided by the square root of twelve.
    pub fn stddev(&self) -> Result<Tensor> {
        Ok(self.width()?.f_div_scalar(12_f64.sqrt())?)
    }
    /// Squared interval width divided by twelve.
    pub fn variance(&self) -> Result<Tensor> {
        Ok(self.width()?.f_square()?.f_div_scalar(12.)?)
    }
    /// Draws detached uniform observations.
    pub fn sample(&self, sample_shape: &[i64]) -> Result<Tensor> {
        no_grad(|| self.rsample(sample_shape))
    }
    /// Draws uniform observations retaining gradients to both bounds.
    pub fn rsample(&self, sample_shape: &[i64]) -> Result<Tensor> {
        let shape = extended(sample_shape, &self.batch_shape())?;
        let u = Tensor::f_rand(shape.as_slice(), (self.low.kind(), self.low.device()))?;
        self.interpolate(&u)
    }
    fn validate(&self, value: &Tensor) -> Result<()> {
        compatible(value, &self.low)?;
        if !all(&self
            .low
            .f_le_tensor(value)?
            .f_logical_and(&value.f_le_tensor(&self.high)?)?)?
        {
            return Err(invalid("value", "outside the closed interval [low, high]"));
        }
        Ok(())
    }
    /// Log density on the interval. At the upper bound this gives negative infinity.
    pub fn log_prob(&self, value: &Tensor) -> Result<Tensor> {
        self.validate(value)?;
        let interior = value.f_lt_tensor(&self.high)?.f_to_kind(self.low.kind())?;
        Ok(interior.f_log()?.f_sub(&self.entropy()?)?)
    }
    /// Cumulative probability for values between the two bounds, inclusive.
    pub fn cdf(&self, value: &Tensor) -> Result<Tensor> {
        self.validate(value)?;
        Ok(value
            .f_sub(&self.low)?
            .f_div(&self.width()?)?
            .f_clamp(0., 1.)?)
    }
    fn interpolate(&self, p: &Tensor) -> Result<Tensor> {
        Ok(p.f_mul(&self.width()?)?.f_add(&self.low)?)
    }
    /// Linearly interpolates between the bounds at a probability in [0, 1].
    pub fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        probability(p, &self.low)?;
        self.interpolate(p)
    }
    /// Differential entropy in nats.
    pub fn entropy(&self) -> Result<Tensor> {
        Ok(self.width()?.f_log()?)
    }
}

/// Independent double-exponential distributions with a central location and positive scale.
#[derive(Debug)]
pub struct Laplace {
    location: Tensor,
    scale: Tensor,
}

impl Laplace {
    /// Uses the same finite, broadcastable location and positive scale contract as [`Normal`].
    pub fn new(location: &Tensor, scale: &Tensor) -> Result<Self> {
        let Normal { location, scale } = Normal::new(location, scale)?;
        Ok(Self { location, scale })
    }
    /// Broadcast dimensions of location and scale.
    pub fn batch_shape(&self) -> Vec<i64> {
        self.location.size()
    }
    /// Mean, sharing the broadcast location.
    pub fn mean(&self) -> Tensor {
        self.location.shallow_clone()
    }
    /// Most likely value, equal to the mean.
    pub fn mode(&self) -> Tensor {
        self.mean()
    }
    /// Scale multiplied by the square root of two.
    pub fn stddev(&self) -> Result<Tensor> {
        Ok(self.scale.f_mul_scalar(SQRT_2)?)
    }
    /// Twice the squared scale.
    pub fn variance(&self) -> Result<Tensor> {
        Ok(self.scale.f_square()?.f_mul_scalar(2.)?)
    }
    /// Draws detached Laplace observations.
    pub fn sample(&self, sample_shape: &[i64]) -> Result<Tensor> {
        no_grad(|| self.rsample(sample_shape))
    }
    /// Transforms centered uniform noise, retaining location and scale gradients.
    pub fn rsample(&self, sample_shape: &[i64]) -> Result<Tensor> {
        let u = noise(sample_shape, &self.location)?
            .f_uniform_(epsilon(self.location.kind()) - 1., 1.)?;
        self.transform(&u)
    }
    fn transform(&self, u: &Tensor) -> Result<Tensor> {
        let delta = self
            .scale
            .f_mul(&u.f_sign()?)?
            .f_mul(&u.f_abs()?.f_neg()?.f_log1p()?)?;
        Ok(self.location.f_sub(&delta)?)
    }
    fn log_width(&self) -> Result<Tensor> {
        Ok(self.scale.f_mul_scalar(2.)?.f_log()?)
    }
    /// Log density at a finite observation.
    pub fn log_prob(&self, value: &Tensor) -> Result<Tensor> {
        compatible(value, &self.location)?;
        let distance = value.f_sub(&self.location)?.f_abs()?.f_div(&self.scale)?;
        Ok(self.log_width()?.f_neg()?.f_sub(&distance)?)
    }
    /// Cumulative probability at a finite observation.
    pub fn cdf(&self, value: &Tensor) -> Result<Tensor> {
        compatible(value, &self.location)?;
        let delta = value.f_sub(&self.location)?;
        let tail = delta.f_abs()?.f_neg()?.f_div(&self.scale)?.f_expm1()?;
        Ok(delta
            .f_sign()?
            .f_mul(&tail)?
            .f_mul_scalar(-0.5)?
            .f_add_scalar(0.5)?)
    }
    /// Quantile at a probability in [0, 1]. Endpoints give signed infinities.
    pub fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        probability(p, &self.location)?;
        self.transform(&p.f_sub_scalar(0.5)?.f_mul_scalar(2.)?)
    }
    /// Differential entropy in nats.
    pub fn entropy(&self) -> Result<Tensor> {
        Ok(self.log_width()?.f_add_scalar(1.)?)
    }
}

/// Independent Cauchy distributions. The mode exists even though the mean is undefined.
#[derive(Debug)]
pub struct Cauchy {
    location: Tensor,
    scale: Tensor,
}

impl Cauchy {
    /// Broadcasts finite location and positive scale tensors on one dtype and device.
    pub fn new(location: &Tensor, scale: &Tensor) -> Result<Self> {
        let Normal { location, scale } = Normal::new(location, scale)?;
        Ok(Self { location, scale })
    }
    /// Broadcast dimensions of location and scale.
    pub fn batch_shape(&self) -> Vec<i64> {
        self.location.size()
    }
    /// Undefined mean, represented as NaN.
    pub fn mean(&self) -> Result<Tensor> {
        Ok(self.location.f_full_like(f64::NAN)?)
    }
    /// Most likely value, sharing the location tensor.
    pub fn mode(&self) -> Tensor {
        self.location.shallow_clone()
    }
    /// Infinite standard deviation.
    pub fn stddev(&self) -> Result<Tensor> {
        self.variance()
    }
    /// Infinite variance.
    pub fn variance(&self) -> Result<Tensor> {
        Ok(self.location.f_full_like(f64::INFINITY)?)
    }
    /// Draws detached Cauchy observations.
    pub fn sample(&self, sample_shape: &[i64]) -> Result<Tensor> {
        no_grad(|| self.rsample(sample_shape))
    }
    /// Applies a location and scale transform to native Cauchy noise with gradients.
    pub fn rsample(&self, sample_shape: &[i64]) -> Result<Tensor> {
        let z = noise(sample_shape, &self.location)?.f_cauchy_(0., 1.)?;
        Ok(z.f_mul(&self.scale)?.f_add(&self.location)?)
    }
    fn standardize(&self, value: &Tensor) -> Result<Tensor> {
        compatible(value, &self.location)?;
        Ok(value.f_sub(&self.location)?.f_div(&self.scale)?)
    }
    /// Log density at a finite observation.
    pub fn log_prob(&self, value: &Tensor) -> Result<Tensor> {
        let tail = self.standardize(value)?.f_square()?.f_log1p()?;
        Ok(self
            .scale
            .f_log()?
            .f_neg()?
            .f_sub_scalar(PI.ln())?
            .f_sub(&tail)?)
    }
    /// Cumulative probability at a finite observation.
    pub fn cdf(&self, value: &Tensor) -> Result<Tensor> {
        Ok(self
            .standardize(value)?
            .f_atan()?
            .f_div_scalar(PI)?
            .f_add_scalar(0.5)?)
    }
    /// Tangent-based quantile. Use interior probabilities to avoid endpoint rounding.
    pub fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        probability(p, &self.location)?;
        let z = p.f_sub_scalar(0.5)?.f_mul_scalar(PI)?.f_tan()?;
        Ok(z.f_mul(&self.scale)?.f_add(&self.location)?)
    }
    /// Differential entropy in nats.
    pub fn entropy(&self) -> Result<Tensor> {
        Ok(self.scale.f_log()?.f_add_scalar((4. * PI).ln())?)
    }
}
