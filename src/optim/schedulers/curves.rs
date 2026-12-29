// Numerical behavior follows torch/optim/lr_scheduler.py, PyTorch v2.13.0
// (cf30153c4c131c8164ee7798e5022d810682e2cb). See THIRD_PARTY_NOTICES.md.

use super::{Optimizer, Result, ScheduleState, invalid, positive, validate_non_negative};
use serde::{Deserialize, Serialize};

impl ScheduleState {
    fn scaled(optimizer: &mut Optimizer, factor: f64) -> Result<Self> {
        let mut state = Self::new(optimizer)?;
        let rates = state.base_rates.iter().map(|rate| rate * factor).collect();
        state.apply(optimizer, rates, 0)?;
        Ok(state)
    }

    fn advance_scaled(
        &mut self,
        optimizer: &mut Optimizer,
        scale: impl FnOnce(u64) -> f64,
    ) -> Result<()> {
        let mut rates = self.current(optimizer)?;
        let epoch = self.epoch + 1;
        let factor = scale(epoch);
        for rate in &mut rates {
            *rate *= factor;
        }
        self.apply(optimizer, rates, epoch)
    }
}

fn validate_start(factor: f64, total_iters: u64) -> Result<()> {
    positive(total_iters, "total_iters")?;
    if !(factor > 0. && factor <= 1. && factor.recip().is_finite()) {
        return Err(invalid(
            "initial factor must be in (0, 1] with finite reciprocal",
        ));
    }
    Ok(())
}

/// Scales each group for a fixed number of updates, then undoes the scaling.
///
/// Construction changes the optimizer immediately. Restore the serialized
/// schedule and optimizer together to avoid applying the factor twice.
///
/// ```
/// # fn example(mut optimizer: rusttorch::optim::Optimizer) -> rusttorch::Result<()> {
/// let mut schedule = rusttorch::optim::ConstantLr::new(&mut optimizer, 0.5, 3)?;
/// schedule.step(&mut optimizer)?;
/// # Ok(()) }
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConstantLr {
    state: ScheduleState,
    factor: f64,
    total_iters: u64,
}

impl ConstantLr {
    /// Multiplies current rates by `factor` in (0, 1] for `total_iters > 0`.
    /// The reciprocal must be finite so the scaling can be reversed.
    pub fn new(optimizer: &mut Optimizer, factor: f64, total_iters: u64) -> Result<Self> {
        validate_start(factor, total_iters)?;
        Ok(Self {
            state: ScheduleState::scaled(optimizer, factor)?,
            factor,
            total_iters,
        })
    }

    /// Uses the PyTorch defaults of one third for five iterations.
    pub fn with_defaults(optimizer: &mut Optimizer) -> Result<Self> {
        Self::new(optimizer, 1. / 3., 5)
    }

    /// Advances one iteration. Only the boundary multiplies current rates by the inverse factor.
    pub fn step(&mut self, optimizer: &mut Optimizer) -> Result<()> {
        validate_start(self.factor, self.total_iters)?;
        self.state.advance_scaled(optimizer, |epoch| {
            if epoch == self.total_iters {
                self.factor.recip()
            } else {
                1.
            }
        })
    }

    accessors!();
}

/// Linearly changes the learning-rate factor over a fixed interval.
///
/// The initial factor is applied during construction. Further updates scale
/// current group rates, preserving intervening per-group adjustments.
///
/// ```
/// # fn example(mut optimizer: rusttorch::optim::Optimizer) -> rusttorch::Result<()> {
/// let mut schedule = rusttorch::optim::LinearLr::new(&mut optimizer, 0.1, 1., 10)?;
/// schedule.step(&mut optimizer)?;
/// # Ok(()) }
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearLr {
    state: ScheduleState,
    start_factor: f64,
    end_factor: f64,
    total_iters: u64,
}

impl LinearLr {
    fn validate(start_factor: f64, end_factor: f64, total_iters: u64) -> Result<()> {
        validate_start(start_factor, total_iters)?;
        if !(0.0..=1.0).contains(&end_factor) {
            return Err(invalid("end_factor must be in [0, 1]"));
        }
        Ok(())
    }

    /// Starts at a factor in (0, 1] with a finite reciprocal and reaches a
    /// factor in [0, 1] after a positive number of iterations.
    pub fn new(
        optimizer: &mut Optimizer,
        start_factor: f64,
        end_factor: f64,
        total_iters: u64,
    ) -> Result<Self> {
        Self::validate(start_factor, end_factor, total_iters)?;
        Ok(Self {
            state: ScheduleState::scaled(optimizer, start_factor)?,
            start_factor,
            end_factor,
            total_iters,
        })
    }

    /// Warms up from one third to the full rate over five iterations.
    pub fn with_defaults(optimizer: &mut Optimizer) -> Result<Self> {
        Self::new(optimizer, 1. / 3., 1., 5)
    }

    /// Advances one iteration, leaving current rates unchanged after the interval.
    pub fn step(&mut self, optimizer: &mut Optimizer) -> Result<()> {
        Self::validate(self.start_factor, self.end_factor, self.total_iters)?;
        self.state.advance_scaled(optimizer, |epoch| {
            if epoch > self.total_iters {
                return 1.;
            }
            // The common divisor cancels. Weighted sums avoid cancellation
            // when decaying to a small or zero final factor.
            let weight =
                |i| (self.total_iters - i) as f64 * self.start_factor + i as f64 * self.end_factor;
            weight(epoch) / weight(epoch - 1)
        })
    }

    accessors!();
}

/// Decays group rates by a polynomial with the given power.
///
/// ```
/// # fn example(mut optimizer: rusttorch::optim::Optimizer) -> rusttorch::Result<()> {
/// let mut schedule = rusttorch::optim::PolynomialLr::new(&optimizer, 10, 2.)?;
/// schedule.step(&mut optimizer)?;
/// # Ok(()) }
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PolynomialLr {
    state: ScheduleState,
    total_iters: u64,
    power: f64,
}

impl PolynomialLr {
    /// Uses a positive duration and a finite nonnegative power. Zero power keeps rates fixed.
    pub fn new(optimizer: &Optimizer, total_iters: u64, power: f64) -> Result<Self> {
        positive(total_iters, "total_iters")?;
        validate_non_negative("power", power)?;
        Ok(Self {
            state: ScheduleState::new(optimizer)?,
            total_iters,
            power,
        })
    }

    /// Decays linearly to zero in five iterations.
    pub fn with_defaults(optimizer: &Optimizer) -> Result<Self> {
        Self::new(optimizer, 5, 1.)
    }

    /// Scales current rates by the ratio of successive polynomial factors.
    pub fn step(&mut self, optimizer: &mut Optimizer) -> Result<()> {
        positive(self.total_iters, "total_iters")?;
        validate_non_negative("power", self.power)?;
        self.state.advance_scaled(optimizer, |epoch| {
            if epoch > self.total_iters {
                return 1.;
            }
            let remaining = self.total_iters - epoch;
            (remaining as f64 / (remaining + 1) as f64).powf(self.power)
        })
    }

    accessors!();
}

/// Cosine annealing with periodic returns to the original group rates.
///
/// Call `step` after each epoch, or pass fractional epochs to `step_at` after
/// batches. The next `step` retains the fractional offset. Both methods use
/// the group rates captured at construction, overwriting manual rate changes.
///
/// ```
/// # fn example(mut optimizer: rusttorch::optim::Optimizer) -> rusttorch::Result<()> {
/// let mut schedule = rusttorch::optim::CosineAnnealingWarmRestarts::new(&optimizer, 4, 2, 0.)?;
/// schedule.step_at(&mut optimizer, 0.5)?;
/// # Ok(()) }
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CosineAnnealingWarmRestarts {
    state: ScheduleState,
    t_0: u64,
    t_mult: u64,
    eta_min: f64,
    fraction: f64,
}

impl CosineAnnealingWarmRestarts {
    fn validate(t_0: u64, t_mult: u64, eta_min: f64) -> Result<()> {
        positive(t_0, "t_0")?;
        positive(t_mult, "t_mult")?;
        validate_non_negative("eta_min", eta_min)
    }

    /// Starts with a `t_0`-epoch period, multiplying it by `t_mult` at each
    /// restart. Both must be positive. The shared minimum must be finite and nonnegative.
    pub fn new(optimizer: &Optimizer, t_0: u64, t_mult: u64, eta_min: f64) -> Result<Self> {
        Self::validate(t_0, t_mult, eta_min)?;
        Ok(Self {
            state: ScheduleState::new(optimizer)?,
            t_0,
            t_mult,
            eta_min,
            fraction: 0.,
        })
    }

    /// Restarts every `t_0` epochs with a minimum of zero.
    pub fn with_defaults(optimizer: &Optimizer, t_0: u64) -> Result<Self> {
        Self::new(optimizer, t_0, 1, 0.)
    }

    /// Advances one epoch while retaining the current fractional offset.
    pub fn step(&mut self, optimizer: &mut Optimizer) -> Result<()> {
        let epoch = self
            .state
            .epoch
            .checked_add(1)
            .ok_or_else(|| invalid("epoch overflow"))?;
        self.advance(optimizer, epoch, self.fraction)
    }

    /// Sets the epoch directly, including fractional offsets and backward jumps.
    /// Epochs must be finite and in [0, 2⁵³) so consecutive integers remain distinct.
    pub fn step_at(&mut self, optimizer: &mut Optimizer, epoch: f64) -> Result<()> {
        if !(0.0..(1_u64 << 53) as f64).contains(&epoch) {
            return Err(invalid("epoch must be in [0, 2^53)"));
        }
        self.advance(optimizer, epoch as u64, epoch.fract())
    }

    fn advance(&mut self, optimizer: &mut Optimizer, epoch: u64, fraction: f64) -> Result<()> {
        Self::validate(self.t_0, self.t_mult, self.eta_min)?;
        if !(0.0..1.0).contains(&self.fraction) {
            return Err(invalid("invalid restart fraction"));
        }
        self.state.current(optimizer)?;
        let mut position = epoch;
        let mut period = self.t_0;
        if self.t_mult == 1 {
            position %= period;
        } else {
            // Integer boundaries avoid logarithm rounding at exact restarts.
            while position >= period {
                position -= period;
                period = period
                    .checked_mul(self.t_mult)
                    .ok_or_else(|| invalid("restart period overflow"))?;
            }
        }
        let phase = (position as f64 + fraction) / period as f64;
        let factor = (1. + (std::f64::consts::PI * phase).cos()) / 2.;
        let rates = self
            .state
            .base_rates
            .iter()
            .map(|base| self.eta_min + (base - self.eta_min) * factor)
            .collect();
        self.state.apply(optimizer, rates, epoch)?;
        self.fraction = fraction;
        Ok(())
    }

    accessors!();
}
