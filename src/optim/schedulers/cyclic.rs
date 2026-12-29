//! Triangular CyclicLR, PyTorch v2.13.0 cf30153c4c131c8164ee7798e5022d810682e2cb,
//! torch/optim/lr_scheduler.py. See THIRD_PARTY_NOTICES.md.

use super::{
    Deserialize, Optimizer, Result, ScheduleState, Serialize, invalid, validate_non_negative,
};

/// Cycles SGD learning rate and momentum in opposite directions after each
/// optimizer update. Scalar bounds apply equally to all parameter groups.
/// Serialize this scheduler alongside the optimizer at the same batch boundary.
///
/// ```
/// # fn example(store: &rusttorch::nn::VarStore, loss: &rusttorch::Tensor) -> rusttorch::Result<()> {
/// let mut opt = rusttorch::optim::Sgd::builder().build(store)?;
/// let mut cycle = rusttorch::optim::CyclicLr::new(&mut opt, 0.001, 0.01, 20, 40, 0.8, 0.9)?;
/// opt.backward_step(loss)?;
/// cycle.step(&mut opt)?;
/// assert_eq!(cycle.epoch(), 1);
/// # Ok(()) }
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CyclicLr {
    state: ScheduleState,
    max_lr: f64,
    up: u64,
    down: u64,
    base_momentum: f64,
    max_momentum: f64,
    last_momentum: f64,
}

impl CyclicLr {
    /// Sets every group's initial rate to `base_lr` and SGD momentum to
    /// `max_momentum`. Both intervals count batches and must be positive.
    /// Momentum must stay positive so existing buffers survive across cycles.
    /// Attach before training or to SGD already using momentum.
    pub fn new(
        optimizer: &mut Optimizer,
        base_lr: f64,
        max_lr: f64,
        up: u64,
        down: u64,
        base_momentum: f64,
        max_momentum: f64,
    ) -> Result<Self> {
        let mut state = ScheduleState::new(optimizer)?;
        state.base_rates.fill(base_lr);
        let mut cycle = Self {
            state,
            max_lr,
            up,
            down,
            base_momentum,
            max_momentum,
            last_momentum: max_momentum,
        };
        cycle.apply(optimizer, 0)?;
        Ok(cycle)
    }

    fn values(&self, batch: u64) -> Result<(f64, f64)> {
        let period = self
            .up
            .checked_add(self.down)
            .ok_or_else(|| invalid("cyclic interval overflow"))?;
        let base = *self
            .state
            .base_rates
            .first()
            .ok_or_else(|| invalid("missing base rate"))?;
        validate_non_negative("base_lr", base)?;
        validate_non_negative("max_lr", self.max_lr)?;
        if self.up == 0
            || self.down == 0
            || self.max_lr < base
            || self.state.base_rates.iter().any(|&v| v != base)
            || !(self.base_momentum > 0.
                && self.base_momentum <= self.max_momentum
                && self.max_momentum.is_finite())
        {
            return Err(invalid("invalid triangular cycle intervals or bounds"));
        }
        let position = batch % period;
        if position == self.up {
            return Ok((self.max_lr, self.base_momentum));
        }
        let factor = if position < self.up {
            position as f64 / self.up as f64
        } else {
            (period - position) as f64 / self.down as f64
        };
        Ok((
            base + (self.max_lr - base) * factor,
            self.max_momentum - (self.max_momentum - self.base_momentum) * factor,
        ))
    }

    fn apply(&mut self, optimizer: &mut Optimizer, batch: u64) -> Result<()> {
        let (rate, momentum) = self.values(batch)?;
        let rates = self
            .state
            .group_ids
            .iter()
            .map(|&id| (id, rate))
            .collect::<Vec<_>>();
        optimizer.apply_sgd_cycle(&rates, momentum)?;
        self.state.last_rates.fill(rate);
        self.state.epoch = batch;
        self.last_momentum = momentum;
        Ok(())
    }

    /// Advances one batch after a successful SGD update. Rejects mismatched
    /// checkpoint rates, group identities or momentum before applying a change.
    pub fn step(&mut self, optimizer: &mut Optimizer) -> Result<()> {
        let rates = self.state.current(optimizer)?;
        let (expected, momentum) = self.values(self.state.epoch)?;
        if rates != self.state.last_rates
            || rates.iter().any(|&v| v != expected)
            || self.last_momentum != momentum
            || optimizer.sgd_momentum()? != momentum
        {
            return Err(invalid("SGD and cyclic scheduler state disagree"));
        }
        self.apply(optimizer, self.state.epoch + 1)
    }
    /// Number of completed scheduler updates, counting batches.
    pub const fn epoch(&self) -> u64 {
        self.state.epoch
    }
    /// Rates for the next update in ascending group order.
    pub fn last_learning_rates(&self) -> &[f64] {
        &self.state.last_rates
    }
    /// Shared SGD momentum for the next update.
    pub const fn last_momentum(&self) -> f64 {
        self.last_momentum
    }
}
