//! Configuration for dense RAdam and Rprop, matching PyTorch 2.13.0
//! cf30153c4c131c8164ee7798e5022d810682e2cb, torch/optim/{radam,rprop}.py.
use super::{Algorithm, Optimizer, Result, VarStore};

/// Rectified Adam. Starts with bias-corrected momentum, then rectifies
/// the adaptive step once the estimated variance has enough observations.
///
/// ```
/// # fn example(store: &rusttorch::nn::VarStore) -> rusttorch::Result<()> {
/// let optimizer = rusttorch::optim::RAdam::builder()
///     .learning_rate(0.001).weight_decay(0.01).decoupled_weight_decay(true)
///     .build(store)?;
/// # Ok(()) }
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RAdam {
    learning_rate: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    decoupled: bool,
    maximize: bool,
}

impl Default for RAdam {
    fn default() -> Self {
        Self {
            learning_rate: 0.001,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.,
            decoupled: false,
            maximize: false,
        }
    }
}

impl RAdam {
    /// Starts with lr 0.001, betas (0.9, 0.999), epsilon 1e-8 and no decay.
    #[must_use]
    pub fn builder() -> Self {
        Self::default()
    }
    /// Sets the nonnegative learning rate.
    #[must_use]
    pub const fn learning_rate(mut self, value: f64) -> Self {
        self.learning_rate = value;
        self
    }
    /// Sets the first and second moment factors, each in `[0, 1)`.
    #[must_use]
    pub const fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }
    /// Sets the nonnegative denominator stabilizer.
    #[must_use]
    pub const fn eps(mut self, value: f64) -> Self {
        self.eps = value;
        self
    }
    /// Sets the nonnegative weight decay coefficient.
    #[must_use]
    pub const fn weight_decay(mut self, value: f64) -> Self {
        self.weight_decay = value;
        self
    }
    /// If enabled, applies weight decay directly to parameters before the update.
    #[must_use]
    pub const fn decoupled_weight_decay(mut self, value: bool) -> Self {
        self.decoupled = value;
        self
    }
    /// If enabled, maximizes the objective while retaining regularization.
    #[must_use]
    pub const fn maximize(mut self, value: bool) -> Self {
        self.maximize = value;
        self
    }
    /// Validates the options and attaches to a parameter store.
    pub fn build(self, store: &VarStore) -> Result<Optimizer> {
        Optimizer::new(
            store,
            Algorithm::RAdam {
                beta1: self.beta1,
                beta2: self.beta2,
                eps: self.eps,
                decoupled: self.decoupled,
                maximize: self.maximize,
            },
            self.learning_rate,
            self.weight_decay,
        )
    }
}

/// Resilient backpropagation with an independent step size per parameter element.
/// A change in gradient sign shrinks the step size and skips that element's update.
/// Weight decay is unsupported.
///
/// ```
/// # fn example(store: &rusttorch::nn::VarStore) -> rusttorch::Result<()> {
/// let optimizer = rusttorch::optim::Rprop::builder().etas(0.5, 1.2)
///     .step_sizes(1e-6, 0.1).build(store)?;
/// # Ok(()) }
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rprop {
    learning_rate: f64,
    decrease: f64,
    increase: f64,
    min: f64,
    max: f64,
    maximize: bool,
}
impl Default for Rprop {
    fn default() -> Self {
        Self {
            learning_rate: 0.01,
            decrease: 0.5,
            increase: 1.2,
            min: 1e-6,
            max: 50.,
            maximize: false,
        }
    }
}
impl Rprop {
    /// Starts at 0.01 with step factors (0.5, 1.2) and bounds (1e-6, 50).
    #[must_use]
    pub fn builder() -> Self {
        Self::default()
    }
    /// Sets the initial step size, used at each parameter's first gradient.
    #[must_use]
    pub const fn learning_rate(mut self, value: f64) -> Self {
        self.learning_rate = value;
        self
    }
    /// Sets the shrink factor in (0, 1) and the growth factor above one.
    #[must_use]
    pub const fn etas(mut self, decrease: f64, increase: f64) -> Self {
        self.decrease = decrease;
        self.increase = increase;
        self
    }
    /// Bounds each updated step size within a finite nonnegative interval.
    #[must_use]
    pub const fn step_sizes(mut self, min: f64, max: f64) -> Self {
        self.min = min;
        self.max = max;
        self
    }
    /// If enabled, maximizes the objective.
    #[must_use]
    pub const fn maximize(mut self, value: bool) -> Self {
        self.maximize = value;
        self
    }
    /// Validates the options and attaches to a parameter store.
    pub fn build(self, store: &VarStore) -> Result<Optimizer> {
        Optimizer::new(
            store,
            Algorithm::Rprop {
                decrease: self.decrease,
                increase: self.increase,
                min: self.min,
                max: self.max,
                maximize: self.maximize,
            },
            self.learning_rate,
            0.,
        )
    }
}
