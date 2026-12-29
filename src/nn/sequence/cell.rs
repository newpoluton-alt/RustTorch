//! Single-step recurrent layers with caller-owned state.

use super::{Init, ParameterPath, Result, RnnActivation, RustTorchError, Tensor};
use super::{invalid, product, real_parameters, same_tensor};

/// Configure a cell that advances a recurrent model by one observation.
///
/// Choose a cell for a custom time loop or to reset individual streams. For a
/// complete sequence with stacked or bidirectional layers, use [`super::RnnConfig`].
/// Inputs have shape `[input_size]` or `[batch, input_size]`. Every state has
/// the corresponding shape ending in `hidden_size`, without a layer axis.
///
/// ```
/// use rusttorch::{Device, Tensor, nn::{RnnCellConfig, VarStore}};
/// let store = VarStore::new(Device::Cpu);
/// let cell = RnnCellConfig::new(2, 4).bias(false).build_gru(&store.root())?;
/// let first = cell.forward(&Tensor::from_slice(&[0.1_f32, 0.3]), None)?;
/// let next = cell.forward(&Tensor::from_slice(&[0.2_f32, 0.5]), Some(&first))?;
/// assert_eq!(next.size(), [4]);
/// assert!(cell.bias_ih().is_none());
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct RnnCellConfig {
    input_size: i64,
    hidden_size: i64,
    bias: bool,
}

impl RnnCellConfig {
    /// Configure positive input and hidden widths with both biases enabled.
    /// See the streaming example on [`RnnCellConfig`].
    pub const fn new(input_size: i64, hidden_size: i64) -> Self {
        Self {
            input_size,
            hidden_size,
            bias: true,
        }
    }

    /// Register both bias vectors when enabled. See [`RnnCellConfig`] for a bias-free cell.
    #[must_use]
    pub const fn bias(mut self, enabled: bool) -> Self {
        self.bias = enabled;
        self
    }

    /// Register one vanilla recurrent step with tanh or ReLU. See [`RnnCell`].
    pub fn build_rnn(self, path: &ParameterPath<'_>, activation: RnnActivation) -> Result<RnnCell> {
        Ok(RnnCell {
            core: Cell::build(self, path, 1)?,
            activation,
        })
    }

    /// Register a gated recurrent unit. See [`GruCell`] for a batched example.
    pub fn build_gru(self, path: &ParameterPath<'_>) -> Result<GruCell> {
        Ok(GruCell {
            core: Cell::build(self, path, 3)?,
        })
    }

    /// Register a long short-term memory cell. See [`LstmCell`] for a two-step example.
    pub fn build_lstm(self, path: &ParameterPath<'_>) -> Result<LstmCell> {
        Ok(LstmCell {
            core: Cell::build(self, path, 4)?,
        })
    }
}

#[derive(Debug)]
struct Cell {
    config: RnnCellConfig,
    weight_ih: Tensor,
    weight_hh: Tensor,
    bias_ih: Option<Tensor>,
    bias_hh: Option<Tensor>,
}

impl Cell {
    // Registration order and uniform bounds follow torch.nn.RNNCellBase in
    // torch/nn/modules/rnn.py, PyTorch v2.13.0 (cf30153). See THIRD_PARTY_NOTICES.md.
    fn build(config: RnnCellConfig, path: &ParameterPath<'_>, gates: i64) -> Result<Self> {
        real_parameters(path)?;
        if config.input_size <= 0 || config.hidden_size <= 0 {
            return Err(invalid(
                "cell dimensions",
                "input_size and hidden_size must be positive",
            ));
        }
        let rows = product("cell gates", config.hidden_size, gates)?;
        for width in [config.input_size, config.hidden_size] {
            let count = product("cell weights", rows, width)?;
            product(
                "cell weight bytes",
                count,
                path.kind().elt_size_in_bytes() as i64,
            )?;
        }
        let bound = 1. / (config.hidden_size as f64).sqrt();
        let init = Init::Uniform {
            lo: -bound,
            up: bound,
        };
        let bias = |name| {
            config
                .bias
                .then(|| path.f_var(name, &[rows], init))
                .transpose()
        };
        Ok(Self {
            config,
            weight_ih: path.f_var("weight_ih", &[rows, config.input_size], init)?,
            weight_hh: path.f_var("weight_hh", &[rows, config.hidden_size], init)?,
            bias_ih: bias("bias_ih")?,
            bias_hh: bias("bias_hh")?,
        })
    }

    fn shape(&self, value: &Tensor, name: &'static str) -> Result<Vec<i64>> {
        same_tensor(value, &self.weight_ih, name)?;
        if value.is_sparse() || value.is_mkldnn() {
            return Err(invalid(name, "expected a dense strided tensor"));
        }
        // Query unsupported nested layouts through a fallible metadata call.
        Ok(Vec::try_from(value.f_internal_shape_as_tensor()?)?)
    }

    fn input(&self, input: &Tensor) -> Result<(Tensor, bool)> {
        let shape = self.shape(input, "cell input")?;
        if !(1..=2).contains(&shape.len()) || shape.last() != Some(&self.config.input_size) {
            return Err(invalid(
                "cell input",
                "expected [input_size] or [batch, input_size]",
            ));
        }
        let single = shape.len() == 1;
        Ok((
            if single {
                input.f_unsqueeze(0)?
            } else {
                input.shallow_clone()
            },
            single,
        ))
    }

    fn state(
        &self,
        state: Option<&Tensor>,
        input: &Tensor,
        single: bool,
        name: &'static str,
    ) -> Result<Tensor> {
        let batch = input.size()[0];
        let width = self.config.hidden_size;
        let Some(value) = state else {
            return Ok(Tensor::f_zeros(
                [batch, width],
                (input.kind(), input.device()),
            )?);
        };
        let actual = self.shape(value, name)?;
        let expected = if single {
            vec![width]
        } else {
            vec![batch, width]
        };
        if actual != expected {
            return Err(RustTorchError::ShapeMismatch {
                name: name.into(),
                expected,
                actual,
            });
        }
        Ok(if single {
            value.f_unsqueeze(0)?
        } else {
            value.shallow_clone()
        })
    }
}

fn output(value: Tensor, single: bool) -> Result<Tensor> {
    Ok(if single {
        value.f_squeeze_dim(0)?
    } else {
        value
    })
}

macro_rules! cell_parameters {
    () => {
        /// Returns the registered input matrix, with one hidden-width block per gate.
        pub fn weight_ih(&self) -> &Tensor {
            &self.core.weight_ih
        }
        /// Returns the registered hidden-state matrix in the same gate order.
        pub fn weight_hh(&self) -> &Tensor {
            &self.core.weight_hh
        }
        /// Returns the input bias unless disabled with [`RnnCellConfig::bias`].
        pub fn bias_ih(&self) -> Option<&Tensor> {
            self.core.bias_ih.as_ref()
        }
        /// Returns the hidden-state bias unless disabled with [`RnnCellConfig::bias`].
        pub fn bias_hh(&self) -> Option<&Tensor> {
            self.core.bias_hh.as_ref()
        }
    };
}

/// A tanh or ReLU recurrence for one time step.
///
/// ```
/// use rusttorch::{Device, Tensor, nn::{RnnActivation, RnnCellConfig, VarStore}};
/// let store = VarStore::new(Device::Cpu);
/// let cell = RnnCellConfig::new(2, 3).build_rnn(&store.root(), RnnActivation::Relu)?;
/// let h = cell.forward(&Tensor::from_slice(&[1_f32, -1.]), None)?;
/// assert_eq!(h.size(), [3]);
/// assert_eq!(cell.weight_ih().size(), [3, 2]);
/// assert_eq!(cell.bias_hh().unwrap().size(), [3]);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Debug)]
pub struct RnnCell {
    core: Cell,
    activation: RnnActivation,
}

impl RnnCell {
    cell_parameters!();

    /// Advance the hidden state. Pass `None` to start at zero as in [`RnnCell`].
    pub fn forward(&self, input: &Tensor, hidden: Option<&Tensor>) -> Result<Tensor> {
        let (x, single) = self.core.input(input)?;
        let h = self.core.state(hidden, &x, single, "cell hidden")?;
        let next = match self.activation {
            RnnActivation::Tanh => x.f_rnn_tanh_cell(
                &h,
                self.weight_ih(),
                self.weight_hh(),
                self.bias_ih(),
                self.bias_hh(),
            )?,
            RnnActivation::Relu => x.f_rnn_relu_cell(
                &h,
                self.weight_ih(),
                self.weight_hh(),
                self.bias_ih(),
                self.bias_hh(),
            )?,
        };
        output(next, single)
    }
}

/// A gated recurrent step. Weight blocks are ordered reset, update, new.
///
/// ```
/// use rusttorch::{Device, Kind, Tensor, nn::{RnnCellConfig, VarStore}};
/// let store = VarStore::new(Device::Cpu);
/// let cell = RnnCellConfig::new(2, 3).build_gru(&store.root())?;
/// let x = Tensor::ones([5, 2], (Kind::Float, Device::Cpu));
/// let h = cell.forward(&x, None)?;
/// assert_eq!(h.size(), [5, 3]);
/// assert_eq!(cell.weight_hh().size(), [9, 3]);
/// assert_eq!(cell.bias_ih().unwrap().size(), [9]);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Debug)]
pub struct GruCell {
    core: Cell,
}

impl GruCell {
    cell_parameters!();

    /// Return the updated hidden state, starting at zero for `None`. See [`GruCell`].
    pub fn forward(&self, input: &Tensor, hidden: Option<&Tensor>) -> Result<Tensor> {
        let (x, single) = self.core.input(input)?;
        let h = self.core.state(hidden, &x, single, "cell hidden")?;
        let next = x.f_gru_cell(
            &h,
            self.weight_ih(),
            self.weight_hh(),
            self.bias_ih(),
            self.bias_hh(),
        )?;
        output(next, single)
    }
}

/// A single LSTM update, with gate blocks ordered input, forget, cell, output.
///
/// ```
/// use rusttorch::{Device, Kind, Tensor, nn::{RnnCellConfig, VarStore}};
/// let store = VarStore::new(Device::Cpu);
/// let cell = RnnCellConfig::new(2, 3).build_lstm(&store.root())?;
/// let x = Tensor::ones([5, 2], (Kind::Float, Device::Cpu));
/// let (h, c) = cell.forward(&x, None)?;
/// let (next_h, next_c) = cell.forward(&x, Some((&h, &c)))?;
/// assert_eq!(next_h.size(), [5, 3]);
/// assert_eq!(next_c.size(), [5, 3]);
/// assert_eq!(cell.weight_ih().size(), [12, 2]);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Debug)]
pub struct LstmCell {
    core: Cell,
}

impl LstmCell {
    cell_parameters!();

    /// Advance and return `(hidden, memory)`. Both states start at zero for `None`.
    /// See [`LstmCell`] for a state-carrying loop.
    pub fn forward(
        &self,
        input: &Tensor,
        state: Option<(&Tensor, &Tensor)>,
    ) -> Result<(Tensor, Tensor)> {
        let (x, single) = self.core.input(input)?;
        let hidden = self
            .core
            .state(state.map(|s| s.0), &x, single, "cell hidden")?;
        let memory = self
            .core
            .state(state.map(|s| s.1), &x, single, "cell memory")?;
        let (h, c) = x.f_lstm_cell(
            &[&hidden, &memory],
            self.weight_ih(),
            self.weight_hh(),
            self.bias_ih(),
            self.bias_hh(),
        )?;
        Ok((output(h, single)?, output(c, single)?))
    }
}
