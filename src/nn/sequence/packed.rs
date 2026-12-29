//! Variable-length recurrent batches. Behavior follows torch.nn.utils.rnn
//! (torch/nn/utils/rnn.py) and RNN, GRU, LSTM (torch/nn/modules/rnn.py),
//! PyTorch v2.13.0, cf30153c4c131c8164ee7798e5022d810682e2cb.

use tch::{Cuda, Device, Kind, Tensor};

use super::{Gru, Lstm, Recurrent, Rnn, RnnActivation, invalid, product, same_tensor};
use crate::{DeviceSpec, Result, resolve_device};

/// Time-major rows of live observations and their batch sizes.
///
/// Build with [`pack_padded_sequence`]. The first dimension of [`Self::data`]
/// is the sum of the lengths. Metadata accessors return independent copies
/// so editing a reported permutation or batch size cannot corrupt the batch.
///
/// ```
/// use rusttorch::{Device, Kind, Tensor, nn::{pack_padded_sequence, pad_packed_sequence}};
/// let x = Tensor::ones([2, 4, 3], (Kind::Float, Device::Cpu));
/// let packed = pack_padded_sequence(&x, &[1, 3], true, false)?;
/// assert_eq!(packed.data().size(), [4, 3]);
/// assert_eq!(Vec::<i64>::try_from(packed.batch_sizes()?)?, [2, 1, 1]);
/// assert!(packed.sorted_indices()?.is_some());
/// assert!(packed.unsorted_indices()?.is_some());
/// let (dense, lengths) = pad_packed_sequence(&packed, true, 0., Some(4))?;
/// assert_eq!(dense.size(), x.size());
/// assert_eq!(Vec::<i64>::try_from(lengths)?, [1, 3]);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Debug)]
pub struct PackedSequence {
    data: Tensor,
    batch_sizes: Tensor,
    sorted_indices: Option<Tensor>,
    unsorted_indices: Option<Tensor>,
    rows: i64,
}

impl PackedSequence {
    /// Borrows the differentiable packed observations. See [`PackedSequence`].
    pub fn data(&self) -> &Tensor {
        &self.data
    }

    /// Returns active batch counts for successive time steps as a CPU int64 tensor.
    /// See [`PackedSequence`] for an example.
    pub fn batch_sizes(&self) -> Result<Tensor> {
        Ok(self.batch_sizes.f_detach_copy()?)
    }

    /// Indices that sort the batch on the data device, or `None` if
    /// `enforce_sorted` was true. See [`PackedSequence`].
    pub fn sorted_indices(&self) -> Result<Option<Tensor>> {
        Ok(self
            .sorted_indices
            .as_ref()
            .map(Tensor::f_detach_copy)
            .transpose()?)
    }

    /// Indices that restore original order on the data device, or `None`
    /// if `enforce_sorted` was true. See [`PackedSequence`].
    pub fn unsorted_indices(&self) -> Result<Option<Tensor>> {
        Ok(self
            .unsorted_indices
            .as_ref()
            .map(Tensor::f_detach_copy)
            .transpose()?)
    }

    /// Moves packed data and permutations to a resolved device, converting
    /// only the data dtype. Batch sizes stay on the CPU. The result can share
    /// storage when no conversion is needed.
    ///
    /// ```
    /// use rusttorch::{DeviceSpec, Kind, Tensor, nn::pack_sequence};
    /// let packed = pack_sequence(&[Tensor::from_slice(&[1_f32, 2.])], true)?;
    /// let batch = packed.to(DeviceSpec::Cpu, Kind::Double)?;
    /// assert_eq!(batch.data().kind(), Kind::Double);
    /// assert!(!batch.is_cuda());
    /// assert!(!batch.is_pinned()?);
    /// # Ok::<(), rusttorch::RustTorchError>(())
    /// ```
    pub fn to(&self, device: DeviceSpec, kind: Kind) -> Result<Self> {
        self.checked_shape()?;
        let device = resolve_device(device)?;
        let move_indices = |indices: &Tensor| indices.f_to_device(device);
        Ok(Self {
            data: self.data.f_to_device_(device, kind, false, false)?,
            sorted_indices: self.sorted_indices.as_ref().map(move_indices).transpose()?,
            unsorted_indices: self
                .unsorted_indices
                .as_ref()
                .map(move_indices)
                .transpose()?,
            batch_sizes: self.batch_sizes.shallow_clone(),
            rows: self.rows,
        })
    }

    /// Whether the packed data is on a CUDA device. See [`Self::to`].
    pub fn is_cuda(&self) -> bool {
        self.data.device().is_cuda()
    }

    /// Whether the packed data uses CUDA-pinned host memory. Returns false
    /// without a CUDA runtime or for non-CPU tensors. See [`Self::to`].
    pub fn is_pinned(&self) -> Result<bool> {
        Ok(self.data.device() == Device::Cpu
            && Cuda::is_available()
            && self.data.f_is_pinned(Device::Cuda(0))?)
    }

    fn with_output(&self, data: Tensor) -> Self {
        Self {
            data,
            batch_sizes: self.batch_sizes.shallow_clone(),
            sorted_indices: self.sorted_indices.as_ref().map(Tensor::shallow_clone),
            unsorted_indices: self.unsorted_indices.as_ref().map(Tensor::shallow_clone),
            rows: self.rows,
        }
    }

    fn checked_shape(&self) -> Result<Vec<i64>> {
        // The data tensor can be resized via a shallow clone. Never pass a
        // shortened buffer to a kernel that trusts the original batch sizes.
        let shape = dense_shape(&self.data)?;
        if shape.first() != Some(&self.rows) || shape.contains(&0) {
            return Err(invalid(
                "packed data",
                "data no longer matches the batch sizes",
            ));
        }
        Ok(shape)
    }

    fn restore(&self, tensor: Tensor, dim: i64) -> Result<Tensor> {
        match &self.unsorted_indices {
            None => Ok(tensor),
            Some(indices) => {
                Ok(tensor.f_index_select(dim, &indices.f_to_device(tensor.device())?)?)
            }
        }
    }
}

fn dense_shape(value: &Tensor) -> Result<Vec<i64>> {
    if !value.defined() || value.is_sparse() || value.is_mkldnn() {
        return Err(invalid(
            "packed sequence",
            "expected a defined dense tensor",
        ));
    }
    Ok(Vec::try_from(value.f_internal_shape_as_tensor()?)?)
}

/// Packs the valid prefix of each right-padded sequence, ignoring trailing values.
///
/// Input is `[time, batch, ...]` or `[batch, time, ...]` with `batch_first`.
/// Supply one length in `1..=time` per example. With `enforce_sorted`, lengths
/// must be non-increasing. Otherwise the batch is sorted automatically and
/// its original order recorded. See [`PackedSequence`] for a round trip.
pub fn pack_padded_sequence(
    input: &Tensor,
    lengths: &[i64],
    batch_first: bool,
    enforce_sorted: bool,
) -> Result<PackedSequence> {
    let shape = dense_shape(input)?;
    if shape.len() < 2 || shape.contains(&0) {
        return Err(invalid(
            "input",
            "expected nonempty time and batch dimensions",
        ));
    }
    let batch_dim = usize::from(!batch_first);
    let time = shape[1 - batch_dim];
    if lengths.len() != shape[batch_dim] as usize
        || lengths.iter().any(|length| !(1..=time).contains(length))
    {
        return Err(invalid(
            "lengths",
            "expected one length in 1..=time per batch item",
        ));
    }
    if enforce_sorted && !lengths.is_sorted_by(|left, right| left >= right) {
        return Err(invalid(
            "lengths",
            "expected non-increasing lengths when enforce_sorted is true",
        ));
    }
    let lengths = Tensor::f_from_slice(lengths)?;
    let (input, lengths, sorted_indices, unsorted_indices) = if enforce_sorted {
        (input.shallow_clone(), lengths, None, None)
    } else {
        let (lengths, order) = lengths.f_sort(0, true)?;
        let inverse = order.f_argsort(0, false)?.f_to_device(input.device())?;
        let order = order.f_to_device(input.device())?;
        let input = input.f_index_select(batch_dim as i64, &order)?;
        (input, lengths, Some(order), Some(inverse))
    };
    let (data, batch_sizes) = input.f_internal_pack_padded_sequence(&lengths, batch_first)?;
    Ok(PackedSequence {
        rows: data.size()[0],
        data,
        batch_sizes,
        sorted_indices,
        unsorted_indices,
    })
}

/// Restores a padded tensor and CPU int64 lengths in the original batch order.
///
/// Output uses the requested layout, independently of the packing layout.
/// `total_length` defaults to the longest valid sequence and may extend it
/// with `padding_value`. See [`PackedSequence`] for a round trip.
pub fn pad_packed_sequence(
    input: &PackedSequence,
    batch_first: bool,
    padding_value: f64,
    total_length: Option<i64>,
) -> Result<(Tensor, Tensor)> {
    let shape = input.checked_shape()?;
    let time = input.batch_sizes.size()[0];
    let length = total_length.unwrap_or(time);
    if length < time {
        return Err(invalid("total_length", "must cover the longest sequence"));
    }
    let batch = input.batch_sizes.f_int64_value(&[0])?;
    let elements = shape[1..]
        .iter()
        .try_fold(product("total_length", batch, length)?, |size, &dim| {
            product("total_length", size, dim)
        })?;
    product(
        "total_length",
        elements,
        input.data.f_kind()?.elt_size_in_bytes() as i64,
    )?;
    let (padded, lengths) = Tensor::f_internal_pad_packed_sequence(
        &input.data,
        &input.batch_sizes,
        batch_first,
        padding_value,
        length,
    )?;
    Ok((
        input.restore(padded, i64::from(!batch_first))?,
        input.restore(lengths, 0)?,
    ))
}

impl Recurrent {
    fn packed_batch(&self, input: &PackedSequence) -> Result<i64> {
        let shape = input.checked_shape()?;
        same_tensor(&input.data, &self.weights[0], "packed recurrent input")?;
        if shape.len() != 2 || shape[1] != self.config.input_size {
            return Err(invalid(
                "packed recurrent input",
                "expected packed rows with the configured feature width",
            ));
        }
        Ok(input.batch_sizes.f_int64_value(&[0])?)
    }

    fn packed_state(
        &self,
        input: &PackedSequence,
        state: Option<&Tensor>,
        batch: i64,
        width: i64,
    ) -> Result<Tensor> {
        if let Some(value) = state {
            dense_shape(value)?;
        }
        let hidden = self.state(state, batch, width, false)?;
        match (&input.sorted_indices, state) {
            (Some(order), Some(_)) => Ok(hidden.f_index_select(1, order)?),
            _ => Ok(hidden),
        }
    }
}

impl Rnn {
    /// Runs only valid time steps. Initial and final hidden states use original
    /// batch order. Pass `None` to start at zero. See [`Gru::forward_packed_t`].
    pub fn forward_packed_t(
        &self,
        input: &PackedSequence,
        state: Option<&Tensor>,
        training: bool,
    ) -> Result<(PackedSequence, Tensor)> {
        let batch = self.core.packed_batch(input)?;
        let state = self
            .core
            .packed_state(input, state, batch, self.core.width())?;
        let c = self.core.config;
        let run = match self.activation {
            RnnActivation::Tanh => Tensor::f_rnn_tanh_data,
            RnnActivation::Relu => Tensor::f_rnn_relu_data,
        };
        let (data, hidden) = run(
            &input.data,
            &input.batch_sizes,
            &state,
            &self.core.weights,
            c.bias,
            c.num_layers,
            c.dropout,
            training,
            c.bidirectional,
        )?;
        Ok((input.with_output(data), input.restore(hidden, 1)?))
    }
}

impl Gru {
    /// Runs only valid time steps, starting at zero or the supplied state.
    /// Hidden states use `[layers × directions, batch, hidden]` in original
    /// batch order. The packed layout is independent of the model's `batch_first`.
    ///
    /// ```
    /// use rusttorch::{Device, Kind, Tensor, nn::{RnnConfig, VarStore, pack_padded_sequence}};
    /// let store = VarStore::new(Device::Cpu);
    /// let gru = RnnConfig::new(2, 4).build_gru(&store.root())?;
    /// let x = Tensor::ones([3, 2, 2], (Kind::Float, Device::Cpu));
    /// let batch = pack_padded_sequence(&x, &[1, 3], false, false)?;
    /// let (features, state) = gru.forward_packed_t(&batch, None, true)?;
    /// assert_eq!(features.data().size(), [4, 4]);
    /// assert_eq!(state.size(), [1, 2, 4]);
    /// # Ok::<(), rusttorch::RustTorchError>(())
    /// ```
    pub fn forward_packed_t(
        &self,
        input: &PackedSequence,
        state: Option<&Tensor>,
        training: bool,
    ) -> Result<(PackedSequence, Tensor)> {
        let batch = self.core.packed_batch(input)?;
        let state = self
            .core
            .packed_state(input, state, batch, self.core.width())?;
        let c = self.core.config;
        let (data, hidden) = Tensor::f_gru_data(
            &input.data,
            &input.batch_sizes,
            &state,
            &self.core.weights,
            c.bias,
            c.num_layers,
            c.dropout,
            training,
            c.bidirectional,
        )?;
        Ok((input.with_output(data), input.restore(hidden, 1)?))
    }
}

impl Lstm {
    /// Runs only valid time steps, starting at zero or `(hidden, cell)`. Both
    /// states use original batch order and only the hidden state is projected.
    /// See [`Gru::forward_packed_t`] for the shared packing protocol.
    pub fn forward_packed_t(
        &self,
        input: &PackedSequence,
        state: Option<(&Tensor, &Tensor)>,
        training: bool,
    ) -> Result<(PackedSequence, (Tensor, Tensor))> {
        let batch = self.core.packed_batch(input)?;
        let c = self.core.config;
        let hidden = self
            .core
            .packed_state(input, state.map(|s| s.0), batch, self.core.width())?;
        let cell = self
            .core
            .packed_state(input, state.map(|s| s.1), batch, c.hidden_size)?;
        let (data, hidden, cell) = Tensor::f_lstm_data(
            &input.data,
            &input.batch_sizes,
            &[hidden, cell],
            &self.core.weights,
            c.bias,
            c.num_layers,
            c.dropout,
            training,
            c.bidirectional,
        )?;
        Ok((
            input.with_output(data),
            (input.restore(hidden, 1)?, input.restore(cell, 1)?),
        ))
    }
}

/// Where [`pad_sequence`] inserts filler values. See its example for both layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PaddingSide {
    /// Prepend padding to align the ends of sequences.
    Left,
    /// Append padding to align their starts, as required by [`pack_padded_sequence`].
    #[default]
    Right,
}

fn sequence_lengths(sequences: &[Tensor]) -> Result<Vec<i64>> {
    let first = sequences
        .first()
        .ok_or_else(|| invalid("sequences", "expected at least one sequence"))?;
    let shape = dense_shape(first)?;
    if shape.is_empty() {
        return Err(invalid("sequences", "expected a leading time dimension"));
    }
    let mut lengths = Vec::with_capacity(sequences.len());
    lengths.push(shape[0]);
    for value in &sequences[1..] {
        let current = dense_shape(value)?;
        if current.get(1..) != Some(&shape[1..]) || value.f_kind()? != first.f_kind()? {
            return Err(invalid(
                "sequences",
                "trailing dimensions and dtypes must agree",
            ));
        }
        super::ensure_device("sequence list", value, first.device())?;
        lengths.push(current[0]);
    }
    Ok(lengths)
}

/// Pads a nonempty slice of `[time, ...]` tensors to its longest entry.
/// Trailing dimensions, devices and dtypes must match. Use right padding
/// before [`pack_padded_sequence`] or [`unpad_sequence`].
///
/// ```
/// use rusttorch::{Tensor, nn::{pad_sequence, unpad_sequence, PaddingSide}};
/// let items = [Tensor::from_slice(&[1_i64, 2]), Tensor::from_slice(&[3_i64])];
/// let left = pad_sequence(&items, true, -1., PaddingSide::Left)?;
/// assert_eq!(left.int64_value(&[1, 0]), -1);
/// let right = pad_sequence(&items, false, 0., PaddingSide::Right)?;
/// let restored = unpad_sequence(&right, &[2, 1], false)?;
/// assert!(restored[1].equal(&items[1]));
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn pad_sequence(
    sequences: &[Tensor],
    batch_first: bool,
    padding_value: f64,
    padding_side: PaddingSide,
) -> Result<Tensor> {
    sequence_lengths(sequences)?;
    let side = match padding_side {
        PaddingSide::Left => "left",
        PaddingSide::Right => "right",
    };
    Ok(Tensor::f_pad_sequence(
        sequences,
        batch_first,
        padding_value,
        side,
    )?)
}

/// Splits a right-padded batch into independent tensors in batch order.
/// Provide one length in `0..=time` per example. This leaves the input layout
/// unchanged. See [`pad_sequence`] for an example.
pub fn unpad_sequence(padded: &Tensor, lengths: &[i64], batch_first: bool) -> Result<Vec<Tensor>> {
    let shape = dense_shape(padded)?;
    let batch_dim = usize::from(!batch_first);
    if shape.len() < 2
        || shape[batch_dim] as usize != lengths.len()
        || lengths.iter().any(|&n| n < 0 || n > shape[1 - batch_dim])
    {
        return Err(invalid(
            "lengths",
            "expected one length in 0..=time per batch item",
        ));
    }
    let longest = lengths.iter().copied().max().unwrap_or(0);
    let positions = Tensor::f_arange(longest, (Kind::Int64, padded.device()))?;
    padded
        .f_unbind(batch_dim as i64)?
        .into_iter()
        .zip(lengths)
        .map(|(entry, &length)| Ok(entry.f_index_select(0, &positions.f_narrow(0, 0, length)?)?))
        .collect()
}

/// Packs nonempty sequences with matching feature dimensions, devices and
/// dtypes. Pass `false` to accept any order or `true` for decreasing lengths.
///
/// ```
/// use rusttorch::{Tensor, nn::{pack_sequence, unpack_sequence}};
/// let items = [Tensor::from_slice(&[7_i64]), Tensor::from_slice(&[8_i64, 9])];
/// let packed = pack_sequence(&items, false)?;
/// assert_eq!(Vec::<i64>::try_from(packed.data())?, [8, 7, 9]);
/// assert!(unpack_sequence(&packed)?[0].equal(&items[0]));
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn pack_sequence(sequences: &[Tensor], enforce_sorted: bool) -> Result<PackedSequence> {
    let lengths = sequence_lengths(sequences)?;
    let padded = Tensor::f_pad_sequence(sequences, false, 0., "right")?;
    pack_padded_sequence(&padded, &lengths, false, enforce_sorted)
}

/// Returns each unpadded sequence in original batch order. See [`pack_sequence`].
pub fn unpack_sequence(packed: &PackedSequence) -> Result<Vec<Tensor>> {
    let (padded, lengths) = pad_packed_sequence(packed, true, 0., None)?;
    unpad_sequence(&padded, &Vec::<i64>::try_from(lengths)?, true)
}

/// Inverts a one-dimensional int64 permutation on its current device. Returns
/// `None` if no reordering was necessary. Duplicate or missing indices fail.
///
/// ```
/// use rusttorch::{Tensor, nn::invert_permutation};
/// let order = Tensor::from_slice(&[2_i64, 0, 1]);
/// let inverse = invert_permutation(Some(&order))?.unwrap();
/// assert_eq!(Vec::<i64>::try_from(inverse)?, [1, 2, 0]);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn invert_permutation(permutation: Option<&Tensor>) -> Result<Option<Tensor>> {
    let Some(order) = permutation else {
        return Ok(None);
    };
    let shape = dense_shape(order)?;
    if shape.len() != 1 || order.f_kind()? != Kind::Int64 {
        return Err(invalid(
            "permutation",
            "expected a one-dimensional int64 tensor",
        ));
    }
    let (values, inverse) = order.f_sort(0, false)?;
    let expected = Tensor::f_arange(shape[0], (Kind::Int64, order.device()))?;
    if !values.f_equal(&expected)? {
        return Err(invalid(
            "permutation",
            "indices must cover 0..length exactly once",
        ));
    }
    Ok(Some(inverse))
}
