# Sequence models

RustTorch provides recurrent networks for ordered observations and attention
models for token or feature sequences. Layers register their parameters in a
`VarStore`, so a model can combine embeddings, sequence processing, prediction
heads, optimizers, and checkpoints without copying weights between components.

## Classify a time series with an LSTM

Each observation below contains three measurements. A unidirectional LSTM reads
five observations and a linear head predicts one of two classes from the final
output. The example performs a complete training update.

```rust
use rusttorch::{
    Device, Kind, Tensor,
    nn::{LinearConfig, RnnConfig, VarStore, functional},
    optim::Adam,
};

fn main() -> rusttorch::Result<()> {
    let store = VarStore::new(Device::Cpu);
    let encoder = RnnConfig::new(3, 8)
        .num_layers(2)
        .dropout(0.1)
        .batch_first(true)
        .build_lstm(&(store.root() / "encoder"))?;
    let classifier = LinearConfig::new(8, 2).build(&(store.root() / "classifier"))?;
    let mut optimizer = Adam::builder().learning_rate(0.001).build(&store)?;

    let observations = Tensor::arange(30, (Kind::Float, Device::Cpu)).reshape([2, 5, 3]) / 30.;
    let labels = Tensor::from_slice(&[0_i64, 1]);
    let (features, (_hidden, _cell)) = encoder.forward_t(&observations, None, true)?;
    let logits = classifier.forward(&features.select(1, 4))?;
    let loss = functional::cross_entropy(&logits, &labels)?;
    optimizer.backward_step(&loss)?;
    assert_eq!(logits.size(), [2, 2]);
    assert!(loss.double_value(&[]).is_finite());
    Ok(())
}
```

`RnnConfig::build_gru` creates a smaller gated encoder with one hidden-state
tensor. `build_rnn` creates a vanilla network with `RnnActivation::Tanh` or
`RnnActivation::Relu`. All three families support stacked layers, optional
biases, reverse directions, and dropout between layers. A single-layer model
has no intervening layer to which recurrent dropout can apply.

Input defaults to `[time, batch, features]`; `batch_first(true)` switches to
`[batch, time, features]`. Unbatched input is always `[time, features]`.
Hidden states remain `[layers * directions, batch, hidden_width]` in either
batched layout. For unbatched input the batch dimension is omitted.
Bidirectional output concatenates the two directions along the feature axis.
LSTM `projection(width)` reduces the output and hidden-state widths; its cell
state retains the original `hidden_size`.

## Continue a stream with explicit recurrent state

Carry the final state into the next chunk when observations belong to the same
stream. Reset to `None` at a new independent sequence. This example uses a GRU
in evaluation mode and detaches the state, which also prevents retaining the
previous chunk's autograd graph during truncated sequence training.

```rust
use rusttorch::{
    Device, Kind, Tensor,
    nn::{RnnConfig, VarStore},
};

fn main() -> rusttorch::Result<()> {
    let store = VarStore::new(Device::Cpu);
    let encoder = RnnConfig::new(3, 6)
        .batch_first(true)
        .build_gru(&store.root())?;
    let first_chunk = Tensor::ones([2, 4, 3], (Kind::Float, Device::Cpu));
    let next_chunk = Tensor::zeros([2, 2, 3], (Kind::Float, Device::Cpu));
    let (_first_features, state) = encoder.forward_t(&first_chunk, None, false)?;
    let state = state.f_detach()?;
    let (next_features, final_state) = encoder.forward_t(&next_chunk, Some(&state), false)?;
    assert_eq!(next_features.size(), [2, 2, 6]);
    assert_eq!(final_state.size(), [1, 2, 6]);
    Ok(())
}
```

The same protocol uses `(hidden, cell)` for an LSTM. Continuous forward-only
streams require a unidirectional model because a reverse direction needs
future observations and changes its result when chunk boundaries change.

## Run a batch of unequal-length sequences

Dense recurrent layers update their state even on zero padding. For a batch
of right-padded sequences, pack the valid prefixes so the recurrent kernel
stops each example at its actual length. This example uses a bidirectional
GRU and keeps the original order of three recordings.

```rust
use rusttorch::{
    Device, Kind, Tensor,
    nn::{RnnConfig, VarStore, pack_padded_sequence, pad_packed_sequence},
};

fn main() -> rusttorch::Result<()> {
    let store = VarStore::new(Device::Cpu);
    let encoder = RnnConfig::new(2, 4)
        .bidirectional(true)
        .build_gru(&store.root())?;
    let x = Tensor::randn([3, 5, 2], (Kind::Float, Device::Cpu))
        .set_requires_grad(true);
    let lengths = [2, 4, 1];
    let packed = pack_padded_sequence(&x, &lengths, true, false)?;
    let (encoded, hidden) = encoder.forward_packed_t(&packed, None, true)?;
    assert_eq!(encoded.data().size(), [7, 8]);
    assert_eq!(hidden.size(), [2, 3, 4]);
    let (dense, restored) = pad_packed_sequence(&encoded, true, 0., Some(5))?;
    assert_eq!(dense.size(), [3, 5, 8]);
    assert_eq!(Vec::<i64>::try_from(restored)?, lengths);
    encoded.data().square().mean(Kind::Float).f_backward()?;
    assert!(x.grad().defined());
    Ok(())
}
```

Pass one positive length per example as a Rust `&[i64]`. Lengths beyond the
input time dimension are rejected before dispatch. The final packing argument
is `enforce_sorted`. Set it to `true` for batches already ordered by decreasing
length, including ties. With `false`, the packed data is sorted internally.
Initial and final states, padded outputs and returned lengths always follow the
original batch order. Packing and padding each take their own `batch_first`
flag. The layer's layout setting applies only to dense input. Use `None` for
the padded length to stop at the longest valid sequence.

`Rnn`, `Gru` and `Lstm` all accept a `PackedSequence` via `forward_packed_t`.
A subsequent recurrent layer can consume the packed output directly. For a
projected LSTM, the hidden state uses the projection width and the cell state
uses the original hidden width. Both have shape `[layers × directions, batch,
width]`. Packing and padding also support token IDs or labels without a feature
axis. The recurrent kernels expect one feature axis matching the input width.

For a slice of recordings, `pack_sequence(&items, false)?` infers the lengths
from their leading dimensions and `unpack_sequence(&encoded)?` returns the
individual outputs in the same order. Use `pad_sequence` for a dense batch
with either `PaddingSide::Left` or `PaddingSide::Right`. Only right-padded
batches can go straight into `pack_padded_sequence` or `unpad_sequence`.
The latter accepts zero lengths and leaves the caller's tensor layout unchanged.
List entries must have matching trailing dimensions, dtype and device.

Use `packed.to(DeviceSpec::Cpu, Kind::Double)?` to change the data's device
and dtype together. Batch sizes stay on the CPU. The sorting and inverse
indices stay on the same device as the data and retain their integer dtype.
You can inspect these with `sorted_indices()` and `unsorted_indices()`.
Both return copies. `invert_permutation` also accepts an optional permutation
and checks that it includes each batch index exactly once.

## Update a recurrent cell one observation at a time

Use `RnnCellConfig` when you control the time loop, for example when receiving
one sensor reading at a time. This example carries both LSTM states and
differentiates the last prediction through both readings.

```rust
use rusttorch::{Device, Kind, Tensor, nn::{RnnCellConfig, VarStore}};

fn main() -> rusttorch::Result<()> {
    let store = VarStore::new(Device::Cpu);
    let cell = RnnCellConfig::new(2, 4).build_lstm(&(store.root() / "sensor"))?;
    let first = Tensor::from_slice(&[0.1_f32, 0.3]).set_requires_grad(true);
    let second = Tensor::from_slice(&[0.2_f32, 0.5]);
    let (hidden, memory) = cell.forward(&first, None)?;
    let (prediction, _) = cell.forward(&second, Some((&hidden, &memory)))?;
    prediction.square().mean(Kind::Float).f_backward()?;
    assert_eq!(prediction.size(), [4]);
    assert!(first.grad().defined());
    assert!(cell.weight_hh().grad().defined());
    Ok(())
}
```

`build_rnn` accepts `RnnActivation::Tanh` or `RnnActivation::Relu`. Both
the vanilla RNN and `build_gru` use a single hidden tensor, so the next call
is `cell.forward(&next, Some(&hidden))`. Passing `None` starts a new stream
at zero. Detach every carried state to truncate backpropagation.

| Input to one step | Shape of each state |
|---|---|
| `[input_size]` | `[hidden_size]` |
| `[batch, input_size]` | `[batch, hidden_size]` |

Use positive widths and the same floating-point dtype and device as the
parameters. Cells register `weight_ih`, `weight_hh`, `bias_ih` and `bias_hh`
under their model path. The example uses `sensor.weight_ih`. Calling
`.bias(false)` before building omits both biases. Single-step cells have no
layer suffix, time axis, projection, bidirectional mode or internal dropout.

## Encode token features with attention

An encoder lets each position use information from the other visible positions.
Use a padding mask to exclude padded keys and a causal mask when predicting
later tokens must not reveal their contents. `true` means a position is blocked;
floating-point masks instead add directly to attention scores.

```rust
use rusttorch::{
    Device, Kind, Tensor,
    nn::{AttentionMask, TransformerActivation, TransformerConfig, VarStore},
};

fn main() -> rusttorch::Result<()> {
    let store = VarStore::new(Device::Cpu);
    let encoder = TransformerConfig::new(8, 2)
        .dim_feedforward(16)
        .activation(TransformerActivation::Gelu)
        .norm_first(true)
        .batch_first(true)
        .build_encoder(&(store.root() / "encoder"), 2, true)?;

    // Supply embeddings and positional information from your model.
    let token_features = Tensor::randn([2, 4, 8], (Kind::Float, Device::Cpu));
    let padding =
        Tensor::from_slice(&[false, false, false, true, false, false, true, true]).reshape([2, 4]);
    let encoded = encoder.forward_t(
        &token_features,
        AttentionMask {
            key_padding: Some(&padding),
            ..Default::default()
        },
        false,
    )?;
    assert_eq!(encoded.size(), [2, 4, 8]);
    Ok(())
}
```

Padding masks exclude keys, not query positions. Exclude padded targets from
the training loss separately. `MultiheadAttentionConfig` provides attention
without feed-forward or normalization layers; `forward_t` returns the output
and averaged attention maps, `forward_per_head_t` returns maps for each head,
and `forward_without_weights_t` computes only the output using native scaled
dot-product attention. Output-only attention contributes zero features for a
fully blocked row before its output projection. Returned attention maps use
ordinary softmax, which yields NaNs for a fully blocked row.

## Attend to keys and values of different widths

For cross-attention, set `kdim` to the width of each key and `vdim` to the
width of each value. Each defaults independently to the query width. The
model projects all three into the query feature space before dividing them
among heads. Only the query width must be divisible by the number of heads.

```rust
use rusttorch::{Device, Kind, Tensor, nn::{AttentionMask, MultiheadAttentionConfig, VarStore}};

fn main() -> rusttorch::Result<()> {
    let store = VarStore::new(Device::Cpu);
    let attention = MultiheadAttentionConfig::new(8, 2)
        .kdim(3).vdim(5).batch_first(true).build(&store.root())?;
    let options = (Kind::Float, Device::Cpu);
    let queries = Tensor::randn([2, 4, 8], options);
    let keys = Tensor::randn([2, 7, 3], options);
    let values = Tensor::randn([2, 7, 5], options);
    let (output, weights) = attention.forward_t(
        &queries, &keys, &values, AttentionMask::default(), false,
    )?;
    assert_eq!(output.size(), [2, 4, 8]);
    assert_eq!(weights.size(), [2, 4, 7]);
    Ok(())
}
```

Keys and values must describe the same source positions, with matching
batch sizes. All three inputs must share a dtype and device with the layer.
Use `forward_t`, `forward_per_head_t` or `forward_without_weights_t` with
separate inputs. The single-input `Module` interface requires equal widths.

## Translate source features into a target sequence

The complete `Transformer` first encodes the source and then lets every decoder
layer attend to both the target prefix and the encoder's memory. Its result is
a feature vector per target position; add a linear vocabulary head and a token
loss for a language task, or a regression head for predicted measurements.

```rust
use rusttorch::{
    Device, Kind, Tensor,
    nn::{AttentionMask, TransformerConfig, TransformerMasks, VarStore},
};

fn main() -> rusttorch::Result<()> {
    let store = VarStore::new(Device::Cpu);
    let transformer = TransformerConfig::new(8, 2)
        .dim_feedforward(16)
        .num_encoder_layers(2)
        .num_decoder_layers(2)
        .batch_first(true)
        .build(&store.root())?;

    let source = Tensor::randn([2, 5, 8], (Kind::Float, Device::Cpu));
    let target_prefix = Tensor::randn([2, 3, 8], (Kind::Float, Device::Cpu));
    let source_padding = Tensor::from_slice(&[
        false, false, false, false, true, false, false, false, true, true,
    ])
    .reshape([2, 5]);
    let source_mask = AttentionMask {
        key_padding: Some(&source_padding),
        ..Default::default()
    };
    let decoded = transformer.forward_t(
        &source,
        &target_prefix,
        TransformerMasks {
            source: source_mask,
            target: AttentionMask {
                causal: true,
                ..Default::default()
            },
            memory: source_mask,
        },
        false,
    )?;
    assert_eq!(decoded.size(), [2, 3, 8]);
    Ok(())
}
```

Pass source padding to both the encoder and the decoder's memory attention.
The target's causal restriction only controls decoder self attention. During
teacher-forced next-token training, supply the target sequence shifted right
as decoder input and compare predictions with the unshifted targets.

Use `forward_t(..., true)` to enable dropout during training and `false` for
deterministic evaluation. Recurrent modules, multihead attention, encoder
layers, and encoder stacks also implement `Module`, so they can be constructed
with `Sequential::builder().layer(...)`. That interface uses zero recurrent
state, unmasked self attention, and output features only; use the explicit
methods for state, masks, or decoder memory. `Module::forward` defaults to
evaluation, while `Sequential` passes its current training mode.

## Save and inspect a sequence model

Use `rusttorch::interop::save_state_dict` and `load_state_dict` with the shared
`VarStore`, and rebuild the same configuration before loading. Recurrent names
include `encoder.weight_ih_l0`, `encoder.weight_hh_l0`, and `_reverse` suffixes.
Transformer stacks use `encoder.layers.0.self_attn.in_proj_weight`,
`decoder.layers.0.multihead_attn.in_proj_weight`, and named `linear`/`norm`
parameters. All layers, directions, and normalization parameters participate
in optimizer updates and state dictionaries.

Equal-width attention keeps the existing `in_proj_weight` layout. If either
source width differs, the layer registers `q_proj_weight`, `k_proj_weight`
and `v_proj_weight` separately. The optional `in_proj_bias` remains packed
in query, key, value order. Rebuild the layer with the same widths before
loading its weights.

Appended bias or zero tokens, nested tensors and key/value caches remain
outside this API. Transformer stacks operate on
dense tensors and supply neither token embeddings nor positional encodings.
Tests currently provide CPU numerical evidence; accelerator support must be
verified on the intended hardware before making backend-specific claims.
