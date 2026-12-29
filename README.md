<div align="center">

# RustTorch

**Build, train, and run neural networks in Rust.**

[![crates.io](https://img.shields.io/crates/v/rusttorch.svg)](https://crates.io/crates/rusttorch)
[![docs.rs](https://img.shields.io/docsrs/rusttorch)](https://docs.rs/rusttorch)
[![license](https://img.shields.io/crates/l/rusttorch.svg)](#license)
[![CI](https://github.com/newpoluton-alt/RustTorch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/newpoluton-alt/RustTorch/actions/workflows/ci.yml)

[Get started](#installation) · [Train a model](#example-train-a-regressor) ·
[Guides](#documentation) · [Roadmap](docs/roadmap.md) · [Contribute](CONTRIBUTING.md)

</div>

RustTorch brings tensor computation, automatic differentiation, neural-network
layers, optimizers, and typed data pipelines to Rust. Write ordinary Rust
functions, compose layers, and train on CPU or an available CUDA or MPS device.
LibTorch supplies the numerical kernels; RustTorch supplies model construction,
validation, data loading, and weight management.

Use it for image classification, time-series models, token embeddings,
attention and sequence-to-sequence models, streaming training data, and
inference inside a Rust application. The API is evolving in the 0.x series. The
[roadmap](docs/roadmap.md) separates available functionality from future work.

## Installation

Use Rust 1.88 or newer. [RustTorch 0.5.0](https://github.com/newpoluton-alt/RustTorch/releases/tag/v0.5.0)
is the previous release. This checkout targets [0.6.0](CHANGELOG.md#060---2026-12-29).
Use the source instructions until all nine crates appear on crates.io.

### From a source checkout

Run these commands from the directory where you want both projects to live.
Cargo will use the library and its sibling crates from the same checkout.

```sh
git clone --depth 1 --branch main https://github.com/newpoluton-alt/RustTorch.git RustTorch
cargo install --locked --path RustTorch/crates/rusttorch-cli
cargo new rusttorch-demo
cd rusttorch-demo
cargo add --path ../RustTorch
rusttorch setup --backend auto
```

To browse the API and tutorials without installing a runtime, run
`cargo doc -p rusttorch --no-deps --no-default-features --features doc-only --open`
from the RustTorch checkout.

### From crates.io

Once 0.6.0 is available, install the matching CLI and library. For 0.5,
use `--version 0.5.0` and `rusttorch@0.5` instead.

```sh
cargo install rusttorch-cli --version 0.6.0
cargo new rusttorch-demo
cd rusttorch-demo
cargo add rusttorch@0.6
rusttorch setup --backend auto
```

Setup selects a compatible native runtime and checks your project. The first
setup can download a large LibTorch archive. Use `--backend cpu` to select CPU
or `--backend cuda-12.6` for the managed CUDA distribution on a supported host.
See [platform setup](docs/platform-support.md) for prerequisites and runtime
library paths.

## Try 0.6 from source

Run `cargo run --locked --example cnn` to train a small convolutional classifier
on generated data, resume Adam and compare held-out predictions after PT2 and
ONNX export. [Use local MNIST files](docs/domain-data.md) to run the same workflow
with real digits. [Checkpoints](docs/checkpoint-compatibility.md) now store
optimizer tensors in binary form and still read version-one archives.

The checkout also includes [pointwise operations](docs/tensor-workflows.md#apply-a-pointwise-function),
[packed sequence models](docs/sequence-models.md#run-a-batch-of-unequal-length-sequences),
[learning-rate warmup and restarts](docs/training.md#warm-up-decay-and-restart-group-rates)
and [distribution quantiles](docs/differentiation.md#choose-a-continuous-distribution-and-compute-quantiles).

The [0.6 roadmap](docs/roadmap.md) lists measured CPU behavior and open
work for all fourteen areas. New APIs include compressed sparse and nested
tensors, activation recomputation, RAdam and Rprop, transformed distributions,
process-backed datasets and tracing of pure tensor functions.

For CPU dropout replay, custom backward functions, native operator profiling,
DLPack, c10d FileStore or trusted CPU AOTInductor inference, enable
[`native-runtime`](docs/native-runtime-capabilities.md#use-the-optional-native-runtime).
To validate a GPU, run the [device qualification checks](docs/backend-parity.md#require-a-device).

## New in 0.5

| What you want to do | Where to start |
|---|---|
| Normalize each token before attention | [Build a trainable `RmsNorm`](docs/training.md#normalize-token-embeddings-by-root-mean-square) or [share a scale with `functional::rms_norm`](docs/training.md#share-a-scale-between-two-feature-streams). |
| Explain a prediction without recording the whole validation loop | [Nest `with_grad` inside `no_grad`](docs/differentiation.md#explain-one-prediction-during-inference). Both restore the previous recording mode on return or panic unwinding. |
| Resume a training job | [Save a checkpoint and verify the next Adam update](docs/checkpoint-compatibility.md#resume-from-a-completed-update). |
| Check whether a model can be ported | [Trace a native operator and report missing APIs or untested devices](docs/api-census.md#find-a-binding-and-run-its-behavior-cases). |

## Example: train a regressor

Put this in `src/main.rs`, then run `cargo run`. Each row contains two numeric
features; the model learns one target value per row.

```rust
use rusttorch::{DeviceSpec, Result, Tensor, no_grad};
use rusttorch::nn::{Sequential, functional};
use rusttorch::optim::AdamW;

fn main() -> Result<()> {
    let mut model = Sequential::builder()
        .linear(2, 16)
        .relu()
        .linear(16, 1)
        .build(DeviceSpec::Auto)?;
    let inputs = Tensor::from_slice(&[0_f32, 0., 0., 1., 1., 0., 1., 1.])
        .f_reshape([4, 2])?.f_to_device(model.device())?;
    let targets = Tensor::from_slice(&[0_f32, 1., 1., 2.])
        .f_reshape([4, 1])?.f_to_device(model.device())?;
    let mut optimizer = AdamW::builder()
        .learning_rate(0.01)
        .build(model.var_store())?;

    model.train();
    for _ in 0..200 {
        let predictions = model.forward(&inputs)?;
        let loss = functional::mse_loss(&predictions, &targets)?;
        optimizer.backward_step(&loss)?;
    }

    model.eval();
    let predictions = no_grad(|| model.forward(&inputs))?;
    println!("predictions: {predictions:?}");
    model.save_weights("regressor.safetensors")?;
    Ok(())
}
```

For classification, make the final layer output one logit per class and use
`functional::cross_entropy` with `Int64` class indices. For inference, rebuild
the same architecture, call `load_weights("regressor.safetensors")`, switch to
`eval()`, and run the forward pass inside `no_grad`. Evaluation mode controls
layers such as dropout; `no_grad` controls gradient recording.

The [training guide](docs/training.md) covers custom models, optimizer choice,
gradient accumulation and clipping, parameter groups, loss selection, mixed
precision, and resumable training. The [sequence guide](docs/sequence-models.md)
builds a recurrent classifier and masked Transformer models.

## Example: batch a dataset

A dataset returns owned samples and its own error type. The borrowed loader is
useful for a small dataset or for debugging a preprocessing pipeline.

```rust
use std::convert::Infallible;
use rusttorch::data::{DataLoader, Dataset, SequentialSampler};

struct Rows(Vec<f32>);
impl Dataset for Rows {
    type Sample = f32;
    type Error = Infallible;
    fn len(&self) -> usize { self.0.len() }
    fn get(&self, index: usize) -> Result<f32, Infallible> {
        Ok(self.0[index])
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data = Rows(vec![2.0, 3.0, 5.0]);
    let batches = DataLoader::new(&data, SequentialSampler::new(data.len()), 2, false)?
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(batches, [vec![2.0, 3.0], vec![5.0]]);
    Ok(())
}
```

Use `DataLoader::builder(dataset)` for reusable epochs, shuffling, transforms,
worker threads, and prefetching. Use `StreamDataLoader` for explicitly sharded
streams. See the [data guide](crates/rusttorch-data/README.md) for worker
configuration, distributed sampling, memory budgets, and the supported exact
checkpoint/resume combinations.

## Features

| Need | RustTorch API |
|---|---|
| Tensor math and gradients | `Tensor`, `Kind`, `no_grad`, `with_grad`, and fallible tensor operations |
| Dense models | `nn::Linear`, `Sequential`, ReLU, GELU, Dropout, and Flatten |
| Spatial features and upsampling | Conv1d/2d/3d, transposed convolution, max/average/adaptive pooling |
| Feature normalization | LayerNorm, BatchNorm, InstanceNorm, GroupNorm, and [RmsNorm for token embeddings](docs/training.md#normalize-token-embeddings-by-root-mean-square) |
| Recurrent models | RNN, LSTM with optional projections, and GRU with explicit state |
| Numerical workflows | Indexing, views, reductions, linalg, FFT, sparse inference and validated quantization |
| Sensitivity and probability | Functional derivatives, Jacobians, Hessians, surrogate gradients and three distribution families |
| Attention and sequence models | MultiheadAttention, Transformer layers, encoder/decoder stacks |
| Learned categorical or token features | `nn::Embedding` |
| Model training | Configurable regression/classification losses and seven optimizer families |
| Training controls | Parameter groups, nine schedulers in the checkout, optimizer checkpoints, gradient clipping/scaling |
| Mixed precision | CUDA autocast with strict device selection and unwind-safe scopes |
| Input pipelines | Datasets, samplers, collation, bounded workers, streams, and checkpoints |
| Weight persistence | SafeTensors with strict validation and explicit name mappings |
| Model inspection | Named graph inputs, validation, summaries, and DOT diagrams |

`download-libtorch` is enabled by default and acquires the compatible native
runtime. For documentation builds without a native runtime, disable defaults
and enable `doc-only`. **`doc-only` cannot run a model.**

```toml
[dependencies]
rusttorch = { version = "0.6", default-features = false, features = ["doc-only"] }
```

Optional features enable data formats without changing existing tensor/model imports:

| Feature | Use case | Facade API |
|---|---|---|
| `vision` | Images, annotations, classification and detection batches | `rusttorch::vision` |
| `audio` | WAV/FLAC, resampling, spectral/Mel/MFCC features | `rusttorch::audio` |
| `text` | Local tokenizer files, padded masks and token-budget batches | `rusttorch::text` |
| `tabular` | CSV/JSONL with immutable fitted preprocessing | `rusttorch::tabular` |
| `columnar` | Add Arrow IPC/Parquet to tabular pipelines | `rusttorch::tabular` |
| `codec` | Timestamped CPU audio/video from installed FFmpeg 8 | `rusttorch::codec` |
| `full` | All of the above, including native codec linking | All domain APIs |

For example, `cargo add rusttorch@0.6 --features vision,text` enables image and
text pipelines. Each package also works directly with `rusttorch-data` and
`rusttorch-core`. Follow the [domain guide](docs/domain-data.md) for complete
examples, supported formats, finite input limits and native linking choices.

## Native runtime

RustTorch currently uses `tch` 0.26.0 and LibTorch 2.13.0. LibTorch is the C++
numerical library also used by PyTorch; your Rust application does not need a
Python training loop. You can use the managed download, an installed LibTorch
selected with `LIBTORCH`, or Python `torch` 2.13.0 selected with
`LIBTORCH_USE_PYTORCH=1`. The platform loader must find the selected shared
libraries when your executable runs.

Keep **LibTorch 2.13.0** for this release. The [2.14 evaluation](docs/pytorch-2.14-migration.md)
reproduced a training update after checkpoint restore on Linux, macOS and
Windows. The current PT2 reader rejects the new export format and the matching
Rust binding is still experimental.

`DeviceSpec::Auto` selects CUDA, then MPS, then CPU according to runtime
availability. An explicit unavailable device returns an error. Consult the
[device guide](docs/device-system.md), [CUDA guide](docs/cuda-support.md), and
[MPS guide](docs/mps-support.md) for backend requirements.

## Documentation

| Guide | Start here when you want to… |
|---|---|
| [Rust API reference](https://docs.rs/rusttorch) | Find types, methods, defaults, and Rust examples |
| [Tensor workflows](docs/tensor-workflows.md) | Index, reshape, normalize, solve systems, filter signals and use sparse data |
| [Differentiation and probability](docs/differentiation.md) | Compute sensitivities, higher derivatives, surrogate gradients and sample latent variables |
| [Models and training](docs/training.md) | Build a classifier, choose losses, schedule updates and resume training |
| [Sequence models](docs/sequence-models.md) | Train recurrent and Transformer models with state and masks |
| [Checkpoint example](examples/training_checkpoint.rs) | Restore model, optimizer, scheduler and scaler together |
| [Distributed training](docs/distributed-training.md) | Synchronize CPU processes and train with rank-local parameter/optimizer shards |
| [Deployment](docs/deployment.md) | Import/export PT2 and ONNX or compile and execute TorchScript artifacts |
| [Framework tools](docs/framework-tools.md) | Check gradients, benchmark, export traces and atomically save a complete training boundary |
| [Domain data](docs/domain-data.md) | Load image annotations, audio features, padded tokens, timestamped media and fitted tabular records |
| [Data pipelines](crates/rusttorch-data/README.md) | Load, transform, batch, and resume training data |
| [Graph guide](docs/graph-system.md) | Inspect named inputs, branches, and execution order |
| [Model interoperability](docs/model-interoperability.md) | Exchange weights with another model implementation |
| [Platform setup](docs/platform-support.md) | Configure the native runtime for your machine |
| [Architecture](docs/architecture.md) | Understand ownership and execution boundaries |
| [Roadmap](docs/roadmap.md) | See implementation priorities and remaining capabilities |
| [API census maintenance](docs/api-census.md) | Refresh the pinned inventory and validate scoped compatibility claims |
| [Compatibility evidence](docs/api-coverage.md) | Check exact tested scopes and source references |

PyTorch is the behavioral reference for compatibility tests and weight exchange.
It appears in provenance and interoperability guides for that reason. The
long-term goal is to provide its framework functionality through RustTorch
APIs; [current coverage](docs/api-coverage.md) is narrower. Python runtime
features need explicit Rust equivalents, and planned functionality is not a
support claim.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before proposing an API change. It covers
issue-first discussion, focused tests, examples, compatibility evidence, source
attribution, and DCO sign-off. The [maintainer guide](docs/maintainer-guide.md)
describes review and release checks.

[Code of conduct](CODE_OF_CONDUCT.md) · [Governance](GOVERNANCE.md) ·
[Support](SUPPORT.md) · [Security](SECURITY.md)

## License

RustTorch is available under the [MIT License](LICENSE-MIT) or
[Apache License 2.0](LICENSE-APACHE), at your option. Dependencies and upstream
behavioral references retain their own terms; see
[third-party notices](THIRD_PARTY_NOTICES.md). RustTorch is independent of the
PyTorch Foundation.
