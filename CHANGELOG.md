# Changelog

All notable changes are recorded here. The 0.x series does not yet promise API
or graph-format stability.

## Unreleased

## 0.6.0 - 2026-12-29

- Infer input width with `lazy::LazyLinear`, cycle SGD learning rates and
  momentum together and [transfer named Adam or AdamW state](docs/checkpoint-compatibility.md#resume-named-adam-training-across-languages)
  between Python and Rust.
- [Partition CPU tensors](docs/distributed-training.md#split-a-tensor-across-one-rank-axis)
  across one rank axis with explicit replicas, uneven shards and partial sums.

- Construct compressed sparse matrices, strided nested tensors and complex
  views. Add per-channel quantization, fake quantization and 20 paired layout
  checks. The [coverage report](docs/api-coverage.md) describes the exact scope.
- Recompute deterministic activations with an explicit reverse step. Add
  trainable PReLU, GLU and other [activation layers](docs/training.md).
- Add checkpointable RAdam and Rprop, scalar constraints and transformations
  of Normal variables, and analytical KL for three same-family pairs.
- Load batches from a trusted process with a timeout and a file-backed
  tensor exchange. Add RGB normalization, quarter turns, vertical flips,
  audio pre-emphasis and temporal deltas.
- Trace a pure Rust tensor function with fixed input guards. The optional
  native runtime also loads trusted single-input CPU AOTInductor packages,
  exchanges CPU DLPack data and provides c10d file rendezvous.
- Register a unary operator, define a backward function, install a removable
  gradient hook and measure native host dispatch times with `native-runtime`.
  [Accelerator RNG, events, streams and CUDA memory counters](docs/native-runtime-capabilities.md)
  require physical-device qualification. No new accelerator pass is claimed.
- **Migration**. Review exhaustive matches on new optimizer and deployment
  variants. Keep PyTorch 2.13.0 and tch 0.26.0. Read the safety contracts
  before using native code loading, shared storage or callback APIs.

- Add [113 pointwise functions](docs/tensor-workflows.md#apply-a-pointwise-function).
  The CPU comparison suite covers their values and metadata plus 79 tensor
  methods and properties. Of these 192 checks, 175 also compare derivatives.
- Compute Jacobian and Hessian blocks, Hessian-vector products and gradients
  for disconnected arguments. The optional native runtime adds scoped `vmap`.
  [Gradient checks](docs/framework-tools.md#verify-a-custom-loss-or-transform)
  support multiple inputs, multiple outputs and second derivatives.
- Train [packed recurrent models](docs/sequence-models.md#run-a-batch-of-unequal-length-sequences)
  with variable-length sequences, unsorted inputs and explicit padding sides.
- Schedule group learning rates with `ConstantLr`, `LinearLr`, `PolynomialLr`
  or `CosineAnnealingWarmRestarts`. Save and restore each schedule with serde.
- Add Exponential, Uniform, Laplace and Cauchy distributions. Normal now
  exposes the CDF, inverse CDF, standard deviation and mode.

- Resume CPU dropout and other stochastic operations using the opt-in
  [native runtime](docs/native-runtime-capabilities.md#use-the-optional-native-runtime).
  It adds shared CPU RNG snapshots, a private CPU generator and scoped
  forward-mode differentiation through `forward_jvp` and `forward_jvp_many`.
  The default build also provides multi-output reverse products with `vjp_many`.
- Write [version-two training checkpoints](docs/checkpoint-compatibility.md)
  with binary optimizer tensors. The reader accepts versions one and two.
  Keep v1 files for older RustTorch readers. The standalone optimizer state
  format is unchanged.
- Add [RNN, GRU and LSTM cells](docs/sequence-models.md) with optional
  initial state, optional biases and batched or unbatched inputs. Cross-attention
  accepts separate key and value widths through `kdim` and `vdim`.
- Support per-shard batching and `drop_last` through the stream loader's
  `worker_local_batches()` option. Global batching remains the default.
- Add `Conv2d`, `MaxPool2d`, `BatchNorm2dEval`, `GlobalAvgPool2d` and `Softmax`
  to portable PT2 and ONNX interchange.
  Update exhaustive matches on `deployment::Operator` for the five new
  variants. See the [CNN training and export example](examples/cnn.rs).
- Expand the [paired comparison suite](docs/api-census.md) and add
  [required-device checks](docs/backend-parity.md#require-a-device) and a
  [three-way CPU MLP benchmark](docs/framework-tools.md).

## 0.5.0 - 2026-12-14

- Normalize token features with [`nn::RmsNorm` and `nn::RmsNormConfig`](docs/training.md#normalize-token-embeddings-by-root-mean-square)
  or pass an existing scale to `nn::functional::rms_norm`. CPU and Apple MPS
  comparisons cover noncontiguous inputs, gradients and scale reset.
- Restore the calling thread's gradient mode when a `no_grad` closure unwinds,
  including nested inference within a training loop. Use `with_grad` to
  compute an input gradient inside that inference scope.
- [Restore a training checkpoint](docs/checkpoint-compatibility.md) and
  reproduce the next Adam update in a fresh model.
- Add [offline compatibility checks and gap reports](docs/api-census.md#find-a-binding-and-run-its-behavior-cases)
  for native operator bindings, Rust APIs and recorded behavior by device.
- Keep LibTorch 2.13.0 and `tch` 0.26.0. The [2.14 evaluation](docs/pytorch-2.14-migration.md)
  found an incompatible PT2 export and an experimental Rust binding.
- Update the pinned uv setup action in CI and release builds to retry transient
  manifest-fetch failures; preserve uv 0.12.3 and disabled dependency caching.

## 0.4.0 - 2026-09-13

- Add bounded CPU TCP process groups, collectives and point-to-point messages;
  explicit replicated gradient synchronization; functional training with real
  parameter, gradient and optimizer shards; coordinated resume/consolidation
  and world-size resharding, checked against native CPU Gloo/DDP/FSDP references.
- Add validated portable model graphs with shape guards and conditional
  branches; pinned PT2 and ONNX IR 10/opset 18 import/export; real TorchScript
  compilation, artifact execution and cross-language numerical round trips.
- Add optional `rusttorch-vision`, `rusttorch-codec`, `rusttorch-audio`,
  `rusttorch-text` and `rusttorch-tabular` packages. Image/annotation transforms,
  timestamped media, spectral features, token-budget batches and fitted
  CSV/JSONL/Arrow/Parquet records share the existing loader and resource limits.
- Add tensor comparison diagnostics, bounded finite-difference gradient checks,
  user-region Chrome traces, synchronized benchmark statistics and serializable
  task-local tensor RNG. Add atomic, non-overwriting training checkpoints for
  model/optimizer and typed application state, with exact next-update tests.
- Publish practical distributed, deployment, domain-data and framework-tool
  tutorials in GitHub and Rustdoc; include all optional APIs on docs.rs. Expand
  nine-crate release provenance, Rust 1.88 and portable/native feature checks.
- Preserve affine biases on affected macOS MPS runtimes by using separate
  matrix multiplication and bias addition in RustTorch layers, attention
  projections and portable deployment. Outputs and gradients remain on MPS.
- Preserve existing facade imports and DataLoader semantics. **Migration:**
  the new domain APIs are opt-in; `codec` requires installed FFmpeg 8 development
  libraries. New versioned Rust checkpoint and portable graph schemas are
  separate from Python pickle. Existing SafeTensors model weights retain their
  names and shapes. See the guides for supported operators and format limits.

## 0.3.0 - 2026-09-12

- Add tensor workflows for indexing, alias-aware reshaping, standardization,
  least squares, spectral filtering, sparse matrices and inference quantization;
  document native linear algebra, special functions and layout boundaries.
- Add scalar functional gradients, fixed-seed vector products, Jacobians,
  Hessians and algebraic surrogate gradients. Add Normal, Bernoulli and
  Categorical sampling, scores and entropy with CPU numerical parity.
- Publish full training, sequence, tensor and differentiation tutorials as
  navigable Rustdoc pages. Expand DataLoader, builder, stream and checkpoint
  documentation with complete task examples and inline facade documentation.
- Fix the Windows stream test's false end-of-stream assertion under a 1 ns
  deadline; preserve the queued-record behavior and deterministic terminal tests.
- Add a pinned semantic API/schema census, explicit per-symbol dispositions,
  offline validation and reproducible maintainer refresh tooling.
- Record branch naming rules: `b/` features, `f/` fixes and descriptive prefixes
  for other contributions; do not create branches with `codex/`.


- Add BatchNorm/InstanceNorm1d/2d/3d, GroupNorm, transposed convolution,
  max/average/adaptive pools, seven activation layers, and generic registered
  `SequentialBuilder::layer` composition. Persist normalization buffers.
- Add RNN, LSTM with projections, GRU, masked multi-head attention, Transformer
  encoder/decoder layers, stacks and full sequence-to-sequence models.
- Add configurable regression and classification losses; optimizer parameter
  groups and versioned named moment checkpoints; Adagrad, Adadelta and Adamax;
  five learning-rate schedulers with serializable state.
- Add CUDA autocast with panic restoration and a dense-gradient scaler with
  nonfinite update skipping, accumulation, clipping and checkpoint support.
- Add executable image/sequence training guides and a composite checkpoint
  example that verifies the next update exactly after restoring all state.
- Fix Linear initialization to draw weights before bias from the fan-in uniform
  distribution. **Migration:** freshly initialized models now produce different
  seeded parameters from 0.2.0. Existing saved weights keep their names/shapes
  and load unchanged. See issue #10 and `docs/training.md` for training-state
  format and supported optimizer options.
- Use fallible tensor updates with explicit optimizer moments. Existing `step`
  and `zero_grad` methods remain; use `try_step` and `try_zero_grad` for error
  propagation. Move models to their final dtype/device before constructing an
  optimizer. Checkpoints reject inconsistent live parameter/moment metadata.

- Add fallible 1D/2D/3D convolution, layer normalization, and embedding layers
  with validated configuration, named parameters, and CPU forward/gradient tests.
- Expose the existing parameter store and parameter paths through `rusttorch::nn`
  for custom models that import only RustTorch APIs.
- Return typed errors for undefined model inputs and non-differentiable
  parameter dtypes instead of panicking or poisoning the parameter store.
- Add AdamW and RMSprop builders, learning-rate adjustment, and fallible gradient
  clipping, with multi-step optimizer parity coverage.
- Replace docs.rs implementation inventories with RustTorch tutorials and use
  cases; add a models/training guide and an explicit framework coverage roadmap.
- Complete loader examples for distributed epochs and exact prefetched resume,
  correct checkpoint/lifecycle documentation, and report repeatable benchmark
  samples with warmups and variance. Expand CI to execute doctests and loader
  integration tests and examples across platform lanes.

## 0.2.0 - 2026-09-09

- Add the shared `rusttorch-core` and `rusttorch-data` workspace crates.
- Add typed datasets, samplers, collation, threaded map and stream loaders,
  bounded prefetch, distributed sharding, memory budgets, and pinning.
- Add exact checkpoint/resume for the documented map and sharded-stream modes.
- Expand API documentation, compatibility tracking, examples, and benchmarks.
- Validate Linux, macOS, and Windows loader builds with locked Python environments.
- Add contributor rules, required CI checks, and release provenance workflows.
- Add default acquisition of the pinned official LibTorch runtime through
  `torch-sys` and keep docs.rs builds network-free.
- Add the `rusttorch setup` project bootstrap with automatic, CPU, and CUDA
  12.6 backend selection and isolated managed target directories.
- Document Python, system LibTorch, offline, CUDA-driver, and contributor
  workflows.

## 0.1.0 - 2026-08-30

- Establish the `rusttorch` MVP package and `rusttorch` library crate.
- Target `tch` 0.26.0 and PyTorch/LibTorch 2.13.0.
- Define eager modules, device selection, SafeTensors interchange, and optional
  explicit Graph IR surfaces.
- Add project-local environment, backend inspection, and Python parity tools.
- Add architecture, compatibility, backend, interop, and roadmap documentation.
- Publish complete public API documentation and docs.rs build configuration.
- Verify strict bidirectional SafeTensors loading and deterministic CPU parity
  for forward, gradients, losses, Adam, SGD, and a residual model.
- Verify Rust MPS eager/graph execution, losses, gradients, optimizer steps,
  SafeTensors transfer, and CPU↔MPS movement on the development Mac.
