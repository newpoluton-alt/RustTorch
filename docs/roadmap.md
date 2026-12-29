# RustTorch roadmap

RustTorch's goal is to make PyTorch's framework functionality available through
ergonomic Rust APIs: tensor operations, automatic differentiation, model
building, training, data loading, and deployment. The implementation uses
LibTorch kernels through `tch` wherever available. Python-specific language
mechanisms need a documented Rust equivalent or artifact boundary.

This is the target, not a claim that all functionality is available today.
[API coverage](api-coverage.md) records exact implemented scopes and evidence.
A broad area stays partial until its remaining options and behaviors are
verified. A symbol reexport or a matching name alone does not establish parity.

## RustTorch 0.6 source and remaining work

Start with `cargo run --locked --example cnn`. The [classifier example](../examples/cnn.rs)
trains a small model on CPU, restores Adam into a fresh model and checks the
next update. It then exports PT2 and ONNX and compares the reloaded models
against eager predictions on held-out images. The default inputs are generated
locally. The [vision guide](domain-data.md#train-an-image-classifier) explains
how to use local MNIST files.

| Area | Available in 0.6 source | Remaining work |
|---|---|---|
| W1 · Compatibility | [Inventory, binding routes and paired test reports](api-census.md) separate dispatch from measured behavior. | Audit unresolved routes, overloads, mutations, edge cases and errors. See the counts below. |
| W2 · Runtime | [Native runtime](native-runtime-capabilities.md) adds CPU generators, unary dispatcher registration and experimental accelerator RNG, streams and events. | Exercise real accelerators, qualify lifetimes across devices and widen schemas and dispatch keys. |
| W3 · Tensors | [113 pointwise functions, 79 methods and 20 layout comparisons](tensor-workflows.md) include compressed sparse, nested, complex and quantized tensors. | More overloads, batched sparse layouts, jagged sequences, quantization workflows and derivatives. |
| W4 · Autograd | [Derivative products, forward AD, vmap and deterministic recomputation](differentiation.md), plus native custom backward and gradient hooks. | Transform composition, arbitrary argument trees, automatic checkpoint replay and stochastic blocks. |
| W5 · Neural networks | [Packed RNN, GRU and LSTM](sequence-models.md), recurrent cells, separate attention widths and [activation layers](training.md), plus [lazy linear initialization](differentiation.md). | Recursive module behavior, parametrizations and further layers. |
| W6 · Training | [RAdam, Rprop and ten schedules](training.md) including triangular SGD momentum cycling with restart checks. | Additional momentum policies, fused updates, closure optimizers and full mixed precision policies. |
| W7 · Probability | [Scalar constraints, transformed Normal, continuous families and KL](differentiation.md) for selected pairs. | Event distributions, cross-family KL, general base distributions and registries. |
| W8 · Loading | [Process-backed tensor batches](../crates/rusttorch-data/README.md) with file IPC, timeouts and direct child cleanup. Stream batching can be worker-local. | Persistent child pools, descendant management, broader shared memory and exact local stream resume. |
| W9 · State | [Binary optimizer checkpoints](checkpoint-compatibility.md) read v1 and v2. CPU DLPack supports explicit storage sharing. Named Adam and AdamW checkpoints can cross languages. | Other Python optimizer formats, distributed checkpoint interchange and accelerator DLPack. |
| W10 · Deployment | [TorchScript function capture, PT2 and ONNX CNN operations](deployment.md) plus a trusted static CPU AOTInductor loader. | Dynamic graphs, training compilation, more ONNX operators and general compiled signatures. |
| W11 · Distributed | [TCP groups and sharded training](distributed-training.md) plus one-axis CPU DTensor placements and native c10d FileStore tested with Python. | Native Gloo and NCCL collectives, complete DDP and FSDP, multidimensional meshes and multi-node qualification. |
| W12 · Tools | [Derivative checks and a three-way CPU benchmark](framework-tools.md), native dispatcher timing and experimental CUDA allocator counters. | GPU kernel timing, memory attribution and broader testing utilities. |
| W13 · Ecosystem | [RGB and geometry transforms, audio pre-emphasis and deltas](domain-data.md) plus tensor fake quantization. | Full extension libraries, model catalogs and quantized model conversion. |
| W14 · Qualification | [Required-device runs](backend-parity.md#require-a-device), cross-platform CI lanes and nine-crate package checks. | Review real accelerator and platform results, verify registry availability, then attest release artifacts. |

The [implementation record](superpowers/plans/2026-09-19-full-pytorch-parity.md#unreleased-implementation-and-open-checks)
maps these changes to their tests. The runtime remains pinned to PyTorch
2.13.0 and `tch` 0.26.0. The next runtime decision depends on a publishable
matching binding and compatibility tests for old and new PT2 archives.

### What must pass before parity

The [offline checker](api-census.md#find-a-binding-and-run-its-behavior-cases)
maps 12,462 inventory identifiers for PyTorch 2.13.0. In this checkout 232
paired cases exercise 230 identities. This leaves 12,232 identities without
a paired case. Some of those have separate integration tests. These counts
measure different things and must not be added together.

| Next decision | Evidence required |
|---|---|
| Close uncovered interfaces | Resolve 8,807 Python routes, 816 ATen routes and 71 capability obligations. For each, connect a real Rust implementation or explicit interop contract to a test. |
| Extend behavioral checks | Check defaults, gradients, mutations, edge cases and errors. The current matrix has 232 CPU passes, three previously recorded MPS passes, 218 pending MPS observations, 11 upstream-inapplicable MPS cases and 232 pending CUDA observations. |
| Qualify production backends | Run the distributed tests in a network-enabled environment. Exercise native collectives, multi-host failure recovery and backend-specific precision and memory behavior on the target machines. |
| Complete deployment and release checks | Validate compiled packages, graph capture, training compilation, extension libraries, package consumers and platform builds before expanding the published support claims. |

## RustTorch 0.5

| Capability | Status and use case |
|---|---|
| RMS normalization | [Train a layer or reuse a scale across blocks](training.md#normalize-token-embeddings-by-root-mean-square). The [forward and gradient comparisons](backend-parity.md) cover CPU and Apple MPS. CUDA evidence is still pending. |
| Scoped gradients | [Differentiate one score inside an inference loop](differentiation.md#explain-one-prediction-during-inference). Both `with_grad` and `no_grad` restore the caller's recording mode when the closure returns or unwinds. |
| Checkpoint tutorial | [Restore a model and Adam, then compare the next update](checkpoint-compatibility.md#resume-from-a-completed-update). |
| Compatibility tooling | [Validate the API inventory, trace native calls and generate a gap report](api-census.md#find-a-binding-and-run-its-behavior-cases). A native binding alone cannot establish behavior on a device. |
| LibTorch 2.14 | [Evaluation complete, migration pending](pytorch-2.14-migration.md). Continue using 2.13.0 until the PT2 reader and matching Rust binding are ready. |

## Available foundations

- Tensor indexing, alias-aware views, normalization, least squares, signal
  filtering, sparse matrix workflows and inference quantization through LibTorch.
- Functional scalar gradients, vector products, Jacobians, Hessians and explicit
  surrogate gradients. Five continuous and two discrete distributions.
- Dense, convolutional and transposed-convolution models, batch, instance, group,
  layer and RMS normalization, spatial pooling, embeddings and activation layers.
- RNN, LSTM, GRU, masked multi-head attention and Transformer encoder/decoder
  layers, stacks and complete sequence-to-sequence models.
- Configurable losses; Adam, AdamW, RMSprop, SGD, Adagrad, Adadelta, Adamax, RAdam and Rprop,
  parameter groups, ten schedulers, exact optimizer state restoration,
  gradient accumulation/clipping, CUDA autocast and dense-gradient scaling.
- Typed datasets, dataset adapters, local and distributed sampling, collation,
  bounded workers, deterministic transforms, sharded streams, and exact resume
  for the documented checkpoint configurations.
- Device selection, SafeTensors weight exchange, and an explicit inspectable
  graph executor.

See [models and training](training.md) and the
[data guide](../crates/rusttorch-data/README.md) for working examples.

## Core contracts delivered through 0.4.0

The 0.4.0 release completed the remaining four scoped workstreams,
following the model/training delivery and 0.3.0 census/tensor delivery. All
**8 of 8 core workstream contracts now have implementations and executable
acceptance evidence**. This measures the finite delivery contracts, not full
PyTorch API parity, total engineering effort or every extension. All nine
packages are published, with [RustTorch tutorials](https://docs.rs/rusttorch/0.4.0/rusttorch/tutorials/)
and [DataLoader examples](https://docs.rs/rusttorch-data/0.4.0/rusttorch_data/) live
on docs.rs. Release evidence is recorded in the
[remaining-workstreams plan](superpowers/plans/2026-09-13-remaining-roadmap.md).
The canonical ledger continues to mark broader incomplete families as partial.

| Priority | Milestone | Completion requirements |
|---|---|---|
| 1 | Core model layers — core released | All eight model contracts have implementations, Rust examples, forward/backward and configuration checks, CPU numerical comparisons and parameter/buffer persistence evidence |
| 2 | Training controls — core released | Configurable losses, seven optimizer families, parameter groups, five schedules, versioned state and exact resume; dense-gradient scaling and CUDA autocast API with hardware-conditional checks |
| 3 | Complete API census — core released | Every pinned documented public symbol and canonical ATen schema mapped to exactly one ledger disposition; deterministic refresh and offline CI validation |
| 4 | Tensor and differentiation — core released | Tested indexing, views/aliasing, conversion/reductions, linalg/FFT/special workflows, three distributions, validated sparse/quantized boundaries and functional higher derivatives. Native forward AD, general custom callbacks and nested tensor support remained open at 0.4.0. |
| 5 | Distributed training — core released | Process groups, collectives, distributed model/optimizer state, DDP/FSDP equivalents, failure handling, and multi-process numerical evidence |
| 6 | Compilation and deployment — core released | Versioned graph/operator schemas, guards, control flow, PT2/ONNX interoperability, supported artifact execution, and numerical round trips |
| 7 | Domain data packages — core released | Vision, codecs, audio, text, and tabular pipelines following the approved shared data design; at least one real pipeline per advertised package |
| 8 | Framework tools — core released | Profiling, testing utilities, reproducibility controls, checkpoint/export integration, and evidence on every advertised backend |

## Remaining extensions

The model and training backlog includes nested recurrent inputs,
additional attention mask and bias options, distributed
normalization, specialized padding/pooling/activation families, closure-based
and fused/capturable optimizers, additional schedules, and non-CUDA autocast dtype
policies. CUDA execution evidence requires CUDA hardware; its absence is recorded
as a skip. These extensions keep the corresponding broad ledger areas partial.

Tensor extensions include additional vectorization rules, multi-input backward
callbacks, complex and sparse higher derivatives, the complete distribution
catalog, batched compressed and jagged nested layouts, tracked COO coordinate construction
and modern quantization and export workflows. The existing `autograd::jvp`
uses reverse-over-reverse differentiation. The opt-in `forward_jvp` uses one
native dual level and rejects nested or concurrent calls. Nested tensor construction
has an experimental strided helper in `layouts`. The pinned native
quantized dtype operations are deprecated upstream; this is a scoped legacy
inference boundary, not a new quantization training framework.

The census maps documented identities and canonical ATen schemas separately
from implementation status. Every entry has a disposition; a native schema's
presence alone never promotes it to supported. See the
[maintenance guide](api-census.md), [generated coverage](api-coverage.md),
[tensor guide](tensor-workflows.md) and
[differentiation/probability guide](differentiation.md).

Distributed extensions remain: accelerator collectives, native NCCL/Gloo bindings,
automatic backward hooks, communication overlap, multi-group/layer-wise sharding,
mesh APIs and Python distributed-checkpoint formats. CPU TCP groups and explicit
functional sharding have real multiprocess/resharding evidence; no scaling or
complete DDP/FSDP API claim follows from that core delivery.

Deployment extensions remain: data-dependent Rust capture, dynamic AOTInductor signatures, complete ONNX/ATen
operator coverage, exporting custom operators and additional PT2/tree/schema versions.
TorchScript compilation runs real artifacts; the portable executor and selected
conditional branch gradient behavior have their own precise contracts.

Domain extensions remain format-specific: more annotations/transforms/codecs,
compressed Parquet, database adapters, additional tokenizer workflows and native
platform profiles. Profiling times explicit regions and native operator dispatch. GPU kernel
timing, allocation traces and the wider testing catalog remain open.
Read [distributed training](distributed-training.md), [deployment](deployment.md),
[domain data](domain-data.md) and [framework tools](framework-tools.md) for working
Rust recipes and exact boundaries.

## Plans and evidence

| Plan | Status and next action |
|---|---|
| [Full PyTorch functionality program](superpowers/plans/2026-09-19-full-pytorch-parity.md) | [Issue #27](https://github.com/newpoluton-alt/RustTorch/issues/27) tracks the [reproduced shipping baseline](api-census.md#reproduced-shipping-baseline), [binding and behavior evidence](api-census.md#find-a-binding-and-run-its-behavior-cases), [native runtime probes](native-runtime-capabilities.md), and the [2.14 migration decision](pytorch-2.14-migration.md) |
| [Workspace foundation](superpowers/plans/2026-08-31-data-workspace-foundation.md) | Core/data packages and facade paths exist; preserve their source compatibility |
| [Complete DataLoader](superpowers/plans/2026-08-31-complete-data-loader.md) | Runtime tasks 1–13 have implementations and focused tests; task 14 has examples, repeated benchmarks, docs and CI lanes. Hardware-conditional evidence and documented unsupported checkpoint combinations remain scoped |
| [Core models and documentation](superpowers/plans/2026-09-12-core-models-and-documentation.md) | Initial model and documentation foundation implemented |
| [Quarter-roadmap delivery](superpowers/plans/2026-09-12-quarter-roadmap.md) | Defines the first two workstream contracts, evidence and remaining specialized variants |
| [API census](superpowers/plans/2026-08-31-pytorch-api-census.md) | Semantic inventory, canonical schemas, complete dispositions, deterministic refresh and offline enforcement delivered; refresh the complete snapshot when changing the pin |
| [Census, tensors and documentation](superpowers/plans/2026-09-12-census-tensor-docs.md) | Defines second-delivery contracts, executable examples, numerical evidence and remaining extensions |
| [Remaining four workstreams](superpowers/plans/2026-09-13-remaining-roadmap.md) | Distributed, deployment, five domain packages and framework tools released in 0.4.0 with passing Linux/macOS/Windows CI and live GitHub/docs.rs guides |
| [Shared data ecosystem](superpowers/specs/2026-08-31-unified-data-ecosystem-design.md) | Five optional domain packages use shared loader/collation/resource contracts; native FFmpeg and portable feature tests cover the documented pipeline profiles |
| [Graph compilation](graph-compilation-roadmap.md) | Evaluation graph lowering, guarded portable execution and actual TorchScript compilation exist; general program capture and AOTInductor remain extensions |
| [PT2 interoperability](torch-export-roadmap.md) | Pinned archive/schema validation, bounded state and operator mapping, and forward/gradient round trips for the documented branch-free subset |

Older plan checkboxes describe the original implementation procedure. This
index and the executable compatibility ledger distinguish shipped source from
remaining work; unexecuted platform or release checks must remain unclaimed.

## Contribution contract

For each coherent feature family:

1. Open an issue and record the intended Rust API and upstream behavioral scope.
2. Reference the pinned source, reuse existing runtime capabilities, and add
   focused failing tests for values, gradients, configuration, and failures.
3. Implement the feature with a Rust example and public API documentation.
4. Run numerical comparison where compatibility is claimed and record backend
   evidence separately from hardware skips.
5. Update the canonical ledger, regenerate coverage, add a changelog entry,
   and pass the contribution checks before a DCO-signed commit and review.

Use [CONTRIBUTING.md](../CONTRIBUTING.md) for the exact checks and
[porting policy](porting-policy.md) for provenance. Source attribution belongs
in those references; application guides should explain what a RustTorch user
can build and how to build it.
