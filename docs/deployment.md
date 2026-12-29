# Deploy a RustTorch model

Use `rusttorch::deployment` to load a model without rebuilding its layers,
exchange an explicit tensor program, or save a native inference artifact.
A `Model` combines a versioned `Program` with named parameters, buffers and
constants. Every operation uses LibTorch; ordinary execution retains autograd.

| Format | Use case | Execution |
|---|---|---|
| Portable JSON | Save graph, input guards, calling trees and shared state | RustTorch tensor executor |
| PT2 | Exchange the supported ExportedProgram subset and parameter names | RustTorch or the pinned exporter runtime |
| ONNX | Exchange common inference operators | RustTorch or an ONNX runtime |
| TorchScript | Save a native traced inference graph | LibTorch JIT |

Keep a separate [training checkpoint](https://docs.rs/rusttorch/latest/rusttorch/checkpoint/)
when you need optimizer moments, loader position or a resumable training step.

Loading PT2 or ONNX builds an executable tensor program. `Model::trace` creates a real TorchScript artifact from a branch-free,
single-output program and freezes a copy of its state.

## Convert an existing graph

Build an evaluation graph with explicit input dimensions and dtype. Conversion
preserves parameter names such as `head.weight`.

```rust
use rusttorch::{DeviceSpec, Kind, Tensor, Result};
use rusttorch::graph::{GraphBuilder, TensorSpec};
use rusttorch::deployment::Model;

fn main() -> Result<()> {
    let mut builder = GraphBuilder::new();
    let input = builder.input("features",
        TensorSpec::new().known_dimensions([2, 4]).kind(Kind::Float))?;
    let head = builder.linear("head", input, 4, 3)?;
    let scores = builder.relu("scores", head)?;
    let mut graph = builder.output("prediction", scores)?.build(DeviceSpec::Cpu)?;
    graph.eval();

    let portable = Model::from_graph(&graph)?;
    let features = Tensor::ones([2, 4], (Kind::Float, portable.device()));
    assert_eq!(portable.run(&[features])?[0].size(), [2, 3]);
    assert!(portable.state().contains_key("head.weight"));
    Ok(())
}
```

Conversion supports linear, identity, ReLU, flatten, add/subtract/multiply and
concatenation. Evaluation dropout becomes identity. Training mode and unsupported
operations return an error; conversion never silently removes a layer.

## Accept a bounded dynamic batch

This scorer accepts one to eight rows of three features and produces two scores
per row. Reusing the same symbol in multiple inputs requires those dimensions
to agree within each call.

```rust
use rusttorch::{Device, Kind, Tensor, Result};
use rusttorch::deployment::{DType, Dimension, Model, Operation, Operator,
    Program, StateRole, Tree, ValueSpec};

fn main() -> Result<()> {
    let batch = Dimension::Symbol { name: "batch".into(), min: 1, max: Some(8) };
    let program = Program::new(
        vec![ValueSpec::new("features", DType::Float,
            vec![batch, Dimension::Known(3)])],
        vec![Operation::new("projection", Operator::Linear,
                  ["features", "head.weight"]),
             Operation::new("scores", Operator::Relu, ["projection"])],
        Tree::Tensor("scores".into()),
    );
    let weights = Tensor::from_slice(&[1_f32, 0., 0., 0., 1., 0.]).reshape([2, 3]);
    let model = Model::new(program,
        [("head.weight".into(), StateRole::Parameter, weights)])?;
    assert_eq!(model.run(&[Tensor::ones([4, 3], (Kind::Float, Device::Cpu))])?[0]
        .size(), [4, 2]);
    assert!(model.run(&[Tensor::zeros([9, 3], (Kind::Float, Device::Cpu))]).is_err());

    let restored = Model::from_json(&model.to_json()?)?;
    assert_eq!(restored.program(), model.program());
    Ok(())
}
```

`Dimension::Known` enforces an exact size. Dtype, rank and device are also
checked before execution. `Model::new` copies state into owned CPU storage.
Call `to_device(Device::Cuda(0))` or `to_device(Device::Mps)` when that backend
is available, then supply inputs on the same device. CPU is the numerical
interchange reference; hardware-specific evidence is recorded separately.
For MPS affine operations, RustTorch uses separate matrix multiplication and
bias addition while retaining GPU outputs and gradients. This avoids the
biased-linear defect on affected Mac runtimes. Imported native TorchScript
artifacts keep their own operator graph; check the
[MPS guide](https://github.com/newpoluton-alt/RustTorch/blob/main/docs/mps-support.md)
when choosing an execution path.

## Run a convolution and pool image features

This program reads a batch of grayscale images. Four learned filters preserve
the image dimensions, then a 2×2 maximum reduces each spatial axis by half.
The same program can be exchanged with PT2 or ONNX.

```rust
use rusttorch::{Device, Kind, Tensor, Result};
use rusttorch::deployment::{DType, Dimension, Dimension::Known, Model, Operation,
    Operator, Program, StateRole, Tree, ValueSpec};

fn main() -> Result<()> {
    let batch = Dimension::Symbol { name: "batch".into(), min: 1, max: Some(8) };
    let input = ValueSpec::new("x", DType::Float,
        vec![batch, Known(1), Known(28), Known(28)]);
    let conv = Operator::Conv2d {
        stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1,
    };
    let pool = Operator::MaxPool2d {
        kernel_size: [2, 2], stride: [2, 2], padding: [0, 0], dilation: [1, 1],
    };
    let program = Program::new(vec![input], vec![
        Operation::new("features", conv, ["x", "filters"]),
        Operation::new("active", Operator::Relu, ["features"]),
        Operation::new("pooled", pool, ["active"]),
    ], Tree::Tensor("pooled".into()));
    let cpu = (Kind::Float, Device::Cpu);
    let filters = Tensor::randn([4, 1, 3, 3], cpu).set_requires_grad(true);
    let model = Model::new(program, [("filters".into(), StateRole::Parameter, filters)])?;
    let features = model.run(&[Tensor::ones([2, 1, 28, 28], cpu)])?;
    assert_eq!(features[0].size(), [2, 4, 14, 14]);
    Ok(())
}
```

Use NCHW Float or Double inputs with fixed positive channel, height and width
dimensions. Only the batch axis can vary. Filters have shape
`[out_channels, in_channels / groups, height, width]`. A third convolution
operand supplies a bias vector of length `out_channels`. Groups must divide
both channel counts. All operands must share a dtype. Construct image programs
directly or load an artifact. Programs containing an image operation need
shapes that can be inferred algebraically.

Both operations accept height/width pairs for stride, symmetric padding and
dilation. Max pooling uses floor rounding, returns only the pooled values and
allows padding up to half the kernel on each axis. PT2 uses
`aten.conv2d.default` and `aten.max_pool2d.default`. In ONNX, omit
`auto_pad` or set it to `NOTSET`. An explicit Conv `kernel_shape` requires
constant weights of the declared size. Asymmetric padding, automatic padding,
ceil mode, transposed convolution and pooling indices are outside this subset.

## Turn image channels into class probabilities

When each channel represents one class, normalize with the saved running
statistics, average the spatial grid and apply softmax across channels.
The following head takes two class maps per image. It keeps gradients for
the maps and learned affine parameters while the running statistics stay fixed.

```rust
use rusttorch::{Device, Kind, Result, Tensor};
use rusttorch::deployment::{DType, Dimension::Known, Model, Operation,
    Operator, Program, StateRole, Tree, ValueSpec};

fn main() -> Result<()> {
    let maps = ValueSpec::new("x", DType::Float,
        vec![Known(3), Known(2), Known(7), Known(9)]);
    let program = Program::new(vec![maps], vec![
        Operation::new("normalized", Operator::BatchNorm2dEval { eps: 1e-5 },
            ["x", "scale", "bias", "mean", "variance"]),
        Operation::new("pool", Operator::GlobalAvgPool2d, ["normalized"]),
        Operation::new("scores", Operator::Flatten { start: 1, end: -1 }, ["pool"]),
        Operation::new("probabilities", Operator::Softmax(-1), ["scores"]),
    ], Tree::Tensor("probabilities".into()));
    let cpu = (Kind::Float, Device::Cpu);
    let model = Model::new(program, [
        ("scale".into(), StateRole::Parameter, Tensor::ones([2], cpu).set_requires_grad(true)),
        ("bias".into(), StateRole::Parameter, Tensor::zeros([2], cpu).set_requires_grad(true)),
        ("mean".into(), StateRole::Buffer, Tensor::zeros([2], cpu)),
        ("variance".into(), StateRole::Buffer, Tensor::ones([2], cpu)),
    ])?;
    let probabilities = model.run(&[Tensor::randn([3, 2, 7, 9], cpu)])?.remove(0);
    assert_eq!(probabilities.size(), [3, 2]);
    probabilities.select(1, 0).sum(Kind::Float).backward();
    assert!(model.state()["scale"].grad().defined());
    Ok(())
}
```

Batch normalization requires four channel vectors with the same dtype as the
input. Supply running mean and variance as named state without gradients.
Use a positive finite epsilon. ONNX stores epsilon as Float32 even for Double
inputs. Evaluation ignores training momentum and selects the local backend.
Training-mode normalization, absent affine parameters and updates to running
statistics are unsupported. For PyTorch exports, call `model.eval()` first.

Global pooling retains the spatial axes at size 1. PT2 accepts exactly
`adaptive_avg_pool2d(..., [1, 1])`. Softmax preserves the input dtype and
accepts any valid positive, zero or negative axis of a nonscalar Float or
Double tensor. PT2 dtype overrides are rejected.

## Retain structured inputs and outputs

`Program::input_tree` and `output_tree` describe tensors within tuples, lists and
dictionaries. `run` receives and returns flat tensor vectors in leaf order.

```rust
use rusttorch::deployment::Tree;
let outputs = Tree::Dict(vec![
    ("prediction".into(), Tree::Tensor("scores".into())),
    ("features".into(), Tree::List(vec![Tree::Tensor("hidden".into())])),
]);
assert_eq!(outputs.leaves()?, ["scores", "hidden"]);
# Ok::<(), rusttorch::RustTorchError>(())
```

Dictionary keys must be unique. Imported PT2 input trees retain the exporter’s
`(positional arguments, keyword arguments)` structure. Rust callers use the flat
order listed in `program.inputs`; no Python objects are needed.

## Select a branch explicitly

`Operator::If` takes a scalar Boolean followed by the branch operands. Both
branches have the same input signature and exactly one output. Its common
result spec checks the selected output. Only the selected branch executes;
its tensor operations retain their gradients.

```rust
use rusttorch::{Tensor, Result};
use rusttorch::deployment::{DType, Dimension, Model, Operation, Operator,
    Program, Tree, ValueSpec};

fn main() -> Result<()> {
    let operand = ValueSpec::new("operand", DType::Float, vec![Dimension::Known(2)]);
    let square = Program::new(vec![operand.clone()],
        vec![Operation::new("squared", Operator::Multiply, ["operand", "operand"])],
        Tree::Tensor("squared".into()));
    let double = Program::new(vec![operand.clone()],
        vec![Operation::new("doubled", Operator::Add, ["operand", "operand"])],
        Tree::Tensor("doubled".into()));
    let program = Program::new(
        vec![ValueSpec::new("choose_square", DType::Bool, vec![]),
             ValueSpec::new("x", DType::Float, vec![Dimension::Known(2)])],
        vec![Operation::new("result", Operator::If {
            then_branch: Box::new(square), else_branch: Box::new(double),
            result: operand,
        }, ["choose_square", "x"])],
        Tree::Tensor("result".into()),
    );
    let model = Model::new(program, [])?;
    let output = model.run(&[Tensor::from(true), Tensor::from_slice(&[2_f32, 3.])])?;
    assert_eq!(Vec::<f32>::try_from(&output[0])?, [4., 9.]);
    Ok(())
}
```

Conditional programs save to portable JSON. PT2/ONNX control-flow conversion,
loops and conditional-to-TorchScript tracing return explicit unsupported errors.
A sampled Rust branch is never presented as a compiled conditional.

## Trace a Rust tensor function

Use `trace_function` for a deterministic sequence of tensor operations with a
single tensor result. The closure runs once on detached example copies. The
captured TorchScript graph then runs on new tensors without calling Rust code
from the closure again. Make weights explicit arguments so that you can change
their values at inference time.

```rust
use rusttorch::{Device, Kind, Result, Tensor, deployment::trace_function};

fn main() -> Result<()> {
    let cpu = (Kind::Float, Device::Cpu);
    let examples = [Tensor::ones([2, 3], cpu), Tensor::ones([3, 1], cpu)];
    let predictor = trace_function(&examples, |args| {
        Ok(args[0].f_matmul(&args[1])?.f_relu()?)
    })?;
    let features = Tensor::from_slice(&[1_f32, 2., 3., -1., -2., -3.]).view([2, 3]);
    let weights = Tensor::from_slice(&[1_f32, 0., 2.]).view([3, 1]);
    let output = predictor.run(&[features, weights])?;
    assert_eq!(Vec::<f32>::try_from(output[0].view([-1]))?, [7., 0.]);
    Ok(())
}
```

Examples must be dense tensors on one device, totaling at most 256 MiB.
Inputs and output can use Float, Double, Int64 or Bool. Each call checks input
count, dtype, device and fixed shape. Save and reload with the same
`TracedModel` methods and guard sidecar used below.

The closure must be `Send` because capture uses a fresh scoped thread. This
isolates the native tracer if the callback panics or LibTorch fails to close
a trace. Capture rejects input mutation and checks replay on the examples.
That check cannot detect every dependency on input values. Keep branching on
tensor data, random draws, host scalar reads, alias or stride assumptions and
thread-local state out of the closure. Use an explicit conditional program
when both branches must remain available.

## Exchange artifacts and save native inference

```rust,no_run
use rusttorch::{Device, Result, Tensor};
use rusttorch::deployment::{Model, TracedModel};

fn save_model(model: &Model, example: Tensor) -> Result<()> {
    model.save_pt2("classifier.pt2")?;
    let exported = Model::load_pt2("classifier.pt2")?;
    model.save_onnx("classifier.onnx")?;
    let inference = Model::load_onnx("classifier.onnx")?;

    let traced = model.trace(&[example])?;
    traced.save("classifier.pt")?; // also classifier.pt.guards.json
    let loaded = TracedModel::load("classifier.pt", Device::Cpu)?;
    # let _ = (exported, inference, loaded);
    Ok(())
}
```

Trace again after training changes: updating the original model does not update
the frozen artifact. Keep the `.guards.json` sidecar with its TorchScript file.
Native artifacts contain executable operations and require a trusted producer.

PT2 uses PyTorch 2.13.0, archive version 0, serialization version 6, export
schema 8.20, ATen opset 10 and tree version 1. Float, Double, Int64 and Bool
parameters, persistent/non-persistent buffers and tensor constants are supported.
State names, parameter roles and persistent buffer roles are retained;
non-persistent buffers are represented as constants. Checked shared storage and non-overlapping
strided views preserve aliases; identical tied parameter views share one gradient
leaf. Internally overlapping state views and storage shared across PT2 weights
and constant directories are rejected.

The PT2 operator subset is alias, linear, conv2d, max_pool2d, evaluation-mode
batch_norm, global adaptive_avg_pool2d, softmax.int, add/subtract/multiply
(alpha one), matrix multiplication, ReLU, sigmoid, tanh, fixed reshape, flatten, transpose,
permutation and concatenate. Dimensions may be named symbols with ranges.
Export derives shapes algebraically. Unsupported symbolic sums/products/scales,
arbitrary expressions, executable guards, mutation and custom objects fail
explicitly. Pickle is never loaded; exported sample-input payloads are empty.

ONNX uses IR10/default-domain opset18 and supports Identity, Relu, Sigmoid, Tanh,
Softmax, Add, Sub, Mul, MatMul, 2D Conv and MaxPool, inference BatchNormalization,
GlobalAveragePool, Transpose, Concat, axis-one Flatten, constant-shape Reshape,
dense Constant and Gemm with alpha/beta one, transA zero and transB one. Linear
exports as Transpose/MatMul/Add. ONNX initializers are inference constants;
trainable parameter roles are not preserved. Shared-state export is rejected.
Input ranges and calling trees are stored in versioned RustTorch metadata;
other ONNX runtimes must enforce those additional range constraints themselves.

External ONNX tensor files, sparse/quantized tensors, custom domains, functions,
training graphs and device configuration are unsupported. Interchange export
requires CPU state and matching operand dtypes. Supported artifact execution
does not imply `torch.compile`, AOTInductor binary execution or Python capture.

Imports limit files and decompressed storage to 256 MiB, PT2 JSON members to
16 MiB, program nodes to 10,000, tensor rank to 64 and tree depth to 32. Protobuf
field counts are checked before decoding repeated messages. ZIP and ZIP64
directory counts are checked before the archive parser allocates its file table. Larger streamed
artifacts and wider operator/backend support require separate implementations.

## Run a trusted compiled CPU package

The optional `native-runtime` feature provides `AotiModel`. The loader accepts
the default model entry of a trusted PyTorch 2.13.0 AOTInductor package.
This archive contains executable code. A portable exported PT2 archive uses
`Model::load_pt2` instead. Check the producer and the input signature before
loading any compiled package. The extension cannot distinguish the two.

```sh
. scripts/dev-env.sh
python tests/native-runtime/export_square.py target/square.pt2
```

```no_run
# #[cfg(feature = "native-runtime")]
# fn run() -> rusttorch::Result<()> {
use rusttorch::{Tensor, deployment::AotiModel};
// SAFETY: the example exporter above builds exactly this Float32 CPU signature.
let mut square = unsafe { AotiModel::load("target/square.pt2", &[3])? };
let output = square.run(&Tensor::from_slice(&[-3_f32, 2., 0.]))?;
assert_eq!(Vec::<f32>::try_from(output)?, [9., 4., 0.]);
# Ok(())
# }
```

The loader owns the native runner. Inference copies one untracked input
to contiguous storage and returns a private copy of one CPU Float32 output.
A shape or dtype mismatch is rejected before invocation. Declaring a false
signature at load time remains unsafe. This path does not compile a training
step or provide Dynamo graph-break behavior.
