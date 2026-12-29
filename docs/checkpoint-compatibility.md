# Choose a checkpoint for the next run

| What the next process needs | What to save | How to restore it |
|---|---|---|
| Predictions from a model whose architecture you can rebuild | Named weights and persistent buffers in SafeTensors | Construct the model on its destination device and call `load_weights`. Use `StateDictMapping` when layer names differ. |
| The next optimizer update in the same training job | A version-two `.rtckpt` archive | Rebuild the model and optimizer, read `TrainingCheckpoint<Progress>`, and restore the saved state. |
| Resume a named Adam or AdamW model in PyTorch or RustTorch | A trusted PyTorch dictionary or version-two `.rtckpt` | Use the [named Adam converter](#resume-named-adam-training-across-languages) for one parameter group and an integer progress counter. |
| An executable model without reconstructing each layer | A portable tensor program, a supported PT2/ONNX model, or a traced TorchScript model with its guards | Load through `deployment::Model` or `deployment::TracedModel`. |

## Resume from a completed update

Capture a checkpoint after an optimizer update. Save to a fresh path each time.
`checkpoint::save` atomically publishes the model's SafeTensors weights, typed
optimizer state and your JSON-serializable progress in one file. Recreate the
same parameter names, shapes, dtypes and optimizer groups when restoring.
This example saves after step one, then runs step two twice on the same input.
Matching predictions after step two check that Adam continued from the saved
state as well as restoring the model weights.

```rust
use rusttorch::{
    DeviceSpec, Tensor,
    checkpoint::{self, CheckpointLimits, TrainingCheckpoint},
    nn::Sequential, optim::Adam,
};

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let build = || Sequential::builder().linear(2, 1).build(DeviceSpec::Cpu);
    let model = build()?;
    let mut optimizer = Adam::builder().build(model.var_store())?;
    let input = Tensor::from_slice(&[1.0_f32, 2.0]).reshape([1, 2]);
    let loss = |net: &Sequential| -> rusttorch::Result<Tensor> {
        Ok(net.forward(&input)?.f_square()?.f_mean(rusttorch::Kind::Float)?)
    };
    optimizer.backward_step(&loss(&model)?)?;

    let path = std::env::temp_dir().join(format!("rusttorch-resume-{}.rtckpt", std::process::id()));
    let limits = CheckpointLimits::default();
    checkpoint::save(&path, model.var_store(), &mut optimizer, &1_u64, limits)?;

    // Continue the original run for one more step.
    optimizer.backward_step(&loss(&model)?)?;
    let expected = model.forward(&input)?;

    // Repeat that step in a fresh model and optimizer.
    let resumed = build()?;
    let mut optimizer = Adam::builder().build(resumed.var_store())?;
    let checkpoint = TrainingCheckpoint::<u64>::read(&path, limits)?;
    let completed_updates = checkpoint.restore(resumed.var_store(), &mut optimizer)?;
    assert_eq!(completed_updates, 1);
    optimizer.backward_step(&loss(&resumed)?)?;
    assert!(expected.f_equal(&resumed.forward(&input)?)?);
    std::fs::remove_file(path)?;
    Ok(())
}
```

A stochastic job needs more than the update counter in this example. Put the
scheduler, gradient scaler, dataset identity, resumable loader position and
application-owned RNG state in a typed progress struct. Capture them at the
same update boundary. Validate the dataset and restore the input stream before
requesting the next batch. Select training or evaluation mode when rebuilding
the model. The [training-state recipe](https://docs.rs/rusttorch/latest/rusttorch/tutorials/tools/#save-model-optimizer-and-application-state-together)
shows how to include an isolated tensor generator.

For CPU dropout, enable [`native-runtime`](native-runtime-capabilities.md#use-the-optional-native-runtime)
and store `rusttorch::reproducibility::CpuRngState::capture()?` in your
progress struct after the completed update. Rebuild the model and optimizer,
validate the saved RNG state with `validate()` before applying any weights,
then call `restore()` on the returned RNG state immediately before the next
random operation. Keep other CPU draws paused through that boundary. The
[dropout test](../tests/native_training.rs) compares loss, weights, optimizer
moments and the next stream position after a restart. Saving the initial seed
alone loses the stream position. Accelerator generators need separate handling.

## Resume named Adam training across languages

The optional [checkpoint converter](../scripts/checkpoint_interop.py) moves
weights, first and second moments, optional AMSGrad maxima, optimizer settings,
individual parameter steps and a global update counter between PyTorch 2.13
and RustTorch. Use it with **trusted local checkpoints only**. Python reads
PyTorch inputs on CPU with `weights_only=True`. A restricted loader cannot
protect against every excessive allocation. The Rust loader only reads its
own archive format.

Start PyTorch Adam or AdamW with `model.named_parameters()` so its state
dictionary includes `param_names`. The converter rejects unnamed IDs because
identically shaped tensors can belong to different layers. Here the two names
are `0.weight` and `0.bias`, matching a RustTorch `Sequential` with a single
linear layer.

```python
import torch

model = torch.nn.Sequential(torch.nn.Linear(2, 1))
optimizer = torch.optim.Adam(model.named_parameters(), lr=0.01, foreach=False)
optimizer.zero_grad()
model(torch.tensor([[1.0, 2.0]])).square().mean().backward()
optimizer.step()
torch.save({
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "completed_steps": 1,
}, "step1.pt")
```

In the pinned Python environment, run the converter from the repository root.
Use a fresh destination on a filesystem that supports hard links. The converter
refuses to overwrite a file.

```sh
python scripts/checkpoint_interop.py from-pytorch step1.pt step1.rtckpt
```

Rebuild the matching architecture and optimizer family in Rust. Read the
converted file with `TrainingCheckpoint::<u64>::read` and call `restore` as
in the example above. To return to PyTorch after one more update, save a new
version-two archive, here `step2.rtckpt`, with the updated counter `2_u64`.

```sh
python scripts/checkpoint_interop.py to-pytorch step2.rtckpt step2.pt \
    --parameter-order 0.weight 0.bias
```

**Use the destination optimizer's order.** PyTorch matches optimizer moments
by position even when names are present. Check the names and the Adam variant
before restoring either state dictionary.

```python
saved = torch.load("step2.pt", map_location="cpu", weights_only=True)
group = saved["optimizer"]["param_groups"][0]
if group["param_names"] != [name for name, _ in model.named_parameters()]:
    raise ValueError("Parameter order differs from the destination")
if group["decoupled_weight_decay"] != optimizer.param_groups[0]["decoupled_weight_decay"]:
    raise ValueError("Adam and AdamW use different decay rules")
model.load_state_dict(saved["model"])
optimizer.load_state_dict(saved["optimizer"])
completed_steps = saved["completed_steps"]
```

The conversion contract is deliberately narrow.

- Use one group numbered zero, containing every model tensor exactly once.
  The tensors and their moments must be independent, nonempty contiguous
  float32 or float64 values. Models with persistent buffers, tied weights or
  additional state require another workflow.
- Use standard Adam or AdamW, optionally with AMSGrad. Fused, foreach,
  capturable, differentiable and maximize modes must be disabled. Unspecified
  foreach or fused settings on import are accepted and exported as disabled.
  Rust group settings must match their defaults.
- Progress must equal the completed optimizer update count and be below
  16,777,216, so the next float32 step remains exact. A parameter with no
  optimizer state starts at step zero. Additional metadata, RNG, scheduler,
  loader, scaler and gradient state are excluded.
- The converter accepts uncompressed version-two Rust archives, the format
  written by `checkpoint::save`. Its cross-language continuation test uses
  CPU float32 models and checks the next two updates against PyTorch.

## Read older checkpoints and choose size limits

`checkpoint::save` writes version two. The archive keeps model tensors in
`model.safetensors` and optimizer moments in `optimizer.safetensors`. For
example, Adam's first moment for `0.weight` is named `exp_avg/0.weight`.
`optimizer.json` stores the algorithm, settings, parameter groups and step
counters. `metadata.json` contains the archive version and your progress.
Optimizer state that has no moments still includes an empty SafeTensors member.

`TrainingCheckpoint::read` also accepts version-one archives with moments
embedded in `optimizer.json`. To migrate, restore the original checkpoint and
save to a new path. Keep the original file if you still need an older reader.
The standalone `Optimizer::state_dict` serde format remains unchanged.

The default `CheckpointLimits` allow 512 MiB and 100,000 tensors **per
SafeTensors member**, 256 MiB per JSON member, and 1 GiB for the whole archive
and its combined decoded payload. Count each optimizer slot separately.
For example, after all parameters have received gradients, standard Adam
needs two moments per parameter, while Adam with AMSGrad needs three.
Allow for headers and ZIP overhead. Loading and saving stage data in memory,
so these limits bound the file contents, not peak memory use.

## Share a model with another application

SafeTensors exchanges parameter values and persistent buffers across languages
when names or explicit mappings, shapes and dtypes agree. A standalone weight
file requires equivalent preprocessing and architecture at the destination.
For optimizers and progress types outside the named Adam contract, keep the
original training checkpoint in its source framework. Use the [weight exchange guide](https://github.com/newpoluton-alt/RustTorch/blob/main/docs/model-interoperability.md)
for a worked key mapping and the [deployment guide](https://docs.rs/rusttorch/latest/rusttorch/tutorials/deployment/)
to exchange a program with its weights.
