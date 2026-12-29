# Gradients, sensitivity and probability models

Use gradients to train parameters, measure how predictions react to inputs, or
optimize a continuous latent variable. These examples run on CPU and use
fallible RustTorch APIs so native operation errors reach the caller.

## Explain one prediction during inference

Suppose a scoring service ranks inputs by their squared length. Most requests
only need the score. For an explanation, recompute that one score inside
`with_grad` and ask how each input feature changes it. The original prediction
has no recorded graph, so enabling gradients after computing it cannot recover
its derivatives.

```rust
use rusttorch::{Kind, Result, Tensor, no_grad, with_grad};

fn main() -> Result<()> {
    let input = Tensor::from_slice(&[3_f32, 4.]).set_requires_grad(true);
    let score = || input.f_square()?.f_sum(Kind::Float);

    no_grad(|| -> Result<()> {
        let prediction = score()?;
        assert_eq!(prediction.double_value(&[]), 25.0);
        assert!(!prediction.requires_grad());

        let tracked = with_grad(score)?;
        tracked.f_backward()?;
        assert_eq!(Vec::<f32>::try_from(input.grad())?, [6., 8.]);
        assert!(!score()?.requires_grad());
        Ok(())
    })?;
    assert!(score()?.requires_grad());
    Ok(())
}
```

Both closures restore the calling thread's previous recording mode on return,
including an error return or a panic that unwinds the stack. They leave the
model's training or evaluation mode unchanged. Use `model.eval()` separately
to disable dropout. For repeated explanations, use a fresh input or the
gradient function below to avoid accumulating old gradients.

## Get a gradient without changing training buffers

A scalar gradient answers how much a loss changes when each input changes.
`autograd::grad` returns the derivatives without accumulating into `.grad()`.
Use `create_graph` when another derivative is needed, such as a curvature penalty.

```rust
use rusttorch::{Kind, Result, Tensor, autograd::{self, GradOptions}};

fn main() -> Result<()> {
    let weights = Tensor::from_slice(&[2_f64, 3.]).set_requires_grad(true);
    let objective = weights.f_pow_tensor_scalar(3)?.f_sum(Kind::Double)?;
    let first = autograd::grad(&objective, &[&weights], GradOptions {
        create_graph: true, ..Default::default()
    })?.remove(0);
    let second = autograd::grad(
        &first.f_sum(Kind::Double)?, &[&weights], GradOptions::default()
    )?.remove(0);
    assert_eq!(Vec::<f64>::try_from(first)?, [12., 27.]);
    assert_eq!(Vec::<f64>::try_from(second)?, [12., 18.]);
    assert!(!weights.grad().defined());
    Ok(())
}
```

The loss must be a scalar and every requested input must participate in its
graph. This direct API reports disconnected inputs as errors. In a normal
training loop, an optimizer's `backward_step` already handles differentiation;
use that when you just need a parameter update.

## Recompute an activation block during the reverse pass

Use `activation_checkpoint` for a deterministic block whose intermediate
activations are larger than the inputs worth keeping. Pass every tensor
you want to differentiate explicitly, including weights. The first call
runs without gradient recording. The handle saves copies of the inputs,
the closure and output metadata. The outputs are detached.

To connect a downstream loss, track the detached output as a new leaf,
compute its gradient, then pass that gradient into the handle's single
reverse pass. The block runs a second time with gradient recording enabled.

```rust
use rusttorch::{Kind, Tensor, autograd::{activation_checkpoint, grad}};

fn main() -> rusttorch::Result<()> {
    let x = Tensor::from_slice(&[0.2_f64, -0.5]);
    let scale = Tensor::from(1.5_f64);
    let (outputs, saved) = activation_checkpoint(
        |args| Ok(vec![args[0].f_mul(&args[1])?.f_tanh()?]),
        &[&x, &scale],
    )?;
    let features = outputs[0].f_set_requires_grad(true)?;
    let loss = features.f_square()?.f_mean(Kind::Double)?;
    let seeds = grad(&loss, &[&features], Default::default())?;
    let gradients = saved.backward(&[&seeds[0]])?;
    assert_eq!(gradients[0].size(), x.size());
    assert_eq!(gradients[1].size(), scale.size());
    Ok(())
}
```

Provide one matching seed per output. Every input must participate in
the computation. The handle returns first-order gradients in input order
and leaves caller gradient buffers untouched. Calling `Tensor::backward`
on the downstream loss alone will stop at the detached boundary.

Use a pure block on one device. The checker verifies output metadata on
replay, so identical values are still the caller's responsibility. Avoid
random draws, training dropout, buffer updates and input mutation. Copying
weights and retaining tensors in closure captures can outweigh the discarded
intermediates. `saved_input_elements()` counts the input copies only.

## Infer the input width of a linear layer

Use `LazyLinearConfig` when preprocessing determines the feature width.
The first forward pass infers the final input dimension and registers
`weight` and optional `bias` at the chosen path. To initialize without a
prediction, supply an example with the same dtype and device as the store.

```rust
use rusttorch::{Device, Tensor, lazy::LazyLinearConfig, nn::VarStore, optim::Adam};

fn main() -> rusttorch::Result<()> {
    let store = VarStore::new(Device::Cpu);
    let head = LazyLinearConfig::new(2).build(&(store.root() / "head"))?;
    let example = Tensor::from_slice(&[1_f32, 2., 3.]);
    head.initialize_parameters(&example)?;
    let head = head.into_linear()?;
    let _optimizer = Adam::builder().build(&store)?;
    assert_eq!(head.forward(&example)?.size(), [2]);
    Ok(())
}
```

Give each layer its own path. Input and output widths must be positive.
Leading dimensions can change across batches. Initialize before constructing
the optimizer or saving a checkpoint so the store includes the parameters.
To restore weights, call `into_linear()` first to release the store borrow.
The conversion preserves parameter storage and consumes no random draws.

## Learn a separate negative slope per channel

For `[batch, channels, ...]` inputs, `PReLUConfig::new(channels)` registers a
trainable slope per channel. `PReLUConfig::default()` shares a single learned
slope across all features. Both start at 0.25 unless you set `init`.

```rust
use rusttorch::{Device, Kind, Tensor, nn::{Module, PReLUConfig, VarStore}};

fn main() -> rusttorch::Result<()> {
    let store = VarStore::new(Device::Cpu);
    let activation = PReLUConfig::new(2).build(&(store.root() / "activation"))?;
    let x = Tensor::from_slice(&[-2_f32, 1.]).reshape([1, 2]);
    activation.forward(&x)?.f_sum(Kind::Float)?.f_backward()?;
    assert_eq!(Vec::<f32>::try_from(&activation.weight().grad())?, [-2., 0.]);
    Ok(())
}
```

The registered parameter is `activation.weight`. Resetting the slopes in
place keeps optimizer references valid. For fixed activation functions,
use `ReLU6`, `SELU`, `Mish`, `Hardsigmoid`, `Hardswish`, `LogSigmoid`,
`Softplus`, `Softsign` or `Tanhshrink`. For gated features, `GLU` halves
the size of an even-length axis, using the last axis by default.

## Measure prediction sensitivity

A Jacobian records each output's derivative with respect to every input. Its
shape is `output_shape + input_shape`. For large outputs, compute a vector
product instead: a JVP measures a directional input perturbation; a VJP weights
output sensitivities and propagates them back to an input.

```rust
use rusttorch::{Result, Tensor, autograd::{self, GradOptions}};

fn main() -> Result<()> {
    let input = Tensor::from_slice(&[2_f64, 3.]).set_requires_grad(true);
    let predict = |x: &Tensor| -> Result<Tensor> { Ok(x.f_square()?) };
    let jacobian = autograd::jacobian(predict, &input, false)?;
    assert_eq!(jacobian.size(), [2, 2]);

    let direction = Tensor::from_slice(&[0.1_f64, -0.2]);
    let (prediction, sensitivity) = autograd::jvp(predict, &input, &direction, false)?;
    assert_eq!(prediction.size(), [2]);
    assert_eq!(sensitivity.size(), [2]);
    let weighted = autograd::vjp(
        &predict(&input)?, &input, &Tensor::from_slice(&[1_f64, 0.]),
        GradOptions::default(),
    )?;
    assert_eq!(Vec::<f64>::try_from(weighted)?, [4., 0.]);
    Ok(())
}
```

Functional Jacobians and Hessians return zeros for constant or unused inputs.
A full Jacobian runs one backward pass per output element. The JVP uses two
reverse passes and therefore requires operators with double-backward support.
These helpers accept one dense real tensor input and treat seeds as constants.

With [`native-runtime`](native-runtime-capabilities.md#use-the-optional-native-runtime),
`autograd::forward_jvp(|t| Ok(t.f_square()?), &x, &dx)?` returns the value and
directional derivative in one forward evaluation. It requires native forward
AD support for each operation. Supply a direction with the same shape, dtype
and device as the input. One dual level may be active at a time in a process.

For multiple inputs, use `forward_jvp_many` with one tangent per input.
The closure takes a slice of dual tensors and returns a vector of outputs.
Each output gets its own directional derivative. The reverse-mode counterpart
`vjp_many` is available with default features. It takes one fixed cotangent
per output and returns derivatives in input order. For shared intermediate
results it accumulates the contributions in one backward pass. The
[native examples](../tests/native_training.rs) check both orders of composing
forward and reverse differentiation on a scalar objective.

## Work with multiple arguments and directional curvature

`jacobian_many` returns blocks by output, then input. `hessian_many` returns
the second derivative of a scalar by input pair, including cross terms.
Use `grad_allow_unused` to distinguish a disconnected argument from a
connected derivative that happens to be zero. For a large model, choose
`hvp` or `vhp` to multiply by a direction without constructing a full Hessian.

```rust
use rusttorch::{Kind, Tensor, autograd};

fn main() -> rusttorch::Result<()> {
    let x = Tensor::from_slice(&[2_f64, -1.]);
    let scale = Tensor::from(3_f64);
    let blocks = autograd::hessian_many(
        |args| Ok(args[0].f_square()?.f_mul(&args[1])?.f_sum(Kind::Double)?),
        &[&x, &scale], false,
    )?;
    assert_eq!(Vec::<f64>::try_from(&blocks[0][1])?, [4., -2.]);
    let (_, hv) = autograd::hvp(
        |arg| Ok(arg.f_square()?.f_sum(Kind::Double)?),
        &x, &Tensor::from_slice(&[1_f64, 0.]), false,
    )?;
    assert_eq!(Vec::<f64>::try_from(hv)?, [2., 0.]);
    Ok(())
}
```

With `native-runtime`, `autograd::vmap` applies a deterministic tensor
function over a shared batch size. Pass `Some(axis)` for a mapped input and
`None` for a shared one. Choose a batch axis per result. The function runs
once, even for nested maps. Keep batched arguments inside the closure and
on its calling thread. This implementation uses the pinned legacy batching
dispatcher. Randomness options, chunking, and general transform composition
are outside this contract.

## Inspect curvature of a scalar objective

The Hessian has `input_shape + input_shape` and can help diagnose ill-conditioned
small objectives. Its memory grows quadratically with the number of inputs.

```rust
use rusttorch::{Kind, Result, Tensor, autograd};

fn main() -> Result<()> {
    let input = Tensor::from_slice(&[2_f64, 3.]);
    let curvature = autograd::hessian(
        |x| Ok(x.f_pow_tensor_scalar(3)?.f_sum(Kind::Double)?), &input, false,
    )?;
    assert_eq!(Vec::<f64>::try_from(curvature.f_reshape([-1])?)?, [12., 0., 0., 18.]);
    Ok(())
}
```

## Train through a chosen surrogate derivative

Some models need a discrete forward value and a smooth training approximation.
`with_surrogate_gradient` returns the first tensor's values while using only the
second tensor's derivatives. This straight-through rounding example uses the
identity derivative. The surrogate is an explicit modeling choice; it is not
the mathematical derivative of rounding.

```rust
use rusttorch::{Kind, Result, Tensor, autograd::{self, GradOptions}};

fn main() -> Result<()> {
    let latent = Tensor::from_slice(&[0.2_f64, 1.7]).set_requires_grad(true);
    let codes = autograd::with_surrogate_gradient(&latent.f_round()?, &latent)?;
    assert_eq!(Vec::<f64>::try_from(&codes)?, [0., 2.]);
    let gradient = autograd::grad(
        &codes.f_sum(Kind::Double)?, &[&latent], GradOptions::default()
    )?.remove(0);
    assert_eq!(Vec::<f64>::try_from(gradient)?, [1., 1.]);
    Ok(())
}
```

Both tensors must have the same shape, dtype and device, and the surrogate must
be finite. This is ordinary tensor composition; registering custom backward
callbacks or Python-style custom function objects is outside this API.

## Sample continuous latent variables with gradients

Use `Normal::sample` for detached observations and `Normal::rsample` to optimize
location and scale through sampled values. Leading dimensions specify how many
samples to draw; the broadcast parameter shape comes afterward.

```rust
use rusttorch::{Kind, Result, Tensor, autograd::{self, GradOptions}, distributions::Normal};

fn main() -> Result<()> {
    let location = Tensor::from_slice(&[0_f64, 1.]).set_requires_grad(true);
    let scale = Tensor::from(0.5_f64).set_requires_grad(true);
    let latent = Normal::new(&location, &scale)?;
    let samples = latent.rsample(&[8])?;
    assert_eq!(samples.size(), [8, 2]);
    let objective = samples.f_square()?.f_mean(Kind::Double)?;
    let gradients = autograd::grad(&objective, &[&location, &scale], GradOptions::default())?;
    assert_eq!(gradients[0].size(), [2]);
    assert!(gradients[1].size().is_empty());
    assert!(!latent.sample(&[8])?.requires_grad());
    Ok(())
}
```

Scale must be positive and parameters must be finite real tensors on one dtype
and device. Rebuild a distribution after changing its parameters in place.
`manual_seed` controls the shared native random generator; concurrent random
operations affect its draw order. Equal seeds do not guarantee equal streams
on different devices.

## Choose a continuous distribution and compute quantiles

All five continuous families support detached `sample`, differentiable
`rsample`, elementwise `log_prob`, `cdf`, `icdf`, `mean`, `mode`, `variance`,
`stddev` and `entropy` in nats. The result shape combines the requested
sample axes with the broadcast batch dimensions. For example, compute the
median and 95th percentile of waiting times at two different rates.

```rust
use rusttorch::{Result, Tensor, distributions::Exponential};

fn main() -> Result<()> {
    let rate = Tensor::from_slice(&[0.5_f64, 2.]).set_requires_grad(true);
    let waiting = Exponential::new(&rate)?;
    let p = Tensor::from_slice(&[0.5_f64, 0.95]).reshape([2, 1]);
    let times = waiting.icdf(&p)?;
    assert_eq!(times.size(), [2, 2]);
    assert!(waiting.cdf(&times)?.allclose(&p, 1e-10, 1e-12, false));
    assert!(waiting.rsample(&[16])?.requires_grad());
    Ok(())
}
```

| Constructor | Parameter constraints | Interpretation |
|---|---|---|
| `Exponential::new(&rate)` | Positive rate | Nonnegative waiting times with mean `1 / rate` |
| `Uniform::new(&low, &high)` | Each low strictly below its high | Constant density on `[low, high)`, no unique mode |
| `Normal::new(&location, &scale)` | Positive scale | Gaussian noise with standard deviation `scale` |
| `Laplace::new(&location, &scale)` | Positive scale | Symmetric exponential tails with variance `2 * scale²` |
| `Cauchy::new(&location, &scale)` | Positive scale | Heavy tails with undefined mean and infinite variance |

Use finite real tensors sharing dtype and device. Scores and cumulative
probabilities validate observations against the support. Uniform accepts
both endpoints and returns negative infinity for `log_prob(high)`.
The uniform mode and Cauchy mean are NaN. Quantiles require probabilities
in `[0, 1]`. For unbounded distributions prefer interior probabilities,
especially for Cauchy, where the endpoint values depend on floating-point
rounding of the tangent argument. Seeded CPU draws and gradients are
checked against the pinned PyTorch build.

## Compare distributions and transform Gaussian samples

`kl_divergence(&p, &q)` computes KL(p || q) in nats for two Normals, two
Bernoullis or two Categoricals with equal class counts. It broadcasts batch
axes and retains gradients to both distributions. A positive mass in the
first distribution at a zero-mass outcome in the second gives infinity.

Use a scalar transform to map Gaussian noise to a constrained range. This
example draws probabilities and computes their log density with the
Jacobian correction.

```rust
use rusttorch::{Tensor, Result, distributions::{
    Constraint, Normal, Transform, TransformedDistribution,
}};

fn main() -> Result<()> {
    let base = Normal::new(&Tensor::from(0_f64), &Tensor::from(1_f64))?;
    let model = TransformedDistribution::new(base, vec![Transform::Sigmoid])?;
    let draws = model.rsample(&[8])?;
    let mask = Constraint::Interval(0., 1.).check(&draws)?;
    assert_eq!(mask.all().int64_value(&[]), 1);
    assert_eq!(model.log_prob(&draws)?.size(), [8]);
    Ok(())
}
```

The base must be a Float or Double Normal with scalar events. Compose
`Affine`, `Exp`, `Softplus`, `Sigmoid` and `Tanh` in forward order. Affine
parameters are finite scalars with nonzero scale. Negative scales reverse
the order used for cumulative probabilities and quantiles. Inverses and
scores require observations strictly inside each transform's range.
Quantiles require probabilities strictly between zero and one. Extreme
inputs can round to endpoints, especially with tanh.

`Constraint::check` tests individual floating-point elements, returning a
Boolean mask for scalar lower or upper bounds, closed or half-open
intervals, or integer membership within inclusive bounds.

## Score binary events and choose classes

Use Bernoulli for independent yes/no events and Categorical for one choice
among classes. A categorical parameter's last axis contains the class scores;
its samples are integer labels. Log probabilities retain parameter gradients,
while discrete samples do not.

```rust
use rusttorch::{Result, Tensor, distributions::{Bernoulli, Categorical}};

fn main() -> Result<()> {
    let events = Bernoulli::from_probs(&Tensor::from_slice(&[0.2_f32, 0.8]))?;
    let event_scores = events.log_prob(&Tensor::from_slice(&[0_f32, 1.]))?;
    assert_eq!(event_scores.size(), [2]);

    let choices = Categorical::from_logits(
        &Tensor::from_slice(&[1_f32, 2., 3., 3., 2., 1.]).f_reshape([2, 3])?
    )?;
    let labels = choices.sample(&[4])?;
    assert_eq!(labels.size(), [4, 2]);
    assert_eq!(choices.log_prob(&labels)?.size(), [4, 2]);
    assert_eq!(choices.entropy()?.size(), [2]);
    Ok(())
}
```

For a supervised classifier, prefer the regular cross-entropy training loss.
Distribution objects are useful when the model explicitly samples or evaluates
probabilities. The continuous and discrete families here have scalar events.
Multivariate events and arbitrary base distributions for transforms remain
outside this interface.
