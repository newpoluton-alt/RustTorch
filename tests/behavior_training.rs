//! Float32 contracts paired with tests/python_reference/behavior_training.py.
//! Every test also checks an invariant when run without the pairing harness.
use std::{env, fs};

use rusttorch::{Device, Kind, Reduction, Result, RustTorchError, Tensor, nn::Module};
use serde_json::{Value, json};

fn device() -> Device {
    match env::var("RUSTTORCH_BEHAVIOR_DEVICE").as_deref() {
        Ok("cpu") | Err(env::VarError::NotPresent) => Device::Cpu,
        Ok("mps") => Device::Mps,
        Ok("cuda") => Device::Cuda(0),
        other => panic!("unexpected probe device {other:?}"),
    }
}

fn leaf(values: &[f32]) -> Tensor {
    Tensor::from_slice(values)
        .to_device(device())
        .set_requires_grad(true)
}

fn observe(items: &[(&str, &Tensor)], mut metadata: Value) -> Result<()> {
    let requested = device();
    let mut shapes = json!({});
    let mut strides = json!({});
    let mut values = json!({});
    for &(key, tensor) in items {
        assert!(tensor.defined(), "missing {key}");
        assert_eq!(tensor.device(), requested);
        assert_eq!(tensor.kind(), Kind::Float);
        assert!(!tensor.is_sparse());
        shapes[key] = json!(tensor.size());
        strides[key] = json!(tensor.stride());
        let flat = Vec::<f32>::try_from(tensor.f_to_device(Device::Cpu)?.f_reshape([-1])?)?;
        assert!(flat.iter().all(|v| v.is_finite()), "nonfinite {key}");
        values[key] = json!(flat);
    }
    metadata["shapes"] = shapes;
    metadata["strides"] = strides;
    if let Some(path) = env::var_os("RUSTTORCH_BEHAVIOR_OUTPUT") {
        let name = match requested {
            Device::Cpu => "cpu",
            Device::Mps => "mps",
            Device::Cuda(0) => "cuda",
            _ => unreachable!(),
        };
        let report = json!({
            "device": name, "dtype": "float32", "layout": "strided",
            "metadata": metadata, "values": values,
        });
        fs::write(path, report.to_string()).expect("write paired behavior observation");
    }
    Ok(())
}

#[test]
fn gather_class_scores() -> Result<()> {
    let scores = leaf(&[1., -2., 3., 4., 5., 6.]);
    let labels = Tensor::from_slice(&[1_i64, 0]).to_device(device());
    let selected = rusttorch::tensor::gather_rows(&scores.reshape([2, 3]), &labels)?;
    selected.square().sum(Kind::Float).f_backward()?;
    assert_eq!(selected.size(), [2]);
    assert_eq!(scores.grad().double_value(&[1]), -4.);
    observe(
        &[("scores", &selected), ("gradient", &scores.grad())],
        json!({}),
    )
}

#[test]
fn repeated_group_sum() -> Result<()> {
    let values = leaf(&[-2., 1., 3., 2., 1., 5.]);
    let ids = Tensor::from_slice(&[2_i64, 0, 2]).to_device(device());
    let totals = rusttorch::tensor::scatter_add_rows(3, &ids, &values.reshape([3, 2]))?;
    totals.square().sum(Kind::Float).f_backward()?;
    assert_eq!(totals.double_value(&[1, 0]), 0.);
    assert_eq!(values.grad().double_value(&[5]), 12.);
    observe(
        &[("totals", &totals), ("gradient", &values.grad())],
        json!({}),
    )
}

#[test]
fn replace_masked_values() -> Result<()> {
    let input = leaf(&[1., -2., 0., -3.]);
    let replacements = leaf(&[4., 5., 6., 7.]);
    let output = rusttorch::tensor::replace_masked(&input, &input.lt(0.), &replacements)?;
    output.sum(Kind::Float).f_backward()?;
    assert_eq!(input.double_value(&[1]), -2.);
    assert_eq!(output.double_value(&[1]), 5.);
    observe(
        &[
            ("output", &output),
            ("input_gradient", &input.grad()),
            ("replacement_gradient", &replacements.grad()),
        ],
        json!({}),
    )
}

#[test]
fn gradient_scope_inside_inference() -> Result<()> {
    let input = leaf(&[-1., 0., 3.]);
    let (before, recorded, after) = rusttorch::no_grad(|| {
        let before = input.square();
        let recorded = rusttorch::with_grad(|| input.square());
        (before, recorded, input.square())
    });
    let flags = [
        before.requires_grad(),
        recorded.requires_grad(),
        after.requires_grad(),
        input.square().requires_grad(),
    ];
    assert_eq!(flags, [false, true, false, true]);
    recorded.sum(Kind::Float).f_backward()?;
    observe(
        &[("output", &recorded), ("gradient", &input.grad())],
        json!({"recording":flags}),
    )
}

#[test]
fn strided_projection() -> Result<()> {
    let store = rusttorch::nn::VarStore::new(device());
    let layer: rusttorch::nn::Linear = rusttorch::nn::LinearConfig::new(3, 2)
        .bias(false)
        .build(&store.root())?;
    let weights = Tensor::from_slice(&[1_f32, -1., 0., 2., 1., -2.])
        .reshape([2, 3])
        .to_device(device());
    rusttorch::no_grad(|| layer.weight().shallow_clone().f_copy_(&weights))?;
    let input = Tensor::from_slice(&[1_f32, 2., 3., 4., 5., 6.])
        .reshape([3, 2])
        .to_device(device())
        .transpose(0, 1)
        .set_requires_grad(true);
    assert!(!input.is_contiguous());
    let output = rusttorch::nn::Linear::forward(&layer, &input)?;
    assert!(output.f_equal(&rusttorch::nn::functional::linear(&input, &weights, None)?)?);
    output.square().sum(Kind::Float).f_backward()?;
    assert_eq!(output.double_value(&[0, 1]), -5.);
    observe(
        &[
            ("output", &output),
            ("input_gradient", &input.grad()),
            ("weight_gradient", &layer.weight().grad()),
        ],
        json!({"input_stride": input.stride()}),
    )
}

#[test]
fn relu_zero_boundary() -> Result<()> {
    let input = leaf(&[-1., 0., 2., 4.]);
    let output = rusttorch::nn::ReLU::forward(&rusttorch::nn::ReLU, &input)?;
    assert!(output.f_equal(&rusttorch::nn::functional::relu(&input)?)?);
    output.sum(Kind::Float).f_backward()?;
    assert_eq!(input.grad().double_value(&[1]), 0.);
    assert_eq!(input.grad().double_value(&[2]), 1.);
    observe(
        &[("output", &output), ("gradient", &input.grad())],
        json!({}),
    )
}

#[test]
fn flatten_transposed_features() -> Result<()> {
    let input = leaf(&[1., 2., 3., 4., 5., 6., 7., 8.]);
    let transposed = input.reshape([2, 2, 2]).transpose(1, 2);
    let unchanged = rusttorch::nn::Identity::forward(&rusttorch::nn::Identity, &transposed)?;
    let output = rusttorch::nn::Flatten::forward(&rusttorch::nn::Flatten::default(), &unchanged)?;
    assert!(output.f_equal(&rusttorch::nn::functional::flatten(&transposed, 1, -1)?)?);
    assert_eq!(output.size(), [2, 4]);
    assert_eq!(output.double_value(&[0, 1]), 3.);
    output.square().sum(Kind::Float).f_backward()?;
    observe(
        &[("output", &output), ("gradient", &input.grad())],
        json!({"input_stride": unchanged.stride()}),
    )
}

#[test]
fn gelu_approximation_gradients() -> Result<()> {
    let input = leaf(&[-3., -0.5, 0., 0.5, 3.]);
    let other = input.detach().set_requires_grad(true);
    let exact = rusttorch::nn::functional::gelu(&input)?;
    let mode = rusttorch::nn::GeluApproximation::Tanh;
    let tanh = rusttorch::nn::functional::gelu_with_approximation(&other, mode)?;
    let layer = rusttorch::nn::Gelu::new(mode);
    assert!(tanh.f_equal(&rusttorch::nn::Gelu::forward(&layer, &other)?)?);
    exact.sum(Kind::Float).f_backward()?;
    tanh.sum(Kind::Float).f_backward()?;
    assert_eq!(input.grad().double_value(&[2]), 0.5);
    assert_eq!(other.grad().double_value(&[2]), 0.5);
    observe(
        &[
            ("exact", &exact),
            ("tanh", &tanh),
            ("exact_gradient", &input.grad()),
            ("tanh_gradient", &other.grad()),
        ],
        json!({}),
    )
}

#[test]
fn dropout_training_and_inference() -> Result<()> {
    let input = leaf(&[1., -2., 3.]);
    let layer = rusttorch::nn::Dropout::new(1.)?;
    let training = rusttorch::nn::Dropout::forward_t(&layer, &input, true)?;
    let evaluation = rusttorch::nn::Dropout::forward_t(&layer, &input, false)?;
    assert!(training.f_equal(&rusttorch::nn::functional::dropout(&input, 1., true)?)?);
    assert!(training.f_equal(&input.zeros_like())?);
    assert!(evaluation.f_equal(&input)?);
    training.f_add(&evaluation)?.sum(Kind::Float).f_backward()?;
    assert!(input.grad().f_equal(&input.ones_like())?);
    observe(
        &[
            ("training", &training),
            ("evaluation", &evaluation),
            ("gradient", &input.grad()),
        ],
        json!({}),
    )
}

#[test]
fn rejects_dropout_above_one() -> Result<()> {
    let input = leaf(&[1., -2.]);
    let error = rusttorch::nn::functional::dropout(&input, 1.25, true).unwrap_err();
    assert!(matches!(
        error,
        RustTorchError::InvalidConfiguration {
            field: "dropout probability",
            ..
        }
    ));
    assert!(!input.grad().defined());
    observe(&[("input", &input)], json!({"error":"probability_range"}))
}

#[test]
fn mean_squared_error() -> Result<()> {
    let predictions = leaf(&[-1., 0., 2., 3.]);
    let labels = leaf(&[0., -1., 0., 2.]);
    let loss = rusttorch::nn::functional::mse_loss(&predictions, &labels)?;
    loss.f_backward()?;
    assert_eq!(loss.double_value(&[]), 1.75);
    assert!(predictions.grad().f_equal(&labels.grad().neg())?);
    observe(
        &[
            ("loss", &loss),
            ("prediction_gradient", &predictions.grad()),
            ("label_gradient", &labels.grad()),
        ],
        json!({}),
    )
}

#[test]
fn weighted_cross_entropy() -> Result<()> {
    let logits = leaf(&[2., 0., -1., -1., 3., 1., 2., 0., 3.]);
    let labels = Tensor::from_slice(&[0_i64, -100, 2]).to_device(device());
    let weights = Tensor::from_slice(&[1_f32, 2., 3.]).to_device(device());
    let loss = rusttorch::nn::functional::cross_entropy_with_options(
        &logits.reshape([3, 3]),
        &labels,
        rusttorch::nn::functional::CrossEntropyOptions {
            weight: Some(&weights),
            label_smoothing: 0.125,
            ..Default::default()
        },
    )?;
    loss.f_backward()?;
    assert!(logits.grad().narrow(0, 3, 3).eq(0.).all().int64_value(&[]) != 0);
    assert!(loss.double_value(&[]) > 0.);
    observe(&[("loss", &loss), ("gradient", &logits.grad())], json!({}))
}

#[test]
fn binary_logits_with_positive_weights() -> Result<()> {
    let logits = leaf(&[-4., 1., 2., -2.]);
    let labels = Tensor::from_slice(&[0_f32, 1., 1., 0.])
        .reshape([2, 2])
        .to_device(device());
    let positive = Tensor::from_slice(&[1_f32, 3.]).to_device(device());
    let loss = rusttorch::nn::functional::binary_cross_entropy_with_logits(
        &logits.reshape([2, 2]),
        &labels,
        None,
        Some(&positive),
        Reduction::None,
    )?;
    loss.sum(Kind::Float).f_backward()?;
    assert_eq!(loss.size(), [2, 2]);
    assert!(logits.grad().double_value(&[1]) < 0.);
    observe(&[("loss", &loss), ("gradient", &logits.grad())], json!({}))
}

#[test]
fn normal_broadcast_scores() -> Result<()> {
    let mean = leaf(&[0.25, -0.5]);
    let scale = leaf(&[0.75]);
    let distribution = rusttorch::distributions::Normal::new(&mean, &scale)?;
    let samples = Tensor::from_slice(&[0.5_f32, -1.])
        .reshape([2, 1])
        .to_device(device());
    let scores = rusttorch::distributions::Normal::log_prob(&distribution, &samples)?;
    let entropy = rusttorch::distributions::Normal::entropy(&distribution)?;
    let centers = rusttorch::distributions::Normal::mean(&distribution);
    let variance = rusttorch::distributions::Normal::variance(&distribution)?;
    scores.f_add(&entropy)?.sum(Kind::Float).f_backward()?;
    assert_eq!(scores.size(), [2, 2]);
    assert_eq!(variance.double_value(&[1]), 0.5625);
    observe(
        &[
            ("scores", &scores),
            ("entropy", &entropy),
            ("mean", &centers),
            ("variance", &variance),
            ("mean_gradient", &mean.grad()),
            ("scale_gradient", &scale.grad()),
        ],
        json!({}),
    )
}

#[test]
fn rejects_nonpositive_normal_scale() -> Result<()> {
    let mean = leaf(&[-1., 1.]);
    let scale = leaf(&[1., 0.]);
    let error = rusttorch::distributions::Normal::new(&mean, &scale).unwrap_err();
    assert!(matches!(
        error,
        RustTorchError::InvalidConfiguration { field: "scale", .. }
    ));
    assert!(!mean.grad().defined() && !scale.grad().defined());
    observe(
        &[("mean", &mean), ("scale", &scale)],
        json!({"error":"nonpositive_scale"}),
    )
}

#[test]
fn bernoulli_broadcast_scores() -> Result<()> {
    let logits = leaf(&[-2., 1., 0., 3.]);
    let events = rusttorch::distributions::Bernoulli::from_logits(&logits.reshape([2, 2]))?;
    let outcomes = Tensor::from_slice(&[1_f32, 0.]).to_device(device());
    let scores = rusttorch::distributions::Bernoulli::log_prob(&events, &outcomes)?;
    let entropy = rusttorch::distributions::Bernoulli::entropy(&events)?;
    let probabilities = rusttorch::distributions::Bernoulli::probabilities(&events);
    scores.f_add(&entropy)?.sum(Kind::Float).f_backward()?;
    assert_eq!(scores.size(), [2, 2]);
    assert_eq!(probabilities.double_value(&[1, 0]), 0.5);
    observe(
        &[
            ("scores", &scores),
            ("entropy", &entropy),
            ("probabilities", probabilities),
            ("gradient", &logits.grad()),
        ],
        json!({}),
    )
}

#[test]
fn categorical_broadcast_scores() -> Result<()> {
    let logits = leaf(&[1., 2., -1., -1., 0., 2.]);
    let choices = rusttorch::distributions::Categorical::from_logits(&logits.reshape([2, 3]))?;
    let labels = Tensor::from_slice(&[2_i64, 0])
        .reshape([2, 1])
        .to_device(device());
    let scores = rusttorch::distributions::Categorical::log_prob(&choices, &labels)?;
    let entropy = rusttorch::distributions::Categorical::entropy(&choices)?;
    let probabilities = rusttorch::distributions::Categorical::probabilities(&choices);
    scores.f_add(&entropy)?.sum(Kind::Float).f_backward()?;
    assert_eq!(scores.size(), [2, 2]);
    assert_eq!(probabilities.size(), [2, 3]);
    observe(
        &[
            ("scores", &scores),
            ("entropy", &entropy),
            ("probabilities", probabilities),
            ("gradient", &logits.grad()),
        ],
        json!({}),
    )
}
