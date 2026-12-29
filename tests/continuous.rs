use rusttorch::{
    Kind, Result, Tensor,
    autograd::{self, GradOptions},
};
use std::collections::BTreeMap;

#[test]
fn continuous_support_and_quantile_boundaries_are_explicit() -> Result<()> {
    let zero = Tensor::from(0_f64);
    let one = Tensor::from(1_f64);
    let ends = Tensor::from_slice(&[0_f64, 1.]);
    let exponential = rusttorch::distributions::Exponential::new(&one)?;
    let uniform = rusttorch::distributions::Uniform::new(&zero, &one)?;
    let laplace = rusttorch::distributions::Laplace::new(&zero, &one)?;
    let cauchy = rusttorch::distributions::Cauchy::new(&zero, &one)?;
    let normal = rusttorch::distributions::Normal::new(&zero, &one)?;
    assert_eq!(exponential.icdf(&ends)?.double_value(&[1]), f64::INFINITY);
    assert_eq!(uniform.log_prob(&one)?.double_value(&[]), f64::NEG_INFINITY);
    assert_eq!(uniform.log_prob(&zero)?.double_value(&[]), 0.);
    assert!(uniform.cdf(&ends)?.f_equal(&ends)?);
    assert!(uniform.icdf(&ends)?.f_equal(&ends)?);
    assert!(uniform.mode()?.double_value(&[]).is_nan());
    assert!(cauchy.mean()?.double_value(&[]).is_nan());
    assert_eq!(cauchy.variance()?.double_value(&[]), f64::INFINITY);
    for quantiles in [normal.icdf(&ends)?, laplace.icdf(&ends)?] {
        assert_eq!(quantiles.double_value(&[0]), f64::NEG_INFINITY);
        assert_eq!(quantiles.double_value(&[1]), f64::INFINITY);
    }
    let p = Tensor::from_slice(&[0.1_f64, 0.5, 0.9]);
    for recovered in [
        exponential.cdf(&exponential.icdf(&p)?)?,
        uniform.cdf(&uniform.icdf(&p)?)?,
        laplace.cdf(&laplace.icdf(&p)?)?,
        cauchy.cdf(&cauchy.icdf(&p)?)?,
        normal.cdf(&normal.icdf(&p)?)?,
    ] {
        assert!(p.allclose(&recovered, 1e-12, 1e-12, false));
    }
    Ok(())
}

#[test]
fn continuous_invalid_parameters_observations_and_shapes_return_errors() -> Result<()> {
    use rusttorch::distributions::{Cauchy, Exponential, Laplace, Normal, Uniform};
    let zero = Tensor::from(0_f64);
    let one = Tensor::from(1_f64);
    let bad = Tensor::from(-1_f64);
    for value in [0., -1., f64::NAN, f64::INFINITY] {
        let scale = Tensor::from(value);
        assert!(Exponential::new(&scale).is_err());
        assert!(Uniform::new(&zero, &scale).is_err());
        assert!(Laplace::new(&zero, &scale).is_err());
        assert!(Cauchy::new(&zero, &scale).is_err());
    }
    let a = Tensor::from_slice(&[0_f64, 0.]);
    let b = Tensor::from_slice(&[1_f64, 2., 3.]);
    assert!(Uniform::new(&a, &b).is_err());
    assert!(Laplace::new(&a, &b).is_err());
    assert!(Cauchy::new(&a, &b).is_err());
    assert!(Cauchy::new(&a, &Tensor::from(1_f32)).is_err());
    assert!(Exponential::new(&Tensor::from(1_i64)).is_err());
    assert!(Exponential::new(&Tensor::new()).is_err());
    let exp = Exponential::new(&one)?;
    let uniform = Uniform::new(&zero, &one)?;
    let laplace = Laplace::new(&zero, &one)?;
    let cauchy = Cauchy::new(&zero, &one)?;
    let normal = Normal::new(&zero, &one)?;
    assert!(exp.log_prob(&bad).is_err());
    assert!(exp.cdf(&bad).is_err());
    assert!(uniform.log_prob(&bad).is_err());
    assert!(uniform.cdf(&Tensor::from(2_f64)).is_err());
    assert!(cauchy.log_prob(&Tensor::from(f64::NAN)).is_err());
    assert!(laplace.cdf(&Tensor::from(0_f32)).is_err());
    for v in [-0.001, 1.001, f64::NAN] {
        let p = Tensor::from(v);
        assert!(exp.icdf(&p).is_err());
        assert!(uniform.icdf(&p).is_err());
        assert!(laplace.icdf(&p).is_err());
        assert!(cauchy.icdf(&p).is_err());
        assert!(normal.icdf(&p).is_err());
    }
    assert!(exp.sample(&[-1]).is_err());
    assert!(uniform.sample(&[-1]).is_err());
    assert!(laplace.rsample(&[-1]).is_err());
    assert!(cauchy.rsample(&[-1]).is_err());
    Ok(())
}

// The ignored Python comparison and the independent CPU replay test both
// own the process-wide generator while they draw. Serialize even with --include-ignored.
static STREAM: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn continuous_reparameterized_draws_replay_and_differentiate() -> Result<()> {
    use rusttorch::distributions::{Cauchy, Exponential, Laplace, Uniform};
    let _exclusive = STREAM.lock().unwrap();
    let location = Tensor::from_slice(&[-0.5_f32, 0.25])
        .reshape([2, 1])
        .set_requires_grad(true);
    let scale = Tensor::from_slice(&[1_f32, 2., 3.]).set_requires_grad(true);
    let exp = Exponential::new(&scale)?;
    let uniform = Uniform::new(&location, &scale)?;
    let laplace = Laplace::new(&location, &scale)?;
    let cauchy = Cauchy::new(&location, &scale)?;
    let draw = || -> Result<_> {
        rusttorch::manual_seed(812);
        Ok([
            exp.rsample(&[4])?,
            uniform.rsample(&[4])?,
            laplace.rsample(&[4])?,
            cauchy.rsample(&[4])?,
        ])
    };
    let samples = draw()?;
    assert_eq!(samples[0].size(), [4, 3]);
    for (i, (sample, replay)) in samples.iter().zip(draw()?).enumerate() {
        assert!(sample.f_equal(&replay)?);
        if i > 0 {
            assert_eq!(sample.size(), [4, 2, 3]);
        }
        let parameters = if i == 0 {
            vec![&scale]
        } else {
            vec![&location, &scale]
        };
        let gradients = autograd::grad(
            &sample.sum(Kind::Float),
            &parameters,
            GradOptions::default(),
        )?;
        for gradient in gradients {
            assert_ne!(gradient.isfinite().all().int64_value(&[]), 0);
            assert!(gradient.abs().sum(Kind::Float).double_value(&[]) > 0.);
        }
    }
    for sample in [
        exp.sample(&[0])?,
        uniform.sample(&[0])?,
        laplace.sample(&[0])?,
        cauchy.sample(&[0])?,
    ] {
        assert_eq!(sample.numel(), 0);
        assert!(!sample.requires_grad());
    }
    Ok(())
}

fn compare(
    reference: &BTreeMap<String, Tensor>,
    family: &str,
    parameters: &[&Tensor],
    observations: &[(&str, Tensor)],
) -> Result<()> {
    let check = |key: &str, value: &Tensor| {
        let name = format!("{family}.{key}");
        let expected = &reference[&name];
        assert_eq!(value.size(), expected.size(), "{name}");
        assert_eq!(value.kind(), expected.kind(), "{name}");
        assert!(
            value.allclose(expected, 1e-11, 1e-12, true),
            "{name}: {value:?} vs {expected:?}"
        );
    };
    let mut objective = Tensor::from(0_f64);
    for (key, tensor) in observations {
        check(key, tensor);
        if matches!(*key, "rsample" | "log_prob" | "cdf" | "icdf" | "entropy") {
            objective = objective.f_add(&tensor.f_sum(Kind::Double)?)?;
        }
    }
    let grads = autograd::grad(&objective, parameters, GradOptions::default())?;
    check("scale_grad", grads.last().unwrap());
    if grads.len() == 2 {
        check("loc_grad", &grads[0]);
    }
    Ok(())
}

#[test]
#[ignore = "requires pinned PyTorch and SafeTensors"]
fn continuous_scores_draws_and_gradients_match_pinned_python()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let path = std::env::temp_dir().join(format!(
        "rusttorch-continuous-{}.safetensors",
        std::process::id()
    ));
    let python = std::env::var("RUSTTORCH_PYTHON").unwrap_or_else(|_| "python".into());
    let status = std::process::Command::new(python)
        .arg("tests/python_reference/continuous.py")
        .arg(&path)
        .status()?;
    assert!(status.success());
    let reference = Tensor::read_safetensors(&path)?
        .into_iter()
        .collect::<BTreeMap<_, _>>();
    std::fs::remove_file(path)?;
    let _exclusive = STREAM.lock().unwrap();
    let scale = Tensor::from_slice(&[1.25_f64, 2., 3.5]).set_requires_grad(true);
    let loc = Tensor::from_slice(&[-0.5_f64, 0.125])
        .reshape([2, 1])
        .set_requires_grad(true);
    let values = Tensor::from_slice(&[0.25_f64, 0.75]).reshape([2, 1, 1]);
    let probabilities = Tensor::from_slice(&[0.125_f64, 0.4, 0.875]).reshape([3, 1, 1]);

    let dist = rusttorch::distributions::Exponential::new(&scale)?;
    assert_eq!(
        rusttorch::distributions::Exponential::batch_shape(&dist),
        [3]
    );
    rusttorch::manual_seed(847);
    let draws = rusttorch::distributions::Exponential::rsample(&dist, &[3])?;
    rusttorch::manual_seed(901);
    let sample = rusttorch::distributions::Exponential::sample(&dist, &[2, 2])?;
    assert!(!sample.requires_grad());
    compare(
        &reference,
        "Exponential",
        &[&scale],
        &[
            ("rsample", draws),
            ("sample", sample),
            (
                "log_prob",
                rusttorch::distributions::Exponential::log_prob(&dist, &values)?,
            ),
            (
                "cdf",
                rusttorch::distributions::Exponential::cdf(&dist, &values)?,
            ),
            (
                "icdf",
                rusttorch::distributions::Exponential::icdf(&dist, &probabilities)?,
            ),
            (
                "entropy",
                rusttorch::distributions::Exponential::entropy(&dist)?,
            ),
            ("mean", rusttorch::distributions::Exponential::mean(&dist)?),
            ("mode", rusttorch::distributions::Exponential::mode(&dist)?),
            (
                "variance",
                rusttorch::distributions::Exponential::variance(&dist)?,
            ),
            (
                "stddev",
                rusttorch::distributions::Exponential::stddev(&dist)?,
            ),
        ],
    )?;

    let dist = rusttorch::distributions::Uniform::new(&loc, &scale)?;
    assert_eq!(
        rusttorch::distributions::Uniform::batch_shape(&dist),
        [2, 3]
    );
    rusttorch::manual_seed(847);
    let draws = rusttorch::distributions::Uniform::rsample(&dist, &[3])?;
    rusttorch::manual_seed(901);
    let sample = rusttorch::distributions::Uniform::sample(&dist, &[2, 2])?;
    assert!(!sample.requires_grad());
    compare(
        &reference,
        "Uniform",
        &[&loc, &scale],
        &[
            ("rsample", draws),
            ("sample", sample),
            (
                "log_prob",
                rusttorch::distributions::Uniform::log_prob(&dist, &values)?,
            ),
            (
                "cdf",
                rusttorch::distributions::Uniform::cdf(&dist, &values)?,
            ),
            (
                "icdf",
                rusttorch::distributions::Uniform::icdf(&dist, &probabilities)?,
            ),
            (
                "entropy",
                rusttorch::distributions::Uniform::entropy(&dist)?,
            ),
            ("mean", rusttorch::distributions::Uniform::mean(&dist)?),
            ("mode", rusttorch::distributions::Uniform::mode(&dist)?),
            (
                "variance",
                rusttorch::distributions::Uniform::variance(&dist)?,
            ),
            ("stddev", rusttorch::distributions::Uniform::stddev(&dist)?),
        ],
    )?;

    let dist = rusttorch::distributions::Laplace::new(&loc, &scale)?;
    assert_eq!(
        rusttorch::distributions::Laplace::batch_shape(&dist),
        [2, 3]
    );
    rusttorch::manual_seed(847);
    let draws = rusttorch::distributions::Laplace::rsample(&dist, &[3])?;
    rusttorch::manual_seed(901);
    let sample = rusttorch::distributions::Laplace::sample(&dist, &[2, 2])?;
    assert!(!sample.requires_grad());
    compare(
        &reference,
        "Laplace",
        &[&loc, &scale],
        &[
            ("rsample", draws),
            ("sample", sample),
            (
                "log_prob",
                rusttorch::distributions::Laplace::log_prob(&dist, &values)?,
            ),
            (
                "cdf",
                rusttorch::distributions::Laplace::cdf(&dist, &values)?,
            ),
            (
                "icdf",
                rusttorch::distributions::Laplace::icdf(&dist, &probabilities)?,
            ),
            (
                "entropy",
                rusttorch::distributions::Laplace::entropy(&dist)?,
            ),
            ("mean", rusttorch::distributions::Laplace::mean(&dist)),
            ("mode", rusttorch::distributions::Laplace::mode(&dist)),
            (
                "variance",
                rusttorch::distributions::Laplace::variance(&dist)?,
            ),
            ("stddev", rusttorch::distributions::Laplace::stddev(&dist)?),
        ],
    )?;

    let dist = rusttorch::distributions::Cauchy::new(&loc, &scale)?;
    assert_eq!(rusttorch::distributions::Cauchy::batch_shape(&dist), [2, 3]);
    rusttorch::manual_seed(847);
    let draws = rusttorch::distributions::Cauchy::rsample(&dist, &[3])?;
    rusttorch::manual_seed(901);
    let sample = rusttorch::distributions::Cauchy::sample(&dist, &[2, 2])?;
    assert!(!sample.requires_grad());
    compare(
        &reference,
        "Cauchy",
        &[&loc, &scale],
        &[
            ("rsample", draws),
            ("sample", sample),
            (
                "log_prob",
                rusttorch::distributions::Cauchy::log_prob(&dist, &values)?,
            ),
            (
                "cdf",
                rusttorch::distributions::Cauchy::cdf(&dist, &values)?,
            ),
            (
                "icdf",
                rusttorch::distributions::Cauchy::icdf(&dist, &probabilities)?,
            ),
            ("entropy", rusttorch::distributions::Cauchy::entropy(&dist)?),
            ("mean", rusttorch::distributions::Cauchy::mean(&dist)?),
            ("mode", rusttorch::distributions::Cauchy::mode(&dist)),
            (
                "variance",
                rusttorch::distributions::Cauchy::variance(&dist)?,
            ),
            ("stddev", rusttorch::distributions::Cauchy::stddev(&dist)?),
        ],
    )?;

    let dist = rusttorch::distributions::Normal::new(&loc, &scale)?;
    assert_eq!(rusttorch::distributions::Normal::batch_shape(&dist), [2, 3]);
    rusttorch::manual_seed(847);
    let draws = rusttorch::distributions::Normal::rsample(&dist, &[3])?;

    compare(
        &reference,
        "Normal",
        &[&loc, &scale],
        &[
            ("rsample", draws),
            (
                "log_prob",
                rusttorch::distributions::Normal::log_prob(&dist, &values)?,
            ),
            (
                "cdf",
                rusttorch::distributions::Normal::cdf(&dist, &values)?,
            ),
            (
                "icdf",
                rusttorch::distributions::Normal::icdf(&dist, &probabilities)?,
            ),
            ("entropy", rusttorch::distributions::Normal::entropy(&dist)?),
            ("mean", rusttorch::distributions::Normal::mean(&dist)),
            ("mode", rusttorch::distributions::Normal::mode(&dist)),
            (
                "variance",
                rusttorch::distributions::Normal::variance(&dist)?,
            ),
            ("stddev", rusttorch::distributions::Normal::stddev(&dist)),
        ],
    )?;
    Ok(())
}
