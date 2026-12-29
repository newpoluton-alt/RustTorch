use rusttorch::{
    Kind, Result, Tensor,
    distributions::{Bernoulli, Categorical, Normal},
};

#[test]
fn kl_divergence_broadcasts_and_handles_zero_mass() -> Result<()> {
    let loc = Tensor::from_slice(&[0_f64, 1.])
        .reshape([2, 1])
        .set_requires_grad(true);
    let scale = Tensor::from_slice(&[1_f64, 2., 3.]).set_requires_grad(true);
    let p = Normal::new(&loc, &scale)?;
    let q = Normal::new(&Tensor::from(0_f64), &Tensor::from(1_f64))?;
    let kl = rusttorch::distributions::kl_divergence(&p, &q)?;
    assert_eq!(kl.size(), [2, 3]);
    kl.sum(Kind::Double).backward();
    assert!(
        loc.grad()
            .equal(&Tensor::from_slice(&[0_f64, 3.]).reshape([2, 1]))
    );
    assert!(scale.grad().allclose(
        &Tensor::from_slice(&[0_f64, 3., 16. / 3.]),
        1e-12,
        1e-12,
        false
    ));
    let zero = Bernoulli::from_probs(&Tensor::from(0_f64))?;
    let one = Bernoulli::from_probs(&Tensor::from(1_f64))?;
    assert_eq!(
        rusttorch::distributions::kl_divergence(&zero, &zero)?.double_value(&[]),
        0.
    );
    assert_eq!(
        rusttorch::distributions::kl_divergence(&zero, &one)?.double_value(&[]),
        f64::INFINITY
    );
    let a = Categorical::from_probs(&Tensor::from_slice(&[1_f32, 0.]))?;
    let b = Categorical::from_probs(&Tensor::from_slice(&[0_f32, 1.]))?;
    let c = Categorical::from_probs(&Tensor::from_slice(&[1_f32]))?;
    assert_eq!(
        rusttorch::distributions::kl_divergence(&a, &a)?.double_value(&[]),
        0.
    );
    assert_eq!(
        rusttorch::distributions::kl_divergence(&a, &b)?.double_value(&[]),
        f64::INFINITY
    );
    assert!(rusttorch::distributions::kl_divergence(&a, &c).is_err());
    Ok(())
}

#[test]
fn transformed_gaussians_invert_and_reject_invalid_support() -> Result<()> {
    use rusttorch::distributions::{Constraint, Transform, TransformedDistribution};
    let normal = || Normal::new(&Tensor::from(0_f64), &Tensor::from(1_f64));
    let p = Tensor::from_slice(&[0.2_f64, 0.6, 0.85]);
    for transform in [
        Transform::Exp,
        Transform::Softplus,
        Transform::Tanh,
        Transform::Sigmoid,
        Transform::Affine {
            loc: 0.1,
            scale: -1.5,
        },
    ] {
        let d = TransformedDistribution::new(normal()?, vec![transform])?;
        assert!(d.cdf(&d.icdf(&p)?)?.allclose(&p, 1e-12, 1e-12, false));
        assert!(d.icdf(&Tensor::from(0_f64)).is_err());
    }
    assert!(
        TransformedDistribution::new(normal()?, vec![Transform::Affine { loc: 0., scale: 0. }])
            .is_err()
    );
    assert!(Transform::Exp.inverse(&Tensor::from(-1_f64)).is_err());
    assert!(Transform::Sigmoid.inverse(&Tensor::from(1_f64)).is_err());
    assert!(Constraint::Interval(2., 1.).check(&p).is_err());
    Ok(())
}

#[test]
#[ignore = "requires pinned Python PyTorch and SafeTensors"]
fn scalar_kl_constraints_and_transforms_match_pinned_python()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let path = std::env::temp_dir().join(format!(
        "rusttorch-probability-{}.safetensors",
        std::process::id()
    ));
    let python = std::env::var("RUSTTORCH_PYTHON").unwrap_or_else(|_| "python".into());
    let status = std::process::Command::new(python)
        .arg("tests/python_reference/probability.py")
        .arg(&path)
        .status()?;
    assert!(status.success());
    let reference = Tensor::read_safetensors(&path)?
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();
    std::fs::remove_file(path)?;
    let check = |key: &str, t: &Tensor| {
        assert_eq!(t.size(), reference[key].size(), "{key}");
        assert!(
            t.allclose(&reference[key], 1e-11, 1e-12, false),
            "{key}: {t:?} != {:?}",
            reference[key]
        );
    };
    let x = Tensor::from_slice(&[-0.4_f64, 0., 0.3, 0.8, 1., 1.1]);
    for (name, rule) in [
        ("gt", rusttorch::distributions::Constraint::GreaterThan(0.)),
        (
            "ge",
            rusttorch::distributions::Constraint::GreaterThanEq(0.),
        ),
        ("lt", rusttorch::distributions::Constraint::LessThan(1.)),
        (
            "closed",
            rusttorch::distributions::Constraint::Interval(0., 1.),
        ),
        (
            "half",
            rusttorch::distributions::Constraint::HalfOpenInterval(0., 1.),
        ),
        (
            "integer",
            rusttorch::distributions::Constraint::IntegerInterval(0, 1),
        ),
    ] {
        assert!(rusttorch::distributions::Constraint::check(&rule, &x)?.f_equal(&reference[name])?);
    }
    let affine = rusttorch::distributions::Transform::Affine {
        loc: 0.25,
        scale: -2.,
    };
    let sigmoid = rusttorch::distributions::Transform::Sigmoid;
    for (name, t) in [
        ("exp", rusttorch::distributions::Transform::Exp),
        ("softplus", rusttorch::distributions::Transform::Softplus),
        ("tanh", rusttorch::distributions::Transform::Tanh),
        ("sigmoid", sigmoid),
        ("affine", affine),
    ] {
        assert_eq!(
            rusttorch::distributions::Transform::sign(&t)?,
            if name == "affine" { -1 } else { 1 }
        );
        let y = rusttorch::distributions::Transform::forward(&t, &x)?;
        check(name, &y);
        check(
            &format!("{name}_inverse"),
            &rusttorch::distributions::Transform::inverse(&t, &y)?,
        );
        check(
            &format!("{name}_jacobian"),
            &rusttorch::distributions::Transform::log_abs_det_jacobian(&t, &x)?,
        );
    }
    let loc = Tensor::from_slice(&[-0.25_f64, 0.125]).set_requires_grad(true);
    let scale = Tensor::from(0.75_f64).set_requires_grad(true);
    let base = Normal::new(&loc, &scale)?;
    let other = Normal::new(
        &Tensor::from_slice(&[0.1_f64, -0.5]).reshape([2, 1]),
        &Tensor::from(2_f64),
    )?;
    let normal = rusttorch::distributions::kl_divergence(&base, &other)?;
    let binary = rusttorch::distributions::kl_divergence(
        &Bernoulli::from_logits(&loc)?,
        &Bernoulli::from_logits(&scale)?,
    )?;
    let classes = rusttorch::distributions::kl_divergence(
        &Categorical::from_logits(&loc)?,
        &Categorical::from_logits(&Tensor::from_slice(&[0.3_f64, 0.6]))?,
    )?;
    let model =
        rusttorch::distributions::TransformedDistribution::new(base, vec![affine, sigmoid])?;
    assert_eq!(model.batch_shape(), [2]);
    let value = Tensor::from_slice(&[0.2_f64, 0.75]).reshape([2, 1]);
    rusttorch::manual_seed(613);
    let draws = rusttorch::distributions::TransformedDistribution::rsample(&model, &[4])?;
    rusttorch::manual_seed(711);
    let sample = rusttorch::distributions::TransformedDistribution::sample(&model, &[2])?;
    assert!(!sample.requires_grad());
    check("sample", &sample);
    let mut objective = Tensor::from(0_f64);
    for (key, tensor) in [
        ("normal", normal),
        ("binary", binary),
        ("classes", classes),
        (
            "score",
            rusttorch::distributions::TransformedDistribution::log_prob(&model, &value)?,
        ),
        (
            "cdf",
            rusttorch::distributions::TransformedDistribution::cdf(&model, &value)?,
        ),
        (
            "quantile",
            rusttorch::distributions::TransformedDistribution::icdf(&model, &value)?,
        ),
        ("rsample", draws),
    ] {
        check(key, &tensor);
        objective = objective.f_add(&tensor.f_sum(Kind::Double)?)?;
    }
    objective.f_backward()?;
    check("dloc", &loc.grad());
    check("dscale", &scale.grad());
    Ok(())
}
