use rusttorch::{
    Device, Kind, Result, Tensor,
    nn::{self, Module, VarStore},
};
use std::process::Command;

fn input() -> Tensor {
    Tensor::from_slice(&[-100f64, -3., -2., -0.5, 0., 0.2, 1., 3., 6., 10., 20., 100.])
        .reshape([1, 3, 4])
        .set_requires_grad(true)
}

#[test]
fn prelu_registers_and_updates_shared_and_per_channel_slopes() -> Result<()> {
    let mut store = VarStore::new(Device::Cpu);
    store.set_kind(Kind::Double);
    let common = rusttorch::nn::PReLUConfig::default().build(&(store.root() / "common"))?;
    assert_eq!(common.weight().double_value(&[0]), 0.25);
    let mut layer = rusttorch::nn::PReLUConfig::new(3)
        .init(-0.125)
        .build(&(store.root() / "channels"))?;
    assert_eq!(store.variables()["channels.weight"].size(), [3]);
    let x = input();
    let y = rusttorch::nn::PReLU::forward(&layer, &x)?;
    assert_eq!(y.double_value(&[0, 0, 0]), 12.5);
    y.f_sum(Kind::Double)?.f_backward()?;
    assert_eq!(
        Vec::<f64>::try_from(&rusttorch::nn::PReLU::weight(&layer).grad())?,
        [-105.5, 0., 0.]
    );
    assert_eq!(x.grad().double_value(&[0, 1, 0]), -0.125);
    let mut optimizer = rusttorch::optim::Sgd::builder()
        .learning_rate(0.01)
        .build(&store)?;
    optimizer.try_step()?;
    assert_ne!(layer.weight().double_value(&[0]), -0.125);
    rusttorch::nn::PReLU::reset_parameters(&mut layer)?;
    assert_eq!(Vec::<f64>::try_from(layer.weight())?, [-0.125; 3]);
    assert!(
        layer
            .forward(&Tensor::from_slice(&[1_f64, 2., 3.]))
            .is_err()
    );
    assert!(layer.forward(&x.to_kind(Kind::Float)).is_err());
    assert!(nn::PReLUConfig::new(0).build(&store.root()).is_err());
    assert!(
        nn::PReLUConfig::new(1)
            .init(f64::NAN)
            .build(&store.root())
            .is_err()
    );
    assert_eq!(store.variables().len(), 2);
    Ok(())
}

#[test]
fn activation_layers_validate_options_shapes_and_boundaries() -> Result<()> {
    let x = input();
    let y = rusttorch::nn::GLU::forward(&rusttorch::nn::GLU::default(), &x)?;
    assert_eq!(y.size(), [1, 3, 2]);
    assert!(nn::GLU::new(1).forward(&x).is_err());
    assert!(nn::GLU::new(i64::MIN).forward(&x).is_err());
    assert!(nn::GLU::default().forward(&Tensor::from(1f64)).is_err());
    assert!(nn::Softplus::new(0., 2.).is_err());
    assert!(nn::Softplus::new(1., f64::INFINITY).is_err());
    let soft = nn::Softplus::new(2., 6.)?;
    let out = rusttorch::nn::Softplus::forward(&soft, &x)?;
    assert!(out.double_value(&[0, 1, 3]) > 3.);
    assert_eq!(out.double_value(&[0, 2, 0]), 6.);
    for value in [
        rusttorch::nn::ReLU6::forward(&rusttorch::nn::ReLU6, &x)?,
        rusttorch::nn::SELU::forward(&rusttorch::nn::SELU, &x)?,
        rusttorch::nn::Mish::forward(&rusttorch::nn::Mish, &x)?,
        rusttorch::nn::Hardsigmoid::forward(&rusttorch::nn::Hardsigmoid, &x)?,
        rusttorch::nn::Hardswish::forward(&rusttorch::nn::Hardswish, &x)?,
        rusttorch::nn::LogSigmoid::forward(&rusttorch::nn::LogSigmoid, &x)?,
        rusttorch::nn::Softsign::forward(&rusttorch::nn::Softsign, &x)?,
        rusttorch::nn::Tanhshrink::forward(&rusttorch::nn::Tanhshrink, &x)?,
    ] {
        assert_eq!(value.size(), x.size());
        value.f_sum(Kind::Double)?.f_backward()?;
    }
    assert!(x.grad().f_isfinite()?.f_all()?.int64_value(&[]) != 0);
    assert_eq!(x.double_value(&[0, 0, 0]), -100.);
    Ok(())
}

#[test]
#[ignore = "requires pinned CPU PyTorch"]
fn activation_layers_match_pinned_python() -> Result<()> {
    let out = Command::new("python")
        .arg("tests/python_reference/activation_layers.py")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let expected: std::collections::BTreeMap<String, Vec<Vec<f64>>> =
        serde_json::from_slice(&out.stdout).unwrap();
    let mut store = VarStore::new(Device::Cpu);
    store.set_kind(Kind::Double);
    let single = nn::PReLUConfig::default().build(&(store.root() / "single"))?;
    let multi = nn::PReLUConfig::new(3)
        .init(-0.125)
        .build(&(store.root() / "multi"))?;
    let layers: [(&str, &dyn Module); 13] = [
        ("ReLU6", &nn::ReLU6),
        ("SELU", &nn::SELU),
        ("Mish", &nn::Mish),
        ("Hardsigmoid", &nn::Hardsigmoid),
        ("Hardswish", &nn::Hardswish),
        ("LogSigmoid", &nn::LogSigmoid),
        ("Softplus", &nn::Softplus::default()),
        ("Softplus_custom", &nn::Softplus::new(2., 6.)?),
        ("Softsign", &nn::Softsign),
        ("Tanhshrink", &nn::Tanhshrink),
        ("GLU", &nn::GLU::default()),
        ("PReLU", &single),
        ("PReLU_custom", &multi),
    ];
    for (name, layer) in layers {
        let x = input();
        let y = layer.forward(&x)?;
        y.f_sum(Kind::Double)?.f_backward()?;
        let mut actual = vec![y, x.grad()];
        if name == "PReLU" {
            actual.push(single.weight().grad())
        }
        if name == "PReLU_custom" {
            actual.push(multi.weight().grad())
        }
        assert_eq!(actual.len(), expected[name].len());
        for (tensor, row) in actual.iter().zip(&expected[name]) {
            assert!(
                tensor.f_reshape([-1])?.f_allclose(
                    &Tensor::from_slice(row),
                    1e-12,
                    1e-12,
                    false
                )?,
                "{name}"
            );
        }
    }
    Ok(())
}
