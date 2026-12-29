use rusttorch::{
    Device, Kind, Result, Tensor,
    lazy::LazyLinearConfig,
    nn::{Module, VarStore},
};
use std::sync::Mutex;

static SEED: Mutex<()> = Mutex::new(());

#[test]
fn lazy_linear_registers_once_and_reuses_learned_parameters() -> Result<()> {
    let _guard = SEED.lock().unwrap();
    rusttorch::manual_seed(719);
    let mut store = VarStore::new(Device::Cpu);
    let layer =
        rusttorch::lazy::LazyLinearConfig::new(2).build(&(store.root().set_group(3) / "head"))?;
    assert!(rusttorch::lazy::LazyLinear::weight(&layer).is_none());
    assert!(rusttorch::lazy::LazyLinear::bias(&layer).is_none());
    assert!(store.variables().is_empty());
    let x = Tensor::from_slice(&[0.2f32, 1., 2.]);
    let first = rusttorch::lazy::LazyLinear::forward(&layer, &x)?;
    assert_eq!(first.size(), [2]);
    assert_eq!(rusttorch::lazy::LazyLinear::in_features(&layer), Some(3));
    rusttorch::lazy::LazyLinear::initialize_parameters(&layer, &x)?;
    assert_eq!(store.variables().len(), 2);
    assert_eq!(store.variables()["head.weight"].size(), [2, 3]);
    assert_eq!(store.variables()["head.bias"].size(), [2]);
    assert!(layer.forward(&x)?.f_equal(&first)?);
    let mut optimizer = rusttorch::optim::Sgd::builder()
        .learning_rate(0.1)
        .build(&store)?;
    assert_eq!(optimizer.parameter_groups()[0].id, 3);
    optimizer.backward_step(&first.f_sum(Kind::Float)?)?;
    assert!(!layer.forward(&x)?.f_equal(&first)?);
    assert!(layer.forward(&x.reshape([3, 1])).is_err());
    let input = x.reshape([1, 1, 3]).repeat([3, 2, 1]).transpose(0, 1);
    let expected = layer.forward(&input)?;
    assert_eq!(expected.size(), [2, 3, 2]);
    let weight = layer.weight().unwrap().data_ptr();
    let bias = layer.bias().unwrap().data_ptr();
    let regular = rusttorch::lazy::LazyLinear::into_linear(layer)?;
    assert_eq!(regular.weight().data_ptr(), weight);
    assert_eq!(regular.bias().unwrap().data_ptr(), bias);
    assert!(regular.forward(&input)?.f_equal(&expected)?);
    store.freeze();
    // Frozen parameters can select a different float32 kernel for strided inputs.
    let frozen = regular.forward(&input)?;
    assert!(!frozen.requires_grad());
    assert!(frozen.f_allclose(&expected, 1e-6, 1e-6, false)?);
    Ok(())
}

#[test]
fn lazy_linear_rejects_bad_first_input_and_name_conflicts() -> Result<()> {
    let _guard = SEED.lock().unwrap();
    let store = VarStore::new(Device::Cpu);
    assert!(LazyLinearConfig::new(-1).build(&store.root()).is_err());
    let layer = LazyLinearConfig::new(2).bias(false).build(&store.root())?;
    for bad in [
        Tensor::new(),
        Tensor::from(2f32),
        Tensor::from_slice(&[1f64]),
        Tensor::zeros([2, 0], (Kind::Float, Device::Cpu)),
    ] {
        assert!(layer.forward(&bad).is_err());
    }
    assert!(store.variables().is_empty());
    let x = Tensor::from_slice(&[1f32, 2.]);
    layer.initialize_parameters(&x)?;
    assert!(layer.bias().is_none());
    assert_eq!(store.variables().len(), 1);
    let other = LazyLinearConfig::new(2).build(&store.root())?;
    assert!(other.initialize_parameters(&x).is_err());
    assert!(other.into_linear().is_err());
    assert_eq!(store.variables().len(), 1);
    Ok(())
}

#[test]
#[ignore = "requires pinned CPU PyTorch"]
fn lazy_linear_matches_pinned_python() -> Result<()> {
    let _guard = SEED.lock().unwrap();
    let out = std::process::Command::new("python")
        .arg("tests/python_reference/lazy_linear.py")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let expected: [Vec<Vec<f64>>; 2] = serde_json::from_slice(&out.stdout).unwrap();
    for (bias, reference) in [true, false].into_iter().zip(expected) {
        rusttorch::manual_seed(719);
        let mut store = VarStore::new(Device::Cpu);
        store.set_kind(Kind::Double);
        let layer = LazyLinearConfig::new(2).bias(bias).build(&store.root())?;
        let x = Tensor::from_slice(&[0.4f64, -0.5, 0.6, 0.2, 0.7, -0.1])
            .reshape([1, 2, 3])
            .set_requires_grad(true);
        let y = layer.forward(&x)?;
        y.f_square()?.f_sum(Kind::Double)?.f_backward()?;
        let w = layer.weight().unwrap();
        let mut actual = vec![w.shallow_clone(), y, x.grad(), w.grad()];
        if let Some(b) = layer.bias() {
            actual.extend([b.shallow_clone(), b.grad()]);
        }
        assert_eq!(actual.len(), reference.len());
        for (tensor, row) in actual.iter().zip(reference) {
            assert!(tensor.f_reshape([-1])?.f_allclose(
                &Tensor::from_slice(&row),
                1e-12,
                1e-12,
                false
            )?);
        }
    }
    Ok(())
}
