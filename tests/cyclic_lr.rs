use rusttorch::{
    Device, Kind, Result, Tensor,
    checkpoint::{self, CheckpointLimits, TrainingCheckpoint},
    nn::VarStore,
    optim::{CyclicLr, Optimizer, Sgd},
};
type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

fn model() -> Result<(VarStore, Tensor, Optimizer)> {
    let mut store = VarStore::new(Device::Cpu);
    store.set_kind(Kind::Double);
    let p = store
        .root()
        .set_group(2)
        .f_var_copy("p", &Tensor::from_slice(&[0.4_f64, -0.5]))?;
    let optimizer = Sgd::builder().learning_rate(0.1).build(&store)?;
    Ok((store, p, optimizer))
}

#[test]
fn cyclic_lr_restores_the_next_momentum_update_exactly() -> TestResult {
    let (store, p, mut optimizer) = model()?;
    let mut schedule = CyclicLr::new(&mut optimizer, 0.01, 0.07, 3, 2, 0.75, 0.95)?;
    for _ in 0..4 {
        optimizer.backward_step(&p.square().sum(Kind::Double))?;
        schedule.step(&mut optimizer)?;
    }
    let path = std::env::temp_dir().join(format!("rusttorch-cycle-{}.rtckpt", std::process::id()));
    let limits = CheckpointLimits::default();
    checkpoint::save(&path, &store, &mut optimizer, &schedule, limits)?;
    let (new_store, q, mut other) = model()?;
    let mut restored =
        TrainingCheckpoint::<CyclicLr>::read(&path, limits)?.restore(&new_store, &mut other)?;
    std::fs::remove_file(path)?;
    for _ in 0..9 {
        optimizer.backward_step(&p.square().sum(Kind::Double))?;
        other.backward_step(&q.square().sum(Kind::Double))?;
        schedule.step(&mut optimizer)?;
        restored.step(&mut other)?;
        assert_eq!(schedule, restored);
        assert!(p.f_equal(&q)?);
        assert_eq!(optimizer.state_dict()?, other.state_dict()?);
    }
    Ok(())
}

#[test]
fn cyclic_lr_rejects_invalid_settings_and_drift_before_mutating() -> TestResult {
    let (store, p, mut opt) = model()?;
    let original = opt.state_dict()?;
    assert!(CyclicLr::new(&mut opt, 0.1, 0., 1, 1, 0.7, 0.9).is_err());
    assert!(CyclicLr::new(&mut opt, 0., 0.1, u64::MAX, 1, 0.7, 0.9).is_err());
    assert!(CyclicLr::new(&mut opt, 0., 0.1, 1, 1, 0., 0.9).is_err());
    assert_eq!(original, opt.state_dict()?);
    let mut adam = rusttorch::optim::Adam::builder().build(&store)?;
    assert!(CyclicLr::new(&mut adam, 0., 0.1, 1, 1, 0.7, 0.9).is_err());
    opt.backward_step(&p.square().sum(Kind::Double))?;
    assert!(CyclicLr::new(&mut opt, 0., 0.1, 1, 1, 0.7, 0.9).is_err());
    let mut opt = Sgd::builder().momentum(0.6).nesterov(true).build(&store)?;
    let mut cycle = CyclicLr::new(&mut opt, 0., 0.1, 1, 1, 0.7, 0.9)?;
    let mut corrupt = serde_json::to_value(&cycle)?;
    corrupt["up"] = 0.into();
    let mut malformed: CyclicLr = serde_json::from_value(corrupt)?;
    let before = opt.state_dict()?;
    assert!(malformed.step(&mut opt).is_err());
    assert_eq!(before, opt.state_dict()?);
    opt.set_learning_rate(0.05)?;
    let before = opt.state_dict()?;
    assert!(cycle.step(&mut opt).is_err());
    assert_eq!(before, opt.state_dict()?);
    assert_eq!(cycle.epoch(), 0);
    Ok(())
}

#[test]
#[ignore = "requires pinned PyTorch"]
fn cyclic_lr_matches_pinned_python_sgd_trajectory() -> TestResult {
    let python = std::env::var("RUSTTORCH_PYTHON").unwrap_or_else(|_| "python".into());
    let output = std::process::Command::new(python)
        .arg("tests/python_reference/cyclic_lr.py")
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let expected: Vec<Vec<f64>> = serde_json::from_slice(&output.stdout)?;
    let (_, p, mut opt) = model()?;
    let mut cycle = rusttorch::optim::CyclicLr::new(&mut opt, 0.01, 0.07, 3, 2, 0.75, 0.95)?;
    assert_eq!(expected.len(), 13);
    for (i, row) in expected.iter().enumerate() {
        assert_eq!(cycle.epoch(), i as u64);
        let lr = rusttorch::optim::CyclicLr::last_learning_rates(&cycle)[0];
        let momentum = cycle.last_momentum();
        assert_eq!(lr, opt.parameter_groups()[0].learning_rate);
        let actual =
            Tensor::from_slice(&[lr, momentum, p.double_value(&[0]), p.double_value(&[1])]);
        assert!(
            actual.allclose(&Tensor::from_slice(row), 1e-12, 1e-13, false),
            "{i}: {actual:?} {row:?}"
        );
        opt.backward_step(&p.square().sum(Kind::Double))?;
        rusttorch::optim::CyclicLr::step(&mut cycle, &mut opt)?;
    }
    Ok(())
}
