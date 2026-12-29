use std::{fmt::Debug, process::Command};

use rusttorch::{
    Device, Kind, Result, Tensor,
    nn::VarStore,
    no_grad,
    optim::{Optimizer, Sgd},
};
use serde::{Serialize, de::DeserializeOwned};

struct Run {
    p: Tensor,
    q: Tensor,
    opt: Optimizer,
}

impl Run {
    fn new() -> Result<Self> {
        let mut store = VarStore::new(Device::Cpu);
        store.set_kind(Kind::Double);
        let p = store
            .root()
            .f_var_copy("p", &Tensor::from_slice(&[0.4f64]))?;
        let q = store
            .root()
            .set_group(3)
            .f_var_copy("q", &Tensor::from_slice(&[-0.2f64]))?;
        let mut opt = Sgd::builder()
            .learning_rate(0.1)
            .momentum(0.8)
            .build(&store)?;
        opt.set_group_learning_rate(3, 0.04)?;
        Ok(Self { p, q, opt })
    }

    fn update(&mut self) -> Result<()> {
        self.opt
            .backward_step(&(&self.p * 2.0 - &self.q * 3.0).f_sum(Kind::Double)?)
    }

    fn snapshot(&self) -> [f64; 4] {
        let groups = self.opt.parameter_groups();
        [
            groups[0].learning_rate,
            groups[1].learning_rate,
            self.p.double_value(&[0]),
            self.q.double_value(&[0]),
        ]
    }
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= 2e-14, "{actual:?} != {expected:?}");
    }
}

#[test]
fn constant_lr_scales_then_restores_group_rates() -> Result<()> {
    let mut opt = Run::new()?.opt;
    let mut schedule = rusttorch::optim::ConstantLr::new(&mut opt, 0.25, 2)?;
    assert_eq!(schedule.epoch(), 0);
    close(schedule.last_learning_rates(), &[0.025, 0.01]);
    rusttorch::optim::ConstantLr::step(&mut schedule, &mut opt)?;
    close(schedule.last_learning_rates(), &[0.025, 0.01]);
    opt.set_group_learning_rate(3, 0.02)?;
    schedule.step(&mut opt)?;
    close(schedule.last_learning_rates(), &[0.1, 0.08]);
    schedule.step(&mut opt)?;
    close(schedule.last_learning_rates(), &[0.1, 0.08]);
    Ok(())
}

#[test]
fn linear_lr_warms_up_and_decays_group_rates() -> Result<()> {
    let mut opt = Run::new()?.opt;
    let mut schedule = rusttorch::optim::LinearLr::new(&mut opt, 0.5, 1.0, 2)?;
    close(schedule.last_learning_rates(), &[0.05, 0.02]);
    rusttorch::optim::LinearLr::step(&mut schedule, &mut opt)?;
    close(schedule.last_learning_rates(), &[0.075, 0.03]);
    schedule.step(&mut opt)?;
    close(schedule.last_learning_rates(), &[0.1, 0.04]);
    let mut decay = rusttorch::optim::LinearLr::new(&mut opt, 0.7, 0.0, 3)?;
    for _ in 0..4 {
        decay.step(&mut opt)?;
    }
    assert_eq!(decay.epoch(), 4);
    assert_eq!(decay.last_learning_rates(), &[0., 0.]);
    Ok(())
}

#[test]
fn polynomial_lr_reaches_zero_and_preserves_later_edits() -> Result<()> {
    let mut opt = Run::new()?.opt;
    let mut schedule = rusttorch::optim::PolynomialLr::new(&opt, 2, 2.)?;
    rusttorch::optim::PolynomialLr::step(&mut schedule, &mut opt)?;
    close(schedule.last_learning_rates(), &[0.025, 0.01]);
    schedule.step(&mut opt)?;
    assert_eq!(schedule.last_learning_rates(), &[0., 0.]);
    opt.set_group_learning_rate(3, 0.01)?;
    schedule.step(&mut opt)?;
    assert_eq!(schedule.last_learning_rates(), &[0., 0.01]);
    let mut flat = rusttorch::optim::PolynomialLr::new(&opt, 1, 0.)?;
    flat.step(&mut opt)?;
    assert_eq!(flat.last_learning_rates(), &[0., 0.01]);
    Ok(())
}

#[test]
fn warm_restarts_accept_fractional_epochs_and_restart_cycles() -> Result<()> {
    let mut opt = Run::new()?.opt;
    let mut schedule = rusttorch::optim::CosineAnnealingWarmRestarts::new(&opt, 2, 2, 0.01)?;
    rusttorch::optim::CosineAnnealingWarmRestarts::step(&mut schedule, &mut opt)?;
    close(schedule.last_learning_rates(), &[0.055, 0.025]);
    rusttorch::optim::CosineAnnealingWarmRestarts::step_at(&mut schedule, &mut opt, 5.5)?;
    assert_eq!(schedule.epoch(), 5);
    schedule.step(&mut opt)?;
    assert_eq!(schedule.epoch(), 6);
    let at_six_and_a_half = schedule.last_learning_rates().to_vec();
    schedule.step_at(&mut opt, 6.)?;
    close(schedule.last_learning_rates(), &[0.1, 0.04]);
    schedule.step_at(&mut opt, 6.5)?;
    assert_eq!(schedule.last_learning_rates(), at_six_and_a_half);
    schedule.step_at(&mut opt, 1.)?;
    close(schedule.last_learning_rates(), &[0.055, 0.025]);
    Ok(())
}

fn resume<S: Serialize + DeserializeOwned + Debug + PartialEq>(
    make: impl FnOnce(&mut Optimizer) -> Result<S>,
    step: fn(&mut S, &mut Optimizer) -> Result<()>,
) -> Result<()> {
    let mut run = Run::new()?;
    let mut schedule = make(&mut run.opt)?;
    for _ in 0..11 {
        let mut copy = Run::new()?;
        no_grad(|| copy.p.f_copy_(&run.p))?;
        no_grad(|| copy.q.f_copy_(&run.q))?;
        copy.opt.load_state_dict(&run.opt.state_dict()?)?;
        let mut restored: S =
            serde_json::from_slice(&serde_json::to_vec(&schedule).unwrap()).unwrap();
        run.update()?;
        copy.update()?;
        step(&mut schedule, &mut run.opt)?;
        step(&mut restored, &mut copy.opt)?;
        assert_eq!(run.snapshot(), copy.snapshot());
        assert_eq!(run.opt.state_dict()?, copy.opt.state_dict()?);
        assert_eq!(schedule, restored);
    }
    Ok(())
}

#[test]
fn schedules_resume_at_every_boundary_with_exact_optimizer_updates() -> Result<()> {
    use rusttorch::optim::{ConstantLr, CosineAnnealingWarmRestarts, LinearLr, PolynomialLr};
    resume(ConstantLr::with_defaults, ConstantLr::step)?;
    resume(LinearLr::with_defaults, LinearLr::step)?;
    resume(|opt| PolynomialLr::new(opt, 7, 0.7), PolynomialLr::step)?;
    resume(
        |opt| {
            let mut schedule = CosineAnnealingWarmRestarts::new(opt, 2, 2, 0.01)?;
            schedule.step_at(opt, 1.25)?;
            Ok(schedule)
        },
        CosineAnnealingWarmRestarts::step,
    )
}

#[test]
fn invalid_schedules_and_group_drift_are_transactional() -> Result<()> {
    use rusttorch::optim::{ConstantLr, CosineAnnealingWarmRestarts, LinearLr, PolynomialLr};
    let mut opt = Run::new()?.opt;
    let original = opt.state_dict()?;
    for bad in [0., -0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(ConstantLr::new(&mut opt, bad, 3).is_err());
        assert!(LinearLr::new(&mut opt, bad, 0.9, 3).is_err());
    }
    assert!(LinearLr::new(&mut opt, 0.3, 1.1, 5).is_err());
    assert!(LinearLr::new(&mut opt, 0.3, 1.0, 0).is_err());
    assert!(ConstantLr::new(&mut opt, 0.3, 0).is_err());
    assert!(PolynomialLr::new(&opt, 0, 1.).is_err());
    assert!(PolynomialLr::new(&opt, 1, -0.1).is_err());
    assert!(CosineAnnealingWarmRestarts::new(&opt, 0, 1, 0.).is_err());
    assert!(CosineAnnealingWarmRestarts::new(&opt, 1, 0, 0.).is_err());
    assert!(CosineAnnealingWarmRestarts::new(&opt, 1, 1, f64::NAN).is_err());
    let mut restart = CosineAnnealingWarmRestarts::with_defaults(&opt, 3)?;
    let saved = restart.clone();
    for epoch in [-0.5, f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(restart.step_at(&mut opt, epoch).is_err());
    }
    assert_eq!(restart, saved);
    let mut overflow = CosineAnnealingWarmRestarts::new(&opt, 2, u64::MAX, 0.)?;
    assert!(overflow.step_at(&mut opt, 2.).is_err());
    assert_eq!(overflow.epoch(), 0);
    for (field, value) in [("t_0", 0), ("t_mult", 0), ("fraction", 1)] {
        let mut document = serde_json::to_value(&saved).unwrap();
        document[field] = value.into();
        let mut malformed: CosineAnnealingWarmRestarts = serde_json::from_value(document).unwrap();
        assert!(malformed.step(&mut opt).is_err());
        assert_eq!(malformed.epoch(), 0);
    }
    assert_eq!(opt.state_dict()?, original);
    let store = VarStore::new(Device::Cpu);
    let _p = store
        .root()
        .f_var_copy("p", &Tensor::from_slice(&[0.4f64]))?;
    let mut other = Sgd::builder().build(&store)?;
    let before = other.state_dict()?;
    assert!(restart.step(&mut other).is_err());
    assert_eq!(restart, saved);
    assert_eq!(other.state_dict()?, before);
    let mut schedule = ConstantLr::new(&mut opt, 0.25, 1)?;
    opt.set_group_learning_rate(3, f64::MAX)?;
    let before = opt.state_dict()?;
    assert!(schedule.step(&mut opt).is_err());
    assert_eq!(schedule.epoch(), 0);
    assert_eq!(opt.state_dict()?, before);
    Ok(())
}

fn compare<S>(
    expected: &[[f64; 4]],
    make: impl FnOnce(&mut Optimizer) -> Result<S>,
    mut step: impl FnMut(&mut S, &mut Optimizer, usize) -> Result<()>,
) -> Result<()> {
    let mut run = Run::new()?;
    let mut schedule = make(&mut run.opt)?;
    close(&run.snapshot(), &expected[0]);
    for (i, row) in expected[1..].iter().enumerate() {
        run.update()?;
        if i == 1 || i == 7 {
            run.opt.set_group_learning_rate(3, 0.015)?;
        }
        step(&mut schedule, &mut run.opt, i)?;
        close(&run.snapshot(), row);
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned CPU PyTorch environment"]
fn pinned_python_extra_scheduler_trajectories() -> Result<()> {
    use rusttorch::optim::{ConstantLr, CosineAnnealingWarmRestarts, LinearLr, PolynomialLr};
    let output = Command::new("python")
        .arg("tests/python_reference/extra_schedulers.py")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let rows: std::collections::BTreeMap<String, Vec<[f64; 4]>> =
        serde_json::from_slice(&output.stdout).unwrap();
    compare(&rows["constant"], ConstantLr::with_defaults, |s, o, _| {
        s.step(o)
    })?;
    compare(
        &rows["constant_custom"],
        |o| ConstantLr::new(o, 0.25, 3),
        |s, o, _| s.step(o),
    )?;
    compare(&rows["linear"], LinearLr::with_defaults, |s, o, _| {
        s.step(o)
    })?;
    compare(
        &rows["linear_decay"],
        |o| LinearLr::new(o, 0.75, 0.1, 6),
        |s, o, _| s.step(o),
    )?;
    compare(
        &rows["polynomial"],
        |o| PolynomialLr::with_defaults(o),
        |s, o, _| s.step(o),
    )?;
    compare(
        &rows["polynomial_custom"],
        |o| PolynomialLr::new(o, 7, 0.7),
        |s, o, _| s.step(o),
    )?;
    compare(
        &rows["restarts"],
        |o| CosineAnnealingWarmRestarts::with_defaults(o, 3),
        |s, o, _| s.step(o),
    )?;
    let new = |o: &mut Optimizer| CosineAnnealingWarmRestarts::new(o, 2, 2, 0.01);
    compare(&rows["restarts_custom"], new, |s, o, _| s.step(o))?;
    let epochs = [
        Some(0.5),
        None,
        Some(2.),
        Some(5.75),
        None,
        Some(14.),
        Some(1.25),
        None,
    ];
    compare(&rows["fractional"], new, |s, o, i| match epochs[i] {
        Some(epoch) => s.step_at(o, epoch),
        None => s.step(o),
    })
}
