use rusttorch::{
    Device, Kind, Result, Tensor,
    checkpoint::{self, CheckpointLimits, TrainingCheckpoint},
    nn::VarStore,
    optim::OptimizerState,
};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

fn variables() -> Result<(VarStore, Tensor, Tensor)> {
    let mut store = VarStore::new(Device::Cpu);
    store.set_kind(Kind::Double);
    let p = store
        .root()
        .f_var_copy("p", &Tensor::from_slice(&[0.4_f64, -0.7, 1.2]))?;
    let q = store
        .root()
        .set_group(3)
        .f_var_copy("q", &Tensor::from(0.5_f64))?;
    Ok((store, p, q))
}

fn loss(p: &Tensor, q: &Tensor, t: i32) -> Tensor {
    let direction = [0.2, 0.3, -0.1, -0.4, -0.7, 0., 0.6, 0.3][t as usize % 8];
    let g = Tensor::from_slice(&[direction, 0.01 * t as f64, (-1_f64).powi(t)]);
    let value = (p * g).sum(Kind::Double);
    if t % 3 == 0 {
        value
    } else {
        value + q * direction
    }
}

#[test]
fn adaptive_optimizers_resume_binary_checkpoints_across_sign_and_variance_changes() -> TestResult {
    for name in ["radam", "rprop"] {
        let build = |store: &VarStore| {
            if name == "radam" {
                rusttorch::optim::RAdam::builder()
                    .betas(0.8, 0.91)
                    .decoupled_weight_decay(true)
                    .weight_decay(0.02)
                    .build(store)
            } else {
                rusttorch::optim::Rprop::builder()
                    .etas(0.4, 1.3)
                    .step_sizes(0.002, 0.03)
                    .build(store)
            }
        };
        let (store, p, q) = variables()?;
        let mut opt = build(&store)?;
        opt.set_group_learning_rate(3, 0.02)?;
        for t in 0..5 {
            opt.backward_step(&loss(&p, &q, t))?;
        }
        let path =
            std::env::temp_dir().join(format!("rusttorch-{name}-{}.rtckpt", std::process::id()));
        let limits = CheckpointLimits::default();
        checkpoint::save(&path, &store, &mut opt, &5_i32, limits)?;
        let (other, a, b) = variables()?;
        let mut resumed = build(&other)?;
        let start =
            TrainingCheckpoint::<i32>::read(&path, limits)?.restore(&other, &mut resumed)?;
        std::fs::remove_file(path)?;
        assert_eq!(start, 5);
        for t in start..14 {
            opt.backward_step(&loss(&p, &q, t))?;
            resumed.backward_step(&loss(&a, &b, t))?;
            assert!(p.f_equal(&a)? && q.f_equal(&b)?);
            assert_eq!(opt.state_dict()?, resumed.state_dict()?);
        }
    }
    Ok(())
}

#[test]
fn adaptive_optimizers_reject_invalid_settings_and_cross_family_state() -> TestResult {
    use rusttorch::optim::{RAdam, Rprop};
    let (store, p, q) = variables()?;
    assert!(RAdam::builder().betas(0.2, 1.).build(&store).is_err());
    assert!(RAdam::builder().eps(f64::NAN).build(&store).is_err());
    assert!(Rprop::builder().etas(1., 1.2).build(&store).is_err());
    assert!(
        Rprop::builder()
            .etas(0.2, f64::INFINITY)
            .build(&store)
            .is_err()
    );
    assert!(Rprop::builder().step_sizes(0.5, 0.2).build(&store).is_err());
    let mut opt = Rprop::builder().build(&store)?;
    assert!(opt.set_group_weight_decay(3, 0.2).is_err());
    opt.backward_step(&loss(&p, &q, 1))?;
    let state = opt.state_dict()?;
    let mut corrupt = serde_json::to_value(&state)?;
    corrupt["groups"][0]["weight_decay"] = 0.3.into();
    let corrupt: OptimizerState = serde_json::from_value(corrupt)?;
    assert!(opt.load_state_dict(&corrupt).is_err());
    assert_eq!(state, opt.state_dict()?);
    let mut other = RAdam::builder().build(&store)?;
    assert!(other.load_state_dict(&state).is_err());
    Ok(())
}

#[test]
#[ignore = "requires pinned Python PyTorch"]
fn radam_and_rprop_trajectories_match_pinned_python() -> TestResult {
    let python = std::env::var("RUSTTORCH_PYTHON").unwrap_or_else(|_| "python".into());
    let output = std::process::Command::new(python)
        .arg("tests/python_reference/adaptive_optim.py")
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let expected: std::collections::BTreeMap<String, Vec<Vec<f64>>> =
        serde_json::from_slice(&output.stdout)?;
    for (name, steps) in expected {
        let (store, p, q) = variables()?;
        let mut opt = if name.starts_with("radam") {
            rusttorch::optim::RAdam::builder()
                .learning_rate(0.03)
                .betas(0.8, 0.91)
                .eps(1e-6)
                .weight_decay(0.02)
                .decoupled_weight_decay(name == "radamw")
                .maximize(name == "radamw")
                .build(&store)?
        } else {
            rusttorch::optim::Rprop::builder()
                .learning_rate(0.01)
                .etas(0.4, 1.3)
                .step_sizes(0.002, 0.025)
                .maximize(name == "rprop_max")
                .build(&store)?
        };
        opt.set_group_learning_rate(3, 0.017)?;
        assert_eq!(steps.len(), 16);
        for (i, expected) in steps.iter().enumerate() {
            if i == 8 {
                opt.set_learning_rate(0.005)?;
            }
            rusttorch::optim::Optimizer::try_zero_grad(&mut opt)?;
            loss(&p, &q, i as i32).f_backward()?;
            rusttorch::optim::Optimizer::try_step(&mut opt)?;
            let result = Tensor::cat(&[&p, &q.reshape([1])], 0);
            assert!(
                result.allclose(&Tensor::from_slice(expected), 1e-11, 1e-12, false),
                "{name} step {i}: {result:?} {expected:?}"
            );
            let state = rusttorch::optim::Optimizer::state_dict(&mut opt)?;
            rusttorch::optim::Optimizer::load_state_dict(&mut opt, &state)?;
        }
    }
    Ok(())
}
