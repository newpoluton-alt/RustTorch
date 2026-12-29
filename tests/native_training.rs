#![cfg(feature = "native-runtime")]

use rusttorch::{
    Device, DeviceSpec, Kind, Result, Tensor,
    autograd::forward_jvp,
    checkpoint::{self, CheckpointLimits, TrainingCheckpoint},
    nn::Sequential,
    optim::Adam,
    reproducibility::{CpuGenerator, CpuRngState},
};
use std::panic::{AssertUnwindSafe, catch_unwind};

// Serialize calls using the process-wide CPU stream or the single dual level.
static NATIVE_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn dropout_restart_replays_the_next_update_and_cpu_draws()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let _exclusive = NATIVE_TEST.lock().unwrap();
    let path =
        std::env::temp_dir().join(format!("rusttorch-dropout-{}.rtckpt", std::process::id()));
    let build = || {
        Sequential::builder()
            .dropout(0.3)
            .linear(32, 4)
            .build(DeviceSpec::Cpu)
    };
    let loss = |net: &Sequential, input: &Tensor| -> Result<_> {
        Ok(net.forward(input)?.f_square()?.f_mean(Kind::Float)?)
    };
    for seed in [7, 42, 91] {
        rusttorch::manual_seed(seed);
        let model = build()?;
        let mut optimizer = Adam::builder().build(model.var_store())?;
        let input = Tensor::randn([8, 32], (Kind::Float, Device::Cpu));
        optimizer.backward_step(&loss(&model, &input)?)?;
        // An odd draw leaves a cached Gaussian sample in the native generator.
        let _ = Tensor::randn([3], (Kind::Double, Device::Cpu));
        let state = CpuRngState::capture()?;
        let limits = CheckpointLimits::default();
        checkpoint::save(&path, model.var_store(), &mut optimizer, &state, limits)?;
        let expected = Tensor::randn([3], (Kind::Double, Device::Cpu));
        let expected_loss = loss(&model, &input)?;
        optimizer.backward_step(&expected_loss)?;
        let after = CpuRngState::capture()?;

        let resumed = build()?;
        let mut opt = Adam::builder().build(resumed.var_store())?;
        let saved = TrainingCheckpoint::<CpuRngState>::read(&path, limits)?;
        std::fs::remove_file(&path)?;
        saved.state().validate()?;
        saved.restore(resumed.var_store(), &mut opt)?.restore()?;
        assert!(expected.f_equal(&Tensor::randn([3], (Kind::Double, Device::Cpu)))?);
        let actual_loss = loss(&resumed, &input)?;
        assert!(expected_loss.f_equal(&actual_loss)?);
        opt.backward_step(&actual_loss)?;
        for (name, value) in model.var_store().variables() {
            assert!(value.f_equal(&resumed.var_store().variables()[&name])?);
        }
        assert_eq!(optimizer.state_dict()?, opt.state_dict()?);
        assert_eq!(after, CpuRngState::capture()?);

        let mut broken = serde_json::to_value(&after)?;
        broken["next"] = 625.into();
        let broken: CpuRngState = serde_json::from_value(broken)?;
        assert!(broken.restore().is_err());
        assert_eq!(after, CpuRngState::capture()?);
    }
    Ok(())
}

#[test]
fn private_cpu_generator_replays_two_native_draws_and_rejects_bad_state()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let (state, first, second) = {
        let mut generator = CpuGenerator::new(243)?;
        let _ = generator.normal(&[5])?;
        let saved = generator.state_dict();
        (saved, generator.uniform(&[2, 4])?, generator.normal(&[7])?)
    };
    let mut resumed = CpuGenerator::from_state(state.clone())?;
    let mut bad = serde_json::to_value(&state)?;
    bad["words"] = serde_json::json!([0]);
    assert!(
        resumed
            .load_state_dict(serde_json::from_value(bad)?)
            .is_err()
    );
    assert!(resumed.normal(&[-1]).is_err());
    assert_eq!(resumed.state_dict(), state);
    assert!(first.f_equal(&resumed.uniform(&[2, 4])?)?);
    assert!(second.f_equal(&resumed.normal(&[7])?)?);
    let concurrent = std::thread::spawn(move || {
        let mut other = CpuGenerator::from_state(state).unwrap();
        other.uniform(&[2, 4]).unwrap()
    });
    assert!(first.f_equal(&concurrent.join().unwrap())?);
    Ok(())
}

#[test]
fn private_generator_resumes_across_engine_boundaries() -> Result<()> {
    let expected = CpuGenerator::new(u64::MAX)?.uniform(&[1250])?;
    for split in [0, 1, 623, 624, 625, 1248] {
        let mut generator = CpuGenerator::new(u64::MAX)?;
        let prefix = generator.uniform(&[split])?;
        let mut restored = CpuGenerator::from_state(generator.state_dict())?;
        let suffix = restored.uniform(&[1250 - split])?;
        assert!(expected.f_equal(&Tensor::f_cat(&[prefix, suffix], 0)?)?);
    }
    Ok(())
}

#[test]
fn private_seeds_and_clones_keep_independent_positions() -> Result<()> {
    use rusttorch::reproducibility::CpuGenerator;

    let mut generator = CpuGenerator::new(1)?;
    let _ = generator.normal(&[5])?;
    let mut copy = rusttorch::reproducibility::CpuGenerator::clone(&generator);
    assert_eq!(
        rusttorch::reproducibility::CpuGenerator::device(&copy),
        Device::Cpu
    );
    let expected = generator.normal(&[5])?;
    let seed = rusttorch::reproducibility::CpuGenerator::seed(&mut generator)?;
    assert_eq!(
        rusttorch::reproducibility::CpuGenerator::initial_seed(&generator),
        seed
    );
    assert!(expected.f_equal(&copy.normal(&[5])?)?);
    let fresh = generator.normal(&[7])?;
    assert!(fresh.f_equal(
        &rusttorch::reproducibility::CpuGenerator::manual_seed(&mut copy, seed)?.normal(&[7])?
    )?);
    assert_eq!(generator.state_dict(), copy.state_dict());
    Ok(())
}

#[test]
fn forward_mode_scopes_tangents_and_recovers_after_errors_and_unwind() -> Result<()> {
    let _exclusive = NATIVE_TEST.lock().unwrap();
    let x = Tensor::arange(6, (Kind::Double, Device::Cpu))
        .reshape([2, 3])
        .transpose(0, 1);
    let dx = x.f_add_scalar(3.)?;
    let run = || forward_jvp(|t| Ok(t.f_square()?), &x, &dx);
    let (y, dy) = run()?;
    assert!(y.f_equal(&x.f_square()?)?);
    assert!(dy.f_equal(&x.f_mul(&dx)?.f_mul_scalar(2.)?)?);
    let (_, zero) = forward_jvp(|_| Ok(x.f_ones_like()?), &x, &dx)?;
    assert!(zero.f_equal(&x.f_zeros_like()?)?);
    assert!(forward_jvp(|t| Ok(t.shallow_clone()), &x, &dx.transpose(0, 1)).is_err());
    let mut retained = None;
    let panic = catch_unwind(AssertUnwindSafe(|| {
        let _ = forward_jvp(
            |t| {
                retained = Some(t.shallow_clone());
                panic!("intentional");
            },
            &x,
            &dx,
        );
    }));
    assert!(panic.is_err());
    let (_, tangent) = forward_jvp(
        |t| {
            assert!(run().is_err());
            assert!(
                std::thread::spawn(|| {
                    let input = Tensor::from(2_f32);
                    forward_jvp(|a| Ok(a.f_square()?), &input, &input).is_err()
                })
                .join()
                .unwrap()
            );
            Ok(t.f_add(&retained.take().unwrap())?)
        },
        &x,
        &dx,
    )?;
    assert!(tangent.f_equal(&dx)?);
    Ok(())
}

#[test]
fn forward_mode_composes_with_reverse_and_checks_each_direction() -> Result<()> {
    use rusttorch::autograd::{GradOptions, forward_jvp_many, grad};
    let _exclusive = NATIVE_TEST.lock().unwrap();
    let x = Tensor::from_slice(&[2_f64, -3.]).set_requires_grad(true);
    let dx = Tensor::from_slice(&[0.5_f64, 2.]);
    let y = Tensor::from(4_f64);
    assert!(forward_jvp_many(|_| unreachable!(), &[], &[]).is_err());
    assert!(forward_jvp_many(|_| unreachable!(), &[&x, &y], &[&dx]).is_err());
    assert!(forward_jvp_many(|_| unreachable!(), &[&x, &y], &[&dx, &dx]).is_err());
    assert!(forward_jvp_many(|_| Ok(vec![]), &[&x], &[&dx]).is_err());
    let (_, derivatives) = forward_jvp_many(
        |inputs| Ok(vec![inputs[0].f_mul(&inputs[1])?, Tensor::from(1_f64)]),
        &[&x, &y],
        &[&dx, &Tensor::from(1_f64)],
    )?;
    assert!(derivatives[0].f_equal(&Tensor::from_slice(&[4_f64, 5.]))?);
    assert_eq!(derivatives[1].double_value(&[]), 0.);

    let cube = |t: &Tensor| -> Result<_> { Ok(t.f_pow_tensor_scalar(3)?.f_sum(Kind::Double)?) };
    let (_, directional) = forward_jvp(cube, &x, &dx)?;
    let reverse_over_forward = grad(&directional, &[&x], GradOptions::default())?;
    let (_, forward_over_reverse) = forward_jvp(
        |dual| {
            Ok(grad(
                &cube(dual)?,
                &[dual],
                GradOptions {
                    create_graph: true,
                    ..Default::default()
                },
            )?
            .remove(0))
        },
        &x,
        &dx,
    )?;
    assert!(forward_over_reverse.f_equal(&Tensor::from_slice(&[6_f64, -36.]))?);
    assert!(forward_over_reverse.f_equal(&reverse_over_forward[0])?);
    assert!(!x.grad().defined());
    Ok(())
}

#[test]
#[ignore = "requires the pinned CPU PyTorch environment and exclusive RNG access"]
fn native_generator_dropout_and_dual_match_pinned_python()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let _exclusive = NATIVE_TEST.lock().unwrap();
    let output = std::process::Command::new("python")
        .arg("tests/python_reference/native_training.py")
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let expected: std::collections::BTreeMap<String, Vec<f64>> =
        serde_json::from_slice(&output.stdout)?;
    let mut generator = rusttorch::reproducibility::CpuGenerator::new(243)?;
    let _ = generator.normal(&[5])?;
    let saved = rusttorch::reproducibility::CpuGenerator::state_dict(&generator);
    let uniform = generator.uniform(&[2, 4])?;
    let normal = generator.normal(&[7])?;
    rusttorch::reproducibility::CpuGenerator::load_state_dict(&mut generator, saved)?;
    assert!(uniform.f_equal(&generator.uniform(&[2, 4])?)?);
    assert!(normal.f_equal(&generator.normal(&[7])?)?);

    rusttorch::manual_seed(42);
    let _ = Tensor::randn([5], (Kind::Float, Device::Cpu));
    let state = rusttorch::reproducibility::CpuRngState::capture()?;
    let ones = Tensor::ones([64], (Kind::Float, Device::Cpu));
    let dropout = rusttorch::nn::functional::dropout(&ones, 0.3, true)?;
    rusttorch::reproducibility::CpuRngState::restore(&state)?;
    assert!(dropout.f_equal(&rusttorch::nn::functional::dropout(&ones, 0.3, true)?)?);

    let x = Tensor::arange(6, (Kind::Double, Device::Cpu))
        .reshape([2, 3])
        .transpose(0, 1);
    let (value, tangent) =
        rusttorch::autograd::forward_jvp(|dual| Ok(dual.f_square()?), &x, &x.f_add_scalar(3.)?)?;
    let y = Tensor::from(4_f64).set_requires_grad(true);
    let tracked = x.f_set_requires_grad(true)?;
    let (outputs, directions) = rusttorch::autograd::forward_jvp_many(
        |inputs| {
            let z = inputs[0].f_mul(&inputs[1])?;
            let loss = z.f_square()?.f_sum(Kind::Double)?;
            Ok(vec![z, loss])
        },
        &[&tracked, &y],
        &[&tracked.f_add_scalar(3.)?, &Tensor::from(0.5_f64)],
    )?;
    let gradients = rusttorch::autograd::vjp_many(
        &[&outputs[0], &outputs[1]],
        &[&tracked, &y],
        &[&tracked.f_ones_like()?, &Tensor::from(0.5_f64)],
        Default::default(),
    )?;
    for (name, tensor) in [
        ("uniform", uniform),
        ("normal", normal),
        ("dropout", dropout),
        ("value", value),
        ("tangent", tangent),
        ("direction_z", directions[0].shallow_clone()),
        ("direction_loss", directions[1].shallow_clone()),
        ("gradient_x", gradients[0].shallow_clone()),
        ("gradient_y", gradients[1].shallow_clone()),
    ] {
        assert_eq!(
            Vec::<f64>::try_from(tensor.f_to_kind(Kind::Double)?.f_reshape([-1])?)?,
            expected[name],
            "{name}"
        );
    }
    Ok(())
}
