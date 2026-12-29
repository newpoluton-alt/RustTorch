use rusttorch::{
    Device, Kind, Result, RustTorchError, Tensor,
    deployment::{TracedModel, trace_function},
};

#[test]
fn function_trace_replays_new_inputs_and_reloads_fixed_guards() -> Result<()> {
    let sample = Tensor::from_slice(&[1_f32, 2., 3., 4.]).reshape([2, 2]);
    // Distinct argument positions may use the very same example. A trace
    // keyed only by Tensor identity would incorrectly bind the second twice.
    let mut calls = 0;
    let traced = rusttorch::deployment::trace_function(
        &[sample.shallow_clone(), sample.shallow_clone()],
        |args| {
            calls += 1;
            Ok(args[0].f_sin()?.f_add(&args[1].f_square()?)?)
        },
    )?;
    assert_eq!(calls, 1);
    let a = Tensor::from_slice(&[2_f32, -1., 3., 0.])
        .reshape([2, 2])
        .set_requires_grad(true);
    let b = Tensor::from_slice(&[4_f32, 0., 1., -2.])
        .reshape([2, 2])
        .set_requires_grad(true);
    let actual = traced.run(&[a.shallow_clone(), b.shallow_clone()])?;
    assert!(actual[0].allclose(&(a.sin() + b.square()), 1e-6, 1e-6, false));
    actual[0].sum(Kind::Float).f_backward()?;
    assert!(a.grad().allclose(&a.cos(), 1e-6, 1e-6, false));
    assert!(b.grad().equal(&(&b * 2.)));
    let path = std::env::temp_dir().join(format!("rusttorch-capture-{}.pt", std::process::id()));
    traced.save(&path)?;
    let loaded = TracedModel::load(&path, Device::Cpu)?;
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_file(path.with_extension("pt.guards.json")).unwrap();
    assert!(loaded.run(&[a.shallow_clone(), b.shallow_clone()])?[0].equal(&actual[0]));
    for model in [&traced, &loaded] {
        assert!(model.run(&[a.shallow_clone()]).is_err());
        for bad in [
            Tensor::new(),
            sample.to_kind(Kind::Double),
            sample.view([1, 4]),
            sample.flatten(0, -1),
            sample.f_to_sparse_sparse_dim(2)?,
        ] {
            assert!(model.run(&[a.shallow_clone(), bad]).is_err());
        }
    }
    Ok(())
}

#[test]
fn function_trace_recovers_after_errors_mutation_panics_and_disconnected_results() -> Result<()> {
    let x = Tensor::from_slice(&[1_f64, -2.]);
    let samples = std::slice::from_ref(&x);
    assert!(trace_function(&[], |_| unreachable!()).is_err());
    assert!(trace_function(&[Tensor::new()], |_| unreachable!()).is_err());
    assert!(trace_function(&[x.to_kind(Kind::Half)], |_| unreachable!()).is_err());
    let result = trace_function(samples, |_| {
        Err(RustTorchError::GraphValidation("probe failure".to_owned()))
    });
    assert!(result.unwrap_err().to_string().contains("probe failure"));
    assert!(trace_function(samples, |_| panic!("probe panic")).is_err());
    assert!(trace_function(samples, |_| Ok(Tensor::new())).is_err());
    assert!(trace_function(samples, |_| Ok(Tensor::from(42_f64))).is_err());
    assert!(
        trace_function(samples, |args| {
            let mut alias = args[0].shallow_clone();
            Ok(alias.f_fill_(99.)?)
        })
        .is_err()
    );
    assert_eq!(Vec::<f64>::try_from(&x)?, [1., -2.]);
    let good = trace_function(samples, |args| Ok(args[0].f_square()?))?;
    assert_eq!(Vec::<f64>::try_from(&good.run(samples)?[0])?, [1., 4.]);
    Ok(())
}

#[test]
fn function_trace_accepts_integer_and_boolean_arguments_and_checks_storage_budget() -> Result<()> {
    let mask = Tensor::from_slice(&[true, false]);
    let ids = Tensor::from_slice(&[2_i64, 1]);
    let traced = trace_function(&[ids, mask], |args| {
        Ok(args[0].f_where_self(&args[1], &args[0].f_neg()?)?)
    })?;
    let out = traced.run(&[
        Tensor::from_slice(&[3_i64, 8]),
        Tensor::from_slice(&[false, true]),
    ])?;
    assert_eq!(Vec::<i64>::try_from(&out[0])?, [-3, 8]);
    let oversized = Tensor::from(1_f32).expand([100_000_000], false);
    assert!(trace_function(&[oversized], |_| unreachable!()).is_err());
    Ok(())
}

#[test]
#[ignore = "requires the locked Python/PyTorch environment"]
fn captured_function_matches_pinned_python() -> Result<()> {
    let example = Tensor::from_slice(&[1_f32, 2., 3., 4.]).view([2, 2]);
    let traced = rusttorch::deployment::trace_function(&[example], |args| {
        Ok(args[0].f_cos()?.f_add(&args[0].f_square()?)?)
    })?;
    let dir = std::env::temp_dir().join(format!("rusttorch-python-capture-{}", std::process::id()));
    std::fs::create_dir(&dir).expect("create isolated trace directory");
    let path = dir.join("function.pt");
    traced.save(&path)?;
    // Public torch.jit.trace and torch.jit.load, torch/jit/_trace.py and
    // torch/jit/_serialization.py, pinned v2.13.0 cf30153.
    let reference = r#"
import sys
import torch

assert torch.__version__.split('+')[0] == '2.13.0'
assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
rust = torch.jit.load(sys.argv[1])
python = torch.jit.trace(lambda x: x.cos() + x.square(), torch.ones(2, 2))
for values in [[[3., -2.], [1., 0.]], [[-4., .25], [.75, 9.]]]:
    x = torch.tensor(values, requires_grad=True)
    actual = rust(x)
    expected = python(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0],
                               torch.autograd.grad(expected.sum(), x)[0])
"#;
    let python = std::env::var("RUSTTORCH_PYTHON").unwrap_or_else(|_| "python3".into());
    let status = std::process::Command::new(python)
        .args(["-c", reference])
        .arg(path)
        .status()
        .unwrap();
    std::fs::remove_dir_all(dir).expect("clean up trace");
    assert!(status.success());
    Ok(())
}
