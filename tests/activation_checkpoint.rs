use rusttorch::{Kind, Result, Tensor, autograd::activation_checkpoint, no_grad};
use std::{cell::Cell, process::Command};

#[test]
fn checkpoint_discards_the_forward_graph_and_replays_once() -> Result<()> {
    let calls = Cell::new(0);
    let mut x = Tensor::from_slice(&[0.3f64, -0.2]).f_set_requires_grad(true)?;
    let weight = Tensor::from(2_f64).f_set_requires_grad(true)?;
    x.f_square()?.f_sum(Kind::Double)?.f_backward()?;
    let (outputs, saved) = rusttorch::autograd::activation_checkpoint(
        |a| {
            let hidden = a[0].f_mul(&a[1])?.f_repeat([32, 1])?;
            assert_eq!(hidden.requires_grad(), calls.get() == 1);
            calls.set(calls.get() + 1);
            Ok(vec![hidden.f_square()?.f_mean(Kind::Double)?])
        },
        &[&x, &weight],
    )?;
    assert_eq!(calls.get(), 1);
    assert_eq!(saved.saved_input_elements(), 3);
    assert!(!outputs[0].requires_grad());
    assert!((outputs[0].double_value(&[]) - 0.26).abs() < 1e-14);
    drop(outputs);
    no_grad(|| x.f_fill_(99.0)).map(drop)?;
    let grads = no_grad(|| saved.backward(&[&Tensor::from(1_f64)]))?;
    assert_eq!(calls.get(), 2);
    assert!(grads[0].f_allclose(&Tensor::from_slice(&[1.2_f64, -0.8]), 1e-14, 1e-14, false)?);
    assert!((grads[1].double_value(&[]) - 0.26).abs() < 1e-14);
    assert_eq!(Vec::<f64>::try_from(&x.grad())?, [0.6, -0.4]);
    assert!(!weight.grad().defined());
    Ok(())
}

#[test]
fn checkpoint_rejects_bad_seeds_mutation_and_inconsistent_replay() -> Result<()> {
    let x = Tensor::from_slice(&[1_f64, 2.]);
    let calls = Cell::new(0);
    let identity = |a: &[Tensor]| {
        calls.set(calls.get() + 1);
        Ok(vec![a[0].shallow_clone()])
    };
    assert!(activation_checkpoint(identity, &[]).is_err());
    assert!(activation_checkpoint(identity, &[&Tensor::from(1i64)]).is_err());
    assert!(activation_checkpoint(|_| Ok(vec![]), &[&x]).is_err());
    let (_, saved) = activation_checkpoint(identity, &[&x])?;
    assert!(saved.backward(&[]).is_err());
    let (_, saved) = activation_checkpoint(identity, &[&x])?;
    assert!(saved.backward(&[&Tensor::from(1f64)]).is_err());
    let (_, saved) = activation_checkpoint(identity, &[&x])?;
    assert!(saved.backward(&[&x.to_kind(Kind::Float)]).is_err());
    assert_eq!(calls.get(), 3);
    assert!(
        activation_checkpoint(
            |a| {
                let _ = a[0].shallow_clone().f_fill_(4.)?;
                Ok(vec![a[0].shallow_clone()])
            },
            &[&x]
        )
        .is_err()
    );
    assert_eq!(Vec::<f64>::try_from(&x)?, [1., 2.]);
    let (_, changed) = activation_checkpoint(
        |a| {
            if a[0].requires_grad() {
                Ok(vec![a[0].f_sum(Kind::Double)?])
            } else {
                Ok(vec![a[0].shallow_clone()])
            }
        },
        &[&x],
    )?;
    assert!(changed.backward(&[&x]).is_err());
    let (mut output, saved) = activation_checkpoint(identity, &[&x])?;
    let _ = output[0].f_fill_(5.)?;
    let grads = saved.backward(&[&x])?;
    assert_eq!(Vec::<f64>::try_from(&grads[0])?, [1., 2.]);
    Ok(())
}

#[test]
#[ignore = "requires pinned CPU PyTorch"]
fn checkpoint_values_and_gradients_match_pinned_python() -> Result<()> {
    let out = Command::new("python")
        .arg("tests/python_reference/activation_checkpoint.py")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let expected: [Vec<f64>; 4] = serde_json::from_slice(&out.stdout).unwrap();
    let x = Tensor::from_slice(&[0.2f64, 0.7, -0.5, 0.1])
        .reshape([2, 2])
        .transpose(0, 1);
    let w = Tensor::from_slice(&[0.1f64, 0.4, -0.3, 0.5, 0.2, 0.6]).reshape([2, 3]);
    let (outputs, saved) = rusttorch::autograd::activation_checkpoint(
        |a| {
            let hidden = a[0].f_matmul(&a[1])?.f_tanh()?;
            Ok(vec![
                hidden.f_sin()?,
                hidden.f_square()?.f_sum(Kind::Double)?,
            ])
        },
        &[&x, &w],
    )?;
    let u = Tensor::from_slice(&[1f64, -2., 3., -0.5, 0.25, 0.1]).reshape([2, 3]);
    let grads = saved.backward(&[&u, &Tensor::from(0.7f64)])?;
    for (actual, values) in outputs.iter().chain(&grads).zip(expected) {
        rusttorch::testing::assert_close(
            &actual.f_reshape([-1])?,
            &Tensor::from_slice(&values),
            rusttorch::testing::CloseOptions {
                atol: 1e-12,
                rtol: 1e-12,
                ..Default::default()
            },
        )?;
    }
    Ok(())
}
