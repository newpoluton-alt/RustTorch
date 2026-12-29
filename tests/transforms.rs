use rusttorch::{Kind, Result, Tensor, autograd::GradOptions};

fn objective(x: &Tensor) -> Result<Tensor> {
    Ok(x.f_pow_tensor_scalar(3)?
        .f_sum(Kind::Double)?
        .f_add(&x.f_sum(Kind::Double)?.f_square()?)?)
}
fn mixed(x: &[Tensor]) -> Result<Tensor> {
    Ok(x[0].f_square()?.f_mul(&x[1])?.f_sum(Kind::Double)?)
}
fn outputs(x: &[Tensor]) -> Result<Vec<Tensor>> {
    Ok(vec![
        x[0].f_mul(&x[1])?,
        x[0].f_sum(Kind::Double)?,
        Tensor::from(1_f64),
    ])
}

#[test]
fn blocks_track_cross_derivatives_empty_axes_and_disconnected_inputs() -> Result<()> {
    let x = Tensor::from_slice(&[1_f64, 2.]).set_requires_grad(true);
    let y = Tensor::from(3_f64).set_requires_grad(true);
    let unused = rusttorch::autograd::grad_allow_unused(
        &x.f_sum(Kind::Double)?,
        &[&x, &y],
        GradOptions::default(),
    )?;
    assert!(unused[0].is_some() && unused[1].is_none());
    let j = rusttorch::autograd::jacobian_many(outputs, &[&x, &y], false)?;
    assert_eq!(j[0][0].size(), [2, 2]);
    assert!(j[0][1].f_equal(&x)?);
    assert_eq!(j[1][1].double_value(&[]), 0.);
    assert!(j[2][0].f_equal(&x.zeros_like())?);
    let h = rusttorch::autograd::hessian_many(mixed, &[&x, &y], true)?;
    assert!(h[0][1].f_equal(&x.f_mul_scalar(2.)?)?);
    assert!(h[1][0].f_equal(&h[0][1])?);
    assert_eq!(h[1][1].double_value(&[]), 0.);
    assert_eq!(h[0][0].double_value(&[1, 1]), 6.);
    let third =
        rusttorch::autograd::grad(&h[0][0].f_sum(Kind::Double)?, &[&y], GradOptions::default())?;
    assert_eq!(third[0].double_value(&[]), 4.);
    let duplicate = rusttorch::autograd::jacobian_many(
        |args| Ok(vec![args[0].f_sub(&args[1])?]),
        &[&x, &x],
        true,
    )?;
    assert_eq!(duplicate[0][0].double_value(&[0, 0]), 1.);
    assert_eq!(duplicate[0][1].double_value(&[0, 0]), -1.);
    let empty = x.narrow(0, 0, 0);
    let j = rusttorch::autograd::jacobian_many(outputs, &[&empty, &y], false)?;
    assert_eq!(j[0][0].size(), [0, 0]);
    assert_eq!(j[1][0].size(), [0]);
    assert!(!x.grad().defined() && !y.grad().defined());
    assert!(rusttorch::autograd::jacobian_many(|_| unreachable!(), &[], false).is_err());
    assert!(rusttorch::autograd::jacobian_many(|_| Ok(vec![]), &[&x], false).is_err());
    assert!(
        rusttorch::autograd::hessian_many(|xs| Ok(xs[0].shallow_clone()), &[&x], false).is_err()
    );
    Ok(())
}

#[test]
fn products_preserve_higher_derivatives_without_materializing_the_hessian() -> Result<()> {
    let x = Tensor::from_slice(&[1_f64, 2.]).set_requires_grad(true);
    let v = Tensor::from_slice(&[2_f64, -1.]);
    let (a, hv) = rusttorch::autograd::hvp(objective, &x, &v, true)?;
    let (b, vh) = rusttorch::autograd::vhp(objective, &x, &v, false)?;
    assert_eq!(a.double_value(&[]), 18.);
    assert!(a.f_equal(&b)? && hv.f_equal(&vh)?);
    assert!(!b.requires_grad() && !vh.requires_grad());
    assert!(hv.f_equal(&Tensor::from_slice(&[14_f64, -10.]))?);
    let third = rusttorch::autograd::grad(&hv.f_sum(Kind::Double)?, &[&x], GradOptions::default())?;
    assert!(third[0].f_equal(&v.f_mul_scalar(6.)?)?);
    let (_, zero) = rusttorch::autograd::hvp(|_| Ok(Tensor::from(5_f64)), &x, &v, false)?;
    assert!(zero.f_equal(&x.zeros_like())?);
    let (_, zero) = rusttorch::autograd::vhp(|t| Ok(t.f_sum(Kind::Double)?), &x, &v, false)?;
    assert!(zero.f_equal(&x.zeros_like())?);
    assert!(rusttorch::autograd::hvp(objective, &x, &v.narrow(0, 0, 1), false).is_err());
    Ok(())
}

#[test]
#[cfg(feature = "native-runtime")]
fn native_vmap_tracks_gradients_shared_arguments_and_nesting() -> Result<()> {
    let x = Tensor::arange(12, (Kind::Double, rusttorch::Device::Cpu))
        .view([3, 4])
        .set_requires_grad(true);
    let weights = Tensor::from_slice(&[1_f64, 2., -1.]).set_requires_grad(true);
    let mut calls = 0;
    let result = rusttorch::autograd::vmap(
        |args| {
            calls += 1;
            assert_eq!(args[0].size(), [3]);
            Ok(vec![
                args[0].f_dot(&args[1])?,
                args[0].f_square()?,
                args[1].shallow_clone(),
            ])
        },
        &[(&x, Some(-1)), (&weights, None)],
        &[0, 1, -1],
    )?;
    assert_eq!(calls, 1);
    assert!(result[0].f_equal(&weights.f_matmul(&x)?)?);
    assert!(result[1].f_equal(&x.f_square()?)?);
    assert_eq!(result[2].size(), [3, 4]);
    result[0].f_sum(Kind::Double)?.f_backward()?;
    assert!(
        weights
            .grad()
            .f_equal(&x.sum_dim_intlist([1].as_slice(), false, Kind::Double))?
    );
    assert!(x.grad().f_equal(&result[2])?);
    let nested = rusttorch::autograd::vmap(
        |args| {
            rusttorch::autograd::vmap(
                |items| Ok(vec![items[0].f_square()?]),
                &[(&args[0], Some(0))],
                &[0],
            )
        },
        &[(&x, Some(0))],
        &[0],
    )?;
    assert!(nested[0].f_equal(&x.square())?);
    Ok(())
}

#[test]
#[cfg(feature = "native-runtime")]
fn native_vmap_restores_dispatch_after_failures() -> Result<()> {
    use rusttorch::autograd::vmap;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let x = Tensor::from_slice(&[1_f32, 2.]);
    let args = [(&x, Some(0))];
    assert!(vmap(|_| unreachable!(), &[(&x, None)], &[0]).is_err());
    assert!(vmap(|_| unreachable!(), &[(&x, Some(1))], &[0]).is_err());
    assert!(
        vmap(
            |_| unreachable!(),
            &[(&x, Some(0)), (&x.narrow(0, 0, 1), Some(0))],
            &[0]
        )
        .is_err()
    );
    assert!(vmap(|_| Ok(vec![]), &args, &[0]).is_err());
    assert!(vmap(|xs| Ok(vec![xs[0].shallow_clone()]), &args, &[1]).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| vmap(|_| panic!("unwind"), &args, &[0]))).is_err());
    let out = vmap(|xs| Ok(vec![xs[0].f_add_scalar(3.)?]), &args, &[0])?;
    assert!(out[0].f_equal(&x.f_add_scalar(3.)?)?);
    Ok(())
}

#[test]
#[cfg(feature = "native-runtime")]
fn nesting_limit_rejects_before_dispatch_and_restores_the_thread() -> Result<()> {
    fn nest(x: &Tensor, remaining: usize) -> Result<Vec<Tensor>> {
        rusttorch::autograd::vmap(
            |args| {
                if remaining == 1 {
                    Ok(vec![args[0].shallow_clone()])
                } else {
                    nest(x, remaining - 1)
                }
            },
            &[(x, Some(0))],
            &[0],
        )
    }
    let one = Tensor::from_slice(&[1_f32]);
    assert!(nest(&one, 64).is_err());
    assert!(nest(&one, 1)?[0].f_equal(&one)?);
    Ok(())
}

#[test]
#[cfg(feature = "native-runtime")]
#[ignore = "requires pinned Python PyTorch"]
fn batched_and_block_derivatives_match_pinned_python()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let py = std::process::Command::new("python")
        .arg("tests/python_reference/transforms.py")
        .output()?;
    assert!(
        py.status.success(),
        "{}",
        String::from_utf8_lossy(&py.stderr)
    );
    let mut reference: std::collections::BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&py.stdout)?;
    let mut compare = |key: &str, t: &Tensor| {
        let expected = reference.remove(key).unwrap();
        assert_eq!(serde_json::json!(t.size()), expected["shape"], "{key}");
        let data = Vec::<f64>::try_from(t.reshape([-1])).unwrap();
        assert_eq!(serde_json::json!(data), expected["values"], "{key}");
    };
    let x = Tensor::from_slice(&[1_f64, 2.]).set_requires_grad(true);
    let y = Tensor::from(3_f64);
    let v = Tensor::from_slice(&[2_f64, -1.]);
    compare(
        "hvp",
        &rusttorch::autograd::hvp(objective, &x, &v, false)?.1,
    );
    compare(
        "vhp",
        &rusttorch::autograd::vhp(objective, &x, &v, false)?.1,
    );
    let j = rusttorch::autograd::jacobian_many(outputs, &[&x, &y], false)?;
    let h = rusttorch::autograd::hessian_many(mixed, &[&x, &y], false)?;
    for (name, blocks) in [("j", j), ("h", h)] {
        for (i, row) in blocks.iter().enumerate() {
            for (k, t) in row.iter().enumerate() {
                compare(&format!("{name}{i}{k}"), t);
            }
        }
    }
    let x = Tensor::arange(12, (Kind::Double, rusttorch::Device::Cpu))
        .view([3, 4])
        .set_requires_grad(true);
    let w = Tensor::from_slice(&[1_f64, 2., -1.]).set_requires_grad(true);
    let out = rusttorch::autograd::vmap(
        |args| {
            Ok(vec![
                args[0].f_dot(&args[1])?,
                args[0].f_square()?,
                args[1].shallow_clone(),
            ])
        },
        &[(&x, Some(-1)), (&w, None)],
        &[0, 1, 0],
    )?;
    for (key, t) in ["scores", "squares", "constant"].into_iter().zip(&out) {
        compare(key, t);
    }
    out[0].f_sum(Kind::Double)?.f_backward()?;
    compare("dx", &x.grad());
    compare("dw", &w.grad());
    let nested = rusttorch::autograd::vmap(
        |args| {
            rusttorch::autograd::vmap(
                |items| Ok(vec![items[0].f_square()?]),
                &[(&args[0], Some(0))],
                &[0],
            )
        },
        &[(&x, Some(0))],
        &[0],
    )?;
    compare("nested", &nested[0]);
    assert!(reference.is_empty());
    Ok(())
}
