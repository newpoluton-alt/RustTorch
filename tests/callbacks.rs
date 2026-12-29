#![cfg(feature = "native-runtime")]
use rusttorch::{
    Kind, Result, Tensor, UnaryOperator,
    autograd::{custom_backward, register_hook},
};
use std::sync::Arc;
#[test]
fn custom_backward_uses_saved_inputs_and_checks_shapes() -> Result<()> {
    let x = Tensor::from_slice(&[2_f64, 3.]).set_requires_grad(true);
    let value = x.f_sum(Kind::Double)?;
    let y = rusttorch::autograd::custom_backward(&x, &value, |saved, g| Ok(saved.f_mul(g)?))?;
    assert_eq!(y.double_value(&[]), 5.);
    (&y * 3.).f_backward()?;
    assert_eq!(Vec::<f64>::try_from(&x.grad())?, vec![6., 9.]);
    let invalid = custom_backward(&x, &value, |_, g| Ok(g.shallow_clone()))?;
    assert!(invalid.f_backward().is_err());
    let panics = custom_backward(&x, &value, |_, _| panic!("intentional"))?;
    assert!(panics.f_backward().is_err());
    x.f_sum(Kind::Double)?.f_backward()?;
    assert_eq!(Vec::<f64>::try_from(&x.grad())?, vec![7., 10.]);
    Ok(())
}
#[test]
fn hook_recovers_after_failure_and_releases_callbacks() -> Result<()> {
    let x = Tensor::from(2_f32).set_requires_grad(true);
    let live = Arc::new(());
    let token = live.clone();
    // SAFETY: this graph is private. All hook changes, including drop,
    // occur outside backward in this test.
    let mut handle = unsafe {
        rusttorch::autograd::register_hook(&x, move |g| {
            let _keep = &token;
            Ok(g.f_neg()?)
        })?
    };
    x.f_square()?.f_backward()?;
    assert_eq!(x.grad().double_value(&[]), -4.);
    handle.remove()?;
    handle.remove()?;
    assert_eq!(Arc::strong_count(&live), 1);
    let bad = unsafe { register_hook(&x, |g| Ok(g.f_reshape([2])?))? };
    assert!(x.f_square()?.f_backward().is_err());
    drop(bad);
    x.f_square()?.f_backward()?;
    assert_eq!(x.grad().double_value(&[]), 0.);
    assert!(unsafe { register_hook(&Tensor::from(1_i64), |g| Ok(g.shallow_clone())) }.is_err());
    Ok(())
}
#[test]
fn operators_register_call_and_unregister_through_dispatch() -> Result<()> {
    let live = Arc::new(());
    let token = live.clone();
    // SAFETY: only this test uses this name. Dispatch is synchronous,
    // with no graph capture or outstanding native consumers on drop.
    let op = unsafe {
        rusttorch::UnaryOperator::register("weighted_test", move |x| {
            let _keep = &token;
            Ok(x.f_square()?)
        })?
    };
    // SAFETY: no users are active during this duplicate registration.
    assert!(
        unsafe { UnaryOperator::register("weighted_test", |x| Ok(x.shallow_clone())) }.is_err()
    );
    let x = Tensor::from(3_f32).set_requires_grad(true);
    let y = op.call(&x)?;
    assert_eq!(y.double_value(&[]), 9.);
    y.f_backward()?;
    assert_eq!(x.grad().double_value(&[]), 6.);
    drop(y);
    drop(op);
    assert_eq!(Arc::strong_count(&live), 1);
    // SAFETY: the previous registration is gone and the only call
    // returns before the new handle drops.
    let again = unsafe { UnaryOperator::register("weighted_test", |_| panic!("contained"))? };
    assert!(again.call(&x).is_err());
    // SAFETY: rejected name, no callers.
    assert!(unsafe { UnaryOperator::register("evil::name", |_| panic!()) }.is_err());
    Ok(())
}
