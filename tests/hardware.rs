//! Strict device qualification. Unlike opportunistic hardware probes, this
//! entry point fails on any unavailable requested backend.
use rusttorch::{
    Device, DeviceSpec, Kind, Result, Tensor, amp::autocast_for, nn::Sequential, optim::Adam,
    resolve_device,
};

#[test]
fn required_backend_trains_without_fallback() -> Result<()> {
    let name = std::env::var("RUSTTORCH_REQUIRE_DEVICE").unwrap_or_else(|_| "cpu".into());
    let (spec, device) = match name.as_str() {
        "cpu" => (DeviceSpec::Cpu, Device::Cpu),
        "cuda" => (DeviceSpec::Cuda(0), Device::Cuda(0)),
        "mps" => (DeviceSpec::Mps, Device::Mps),
        _ => panic!("unknown required backend {name}"),
    };
    assert_eq!(resolve_device(spec)?, device);
    let mut input = Tensor::from_slice(&[0.5_f32, 1., -2., 3., 1., -1., 2., 0.]).reshape([4, 2]);
    if name == "cuda" {
        input = input.f_pin_memory(device)?;
        assert!(input.f_is_pinned(device)?);
        let x = Tensor::f_ones([8, 8], (Kind::Float, device))?;
        let half = autocast_for(device, true, || Ok(x.f_matmul(&x)?))?;
        assert_eq!((half.device(), half.kind()), (device, Kind::Half));
        assert_eq!(half.f_double_value(&[0, 0])?, 8.);
    }
    let input = input.f_to_device(device)?.f_set_requires_grad(true)?;
    let model = Sequential::builder().linear(2, 1).build(spec)?;
    let mut optimizer = Adam::builder().build(model.var_store())?;
    let prediction = model.forward(&input)?;
    assert_eq!(prediction.device(), device);
    let loss = prediction.f_square()?.f_mean(Kind::Float)?;
    loss.f_backward()?;
    assert_eq!(input.grad().device(), device);
    for (_, value) in model.var_store().variables() {
        assert_eq!(value.device(), device);
        assert!(value.grad().defined());
        assert_eq!(value.grad().device(), device);
    }
    optimizer.try_step()?;
    let updated = model.forward(&input)?;
    assert_eq!(updated.device(), device);
    assert!(updated.f_isfinite()?.f_all()?.f_int64_value(&[])? != 0);
    assert!(!updated.f_equal(&prediction)?);
    println!("RustTorch training and device placement passed on {device:?}");
    Ok(())
}
