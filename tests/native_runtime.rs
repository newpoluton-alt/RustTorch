#![cfg(feature = "native-runtime")]
use rusttorch::{
    Device, Kind, Result, Tensor,
    accelerator::{RngState, Stream, memory_stats},
    profiling::profile_operators,
};
#[test]
fn operator_trace_is_bounded_and_restored_on_errors_and_panic() -> Result<()> {
    let x = Tensor::from_slice(&[2_f32, 3.]);
    let (actual, trace) = rusttorch::profiling::profile_operators(1, || {
        assert!(profile_operators(2, || Ok(())).is_err());
        Ok(x.f_sin()?.f_cos()?)
    })?;
    assert_eq!(trace.events.len(), 1);
    assert_eq!(trace.events[0].name, "aten::sin");
    assert!(trace.truncated);
    assert!(actual.equal(&x.sin().cos()));
    assert!(profile_operators(0, || Ok(())).is_err());
    assert!(profile_operators(2, || Ok(x.f_view([9])?)).is_err());
    let _ = std::panic::catch_unwind(|| profile_operators::<()>(4, || panic!("cleanup")));
    let (_, trace) = profile_operators(16, || {
        std::thread::spawn(|| {
            let (_, other) =
                profile_operators(8, || Ok(Tensor::from_slice(&[0_f32]).f_exp()?)).unwrap();
            assert!(other.events.iter().any(|op| op.name == "aten::exp"));
        })
        .join()
        .unwrap();
        Ok(x.f_cos()?)
    })?;
    assert!(trace.events.iter().any(|op| op.name == "aten::cos"));
    assert!(!trace.events.iter().any(|op| op.name == "aten::exp"));
    assert!(!trace.truncated);
    Ok(())
}

#[test]
fn accelerator_operations_require_the_requested_device() -> Result<()> {
    for d in [Device::Cpu, Device::Cuda(usize::MAX)] {
        assert!(rusttorch::accelerator::Stream::new(d).is_err());
        assert!(rusttorch::accelerator::Stream::current(d).is_err());
        assert!(rusttorch::accelerator::RngState::capture(d).is_err());
        assert!(rusttorch::accelerator::memory_stats(d).is_err());
    }
    let device = match std::env::var("RUSTTORCH_REQUIRE_DEVICE").as_deref() {
        Ok("mps") => Device::Mps,
        Ok("cuda") => Device::Cuda(0),
        _ => {
            if !tch::Cuda::is_available() {
                assert!(Stream::current(Device::Cuda(0)).is_err());
                assert!(RngState::capture(Device::Cuda(0)).is_err());
            }
            if !tch::utils::has_mps() {
                assert!(Stream::new(Device::Mps).is_err());
            }
            return Ok(());
        }
    };
    let snapshot = RngState::capture(device)?;
    let first = Tensor::f_randn([128], (Kind::Float, device))?;
    let original = Stream::current(device)?;
    original.synchronize()?;
    snapshot.restore()?;
    let second = Tensor::f_randn([128], (Kind::Float, device))?;
    assert!(first.f_equal(&second)?);
    let stream = Stream::new(device)?;
    let ready = original.record_event()?;
    stream.wait_event(&ready)?;
    // SAFETY: producer event before read, synchronous completion before
    // returning, first is retained throughout. No concurrent mutation.
    let output = unsafe {
        stream.with_current(|| {
            let y = first.f_square()?;
            stream.synchronize()?;
            Ok(y)
        })?
    };
    let done = stream.record_event()?;
    original.wait_event(&done)?;
    done.synchronize()?;
    assert!(output.f_equal(&first.f_square()?)?);
    if matches!(device, Device::Cuda(_)) {
        let stats = memory_stats(device)?;
        assert!(stats.allocated > 0 && stats.reserved >= stats.allocated);
    }
    Ok(())
}
