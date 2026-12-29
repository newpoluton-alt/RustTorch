//! Additional source-level witnesses, separate from the paired device matrix.
use rusttorch::{Device, Kind, Result, Tensor};

#[test]
fn sampling_preserves_shape_and_pathwise_gradient_boundary() -> Result<()> {
    let parameters = Tensor::from_slice(&[0.25_f32, 0.75]).set_requires_grad(true);
    let normal = rusttorch::distributions::Normal::new(&parameters, &Tensor::from(1_f32))?;
    let detached = rusttorch::distributions::Normal::sample(&normal, &[3])?;
    let trainable = rusttorch::distributions::Normal::rsample(&normal, &[3])?;
    assert_eq!(detached.size(), [3, 2]);
    assert!(!detached.requires_grad());
    trainable.sum(Kind::Float).f_backward()?;
    assert_eq!(Vec::<f32>::try_from(parameters.grad())?, [3., 3.]);

    let events = rusttorch::distributions::Bernoulli::from_probs(&parameters)?;
    let binary = rusttorch::distributions::Bernoulli::sample(&events, &[4])?;
    assert_eq!(binary.size(), [4, 2]);
    assert!(!binary.requires_grad());
    let classes = rusttorch::distributions::Categorical::from_probs(&parameters)?;
    let ids = rusttorch::distributions::Categorical::sample(&classes, &[4])?;
    assert_eq!(ids.size(), [4]);
    assert_eq!(ids.kind(), Kind::Int64);
    assert_eq!(ids.device(), Device::Cpu);
    Ok(())
}
