use rusttorch::{
    Device, Kind, Result, Tensor,
    distributed::{DTensor, Placement, shard_size_and_offset},
};
#[test]
fn uneven_shards_are_private_and_reconstruct_transposed_values() -> Result<()> {
    let x = Tensor::arange(10, (Kind::Double, Device::Cpu))
        .view([5, 2])
        .transpose(0, 1)
        .set_requires_grad(true);
    for world in [1, 2, 3, 4, 7] {
        let mut parts = vec![];
        for rank in 0..world {
            let d = rusttorch::distributed::DTensor::from_replicated(
                &x,
                rusttorch::distributed::Placement::Shard(1),
                rank,
                world,
            )?;
            let local = rusttorch::distributed::DTensor::to_local(&d)?;
            assert!(!local.requires_grad());
            let mut independent = d.to_local()?;
            let _ = independent.f_fill_(-42.)?;
            assert!(d.to_local()?.f_equal(&local)?);
            assert_eq!(
                local.size()[1],
                rusttorch::distributed::shard_size_and_offset(5, world, rank)?.0
            );
            let restored = rusttorch::distributed::DTensor::from_local(
                &local,
                &[2, 5],
                Placement::Shard(1),
                rank,
                world,
            )?;
            assert_eq!(restored.placement(), Placement::Shard(1));
            parts.push(local);
        }
        assert!(Tensor::f_cat(&parts, 1)?.f_equal(&x)?);
    }
    let rep = DTensor::from_replicated(&x, rusttorch::distributed::Placement::Replicate, 0, 2)?;
    assert!(rep.to_local()?.f_equal(&x)?);
    let partial = DTensor::from_local(
        &x,
        &[2, 5],
        rusttorch::distributed::Placement::PartialSum,
        1,
        2,
    )?;
    assert_eq!(partial.global_shape(), [2, 5]);
    assert!(DTensor::from_local(&x, &[2, 5], Placement::Shard(1), 0, 3).is_err());
    assert!(DTensor::from_replicated(&x, Placement::Shard(2), 0, 3).is_err());
    assert!(DTensor::from_replicated(&x, Placement::PartialSum, 0, 3).is_err());
    assert!(DTensor::from_replicated(&Tensor::new(), Placement::Replicate, 0, 2).is_err());
    let scalar = DTensor::from_local(&Tensor::from(2_i64), &[], Placement::PartialSum, 1, 3)?;
    assert!(scalar.global_shape().is_empty());
    assert_eq!(scalar.to_local()?.int64_value(&[]), 2);
    assert!(shard_size_and_offset(4, 0, 0).is_err());
    assert!(shard_size_and_offset(4, 2, 2).is_err());
    Ok(())
}
#[test]
#[ignore = "uses the pinned CPU PyTorch Shard implementation"]
fn local_sizes_match_pinned_python() -> Result<()> {
    let out=std::process::Command::new("python").args(["-c", r#"
import torch,json
from torch.distributed.tensor import Shard
assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
print(json.dumps([Shard(0).local_shard_size_and_offset(n,w,r) for n in range(24) for w in range(1,9) for r in range(w)]))
"#]).output().unwrap();
    assert!(out.status.success());
    let reference: Vec<(i64, i64)> = serde_json::from_slice(&out.stdout).unwrap();
    let mut expected = vec![];
    for size in 0..24 {
        for world in 1..=8 {
            for rank in 0..world {
                expected.push(shard_size_and_offset(size, world, rank)?);
            }
        }
    }
    assert_eq!(expected, reference);
    Ok(())
}
