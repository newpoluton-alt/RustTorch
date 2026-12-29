#![cfg(feature = "native-runtime")]
use rusttorch::{
    Device, Kind, Result, Tensor, deployment::AotiModel, distributed::FileStore, interop::DlPack,
};
use std::time::Duration;

#[test]
fn dlpack_lease_survives_source_and_shares_noncontiguous_storage() -> Result<()> {
    let mut x = Tensor::arange(12, (Kind::Double, Device::Cpu)).view([3, 4]);
    let view = x.narrow(0, 1, 2).transpose(0, 1);
    // SAFETY: source and aliases are used serially, never resized or rebound.
    let lease = unsafe { rusttorch::interop::DlPack::export_shared(&view)? };
    let copy = rusttorch::interop::DlPack::export(&view)?.into_tensor()?;
    let raw = lease.into_raw();
    drop(view);
    // SAFETY: unconsumed CPU lease, returned unchanged by the matching producer.
    let lease = unsafe { rusttorch::interop::DlPack::from_raw(raw) };
    let y = lease.into_tensor()?;
    assert_eq!(y.stride(), [1, 4]);
    assert_eq!(y.double_value(&[1, 0]), 5.);
    let _ = x.f_fill_(3.)?;
    drop(x);
    assert_eq!(copy.double_value(&[1, 0]), 5.);
    assert_eq!(y.sum(Kind::Double).double_value(&[]), 24.);
    assert!(DlPack::export(&y.set_requires_grad(true)).is_err());
    assert!(DlPack::export(&Tensor::new()).is_err());
    drop(DlPack::export(&Tensor::from_slice(&[1_i64]))?);
    Ok(())
}

#[test]
fn file_store_validates_limits_and_times_out() -> Result<()> {
    let path = std::env::temp_dir().join(format!("rusttorch-c10d-{}.store", std::process::id()));
    assert!(!path.exists());
    assert!(FileStore::open(&path, 0, Duration::from_secs(2)).is_err());
    assert!(FileStore::open(&path, 1, Duration::ZERO).is_err());
    let mut store = rusttorch::distributed::FileStore::open(&path, 1, Duration::from_millis(50))?;
    store.set("empty", b"")?;
    assert_eq!(store.get("empty")?, b"");
    assert_eq!(store.add("workers", 1)?, 1);
    assert_eq!(store.add("workers", 3)?, 4);
    assert!(store.set("bad\0key", b"zero").is_err());
    assert!(store.set("oversized", &vec![0; 1_048_577]).is_err());
    assert!(store.get("not-yet").is_err());
    drop(store);
    let _ = std::fs::remove_file(path);
    Ok(())
}

#[test]
#[ignore = "uses the pinned Python c10d FileStore"]
fn file_store_exchanges_bytes_with_python() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let path = std::env::temp_dir().join(format!(
        "rusttorch-c10d-python-{}.store",
        std::process::id()
    ));
    assert!(!path.exists());
    let mut store = rusttorch::distributed::FileStore::open(&path, 2, Duration::from_secs(5))?;
    store.set("rust", &[0, 255, 42])?;
    store.add("count", 1)?;
    let status = std::process::Command::new("python")
        .args([
            "-c",
            r#"
from datetime import timedelta
import sys, torch
assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
s = torch.distributed.FileStore(sys.argv[1], 2)
s.set_timeout(timedelta(seconds=5))
assert s.get("rust") == bytes([0,255,42])
assert s.add("count", 4) == 5
s.set("python", bytes([42,0,255]))
"#,
        ])
        .arg(&path)
        .status()?;
    assert!(status.success());
    assert_eq!(store.get("python")?, [42, 0, 255]);
    assert_eq!(store.add("count", 1)?, 6);
    drop(store);
    let _ = std::fs::remove_file(path);
    Ok(())
}

#[test]
#[ignore = "compiles the trusted test package with the pinned Python AOTInductor toolchain"]
fn aoti_loads_square_checks_guards_and_releases_model()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("rusttorch-aoti-{}", std::process::id()));
    std::fs::create_dir(&dir)?;
    let path = dir.join("square.pt2");
    let status = std::process::Command::new("python")
        .arg("tests/native-runtime/export_square.py")
        .arg(&path)
        .env("TORCHINDUCTOR_COMPILE_THREADS", "1")
        .status()?;
    assert!(status.success());
    // SAFETY: the test compiled the repository's fixed single-argument
    // Float32 CPU [3] graph with the matching pinned wheel.
    let mut model = unsafe { rusttorch::deployment::AotiModel::load(&path, &[3])? };
    let x = Tensor::from_slice(&[-2_f32, 1., 4.]);
    let a = model.run(&x)?;
    assert!(model.run(&x.to_kind(Kind::Double)).is_err());
    assert!(model.run(&x.view([1, 3])).is_err());
    let b = model.run(&(&x + 1.))?;
    drop(model);
    assert!(a.equal(&x.square()));
    assert!(b.equal(&(&x + 1.).square()));
    // SAFETY: missing file is rejected before the native loader is entered.
    assert!(unsafe { AotiModel::load(dir.join("missing.pt2"), &[3]) }.is_err());
    std::fs::remove_dir_all(dir)?;
    Ok(())
}
