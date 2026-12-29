use rusttorch_core::Kind;
use rusttorch_data::{DataLoader, Dataset, ProcessTensorDataset, ResourceLimits};
use std::{
    env, fs,
    io::{self, Write},
    path::PathBuf,
    time::{Duration, Instant},
};

// A separate invocation of this test binary is the trusted fixture worker.
// Without the dataset environment this test is a no-op.
#[test]
fn process_dataset_worker() {
    let Some(path) = env::var_os("RUSTTORCH_BATCH_FILE") else {
        return;
    };
    let path = PathBuf::from(path);
    let indices = env::var("RUSTTORCH_BATCH_INDICES").unwrap();
    let mut file = fs::OpenOptions::new().write(true).open(&path).unwrap();
    match indices.as_str() {
        "8" => {
            let mut record = [0; 1024];
            let bytes = path.to_str().unwrap().as_bytes();
            record[..bytes.len()].copy_from_slice(bytes);
            file.write_all(&record).unwrap();
            return;
        }
        "4" => {
            std::thread::sleep(Duration::from_secs(15));
            return;
        }
        "5" => std::process::exit(13),
        "6" => {
            file.write_all(&[0; 15]).unwrap();
            return;
        }
        "7" => {
            file.write_all(&[0; 17]).unwrap();
            return;
        }
        _ => {}
    }
    for index in indices.split(',') {
        file.write_all(&index.parse::<i64>().unwrap().to_ne_bytes())
            .unwrap();
        file.write_all(&i64::from(std::process::id()).to_ne_bytes())
            .unwrap();
    }
}

fn dataset(len: usize, seconds: u64) -> io::Result<ProcessTensorDataset> {
    Ok(ProcessTensorDataset::new(
        env::current_exe()?,
        len,
        &[2],
        Kind::Int64,
        Duration::from_secs(seconds),
        ResourceLimits::default(),
    )?
    .arg("--exact")
    .arg("process_dataset_worker"))
}

#[test]
fn process_batches_use_distinct_children_and_preserve_order()
-> Result<(), Box<dyn std::error::Error>> {
    let mut loader = DataLoader::builder(dataset(4, 20)?)
        .workers(2)
        .batch_size(2)
        .build()?;
    let batches = loader.iter().collect::<Result<Vec<_>, _>>()?;
    assert_eq!(batches.len(), 2);
    let mut pids = Vec::new();
    for (i, batch) in batches.iter().enumerate() {
        assert_eq!(batch.size(), [2, 2]);
        let pid = batch.int64_value(&[0, 1]);
        assert_ne!(pid, i64::from(std::process::id()));
        assert_eq!(batch.int64_value(&[1, 1]), pid);
        assert_eq!(batch.int64_value(&[0, 0]), 2 * i as i64);
        assert_eq!(batch.int64_value(&[1, 0]), 2 * i as i64 + 1);
        pids.push(pid);
    }
    assert_ne!(pids[0], pids[1]);
    let samples = dataset(4, 20)?.get_batch(&[2, 0, 2])?;
    assert_eq!(samples[0].int64_value(&[0]), 2);
    assert_eq!(samples[1].int64_value(&[0]), 0);
    assert_eq!(samples[2].int64_value(&[0]), 2);
    Ok(())
}

#[test]
fn process_batches_reject_invalid_work_and_bad_worker_output() -> io::Result<()> {
    let d = dataset(8, 20)?;
    assert!(d.get_batch(&[])?.is_empty());
    assert_eq!(
        d.get_batch(&[0; 1025]).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(d.get(8).unwrap_err().kind(), io::ErrorKind::InvalidInput);
    assert_eq!(d.get(5).unwrap_err().kind(), io::ErrorKind::Other);
    for index in [6, 7] {
        assert_eq!(d.get(index).unwrap_err().kind(), io::ErrorKind::InvalidData);
    }
    let limited = ResourceLimits {
        max_decoded_bytes: 16,
        ..Default::default()
    };
    let build = |shape: &[usize], kind: Kind, timeout| {
        ProcessTensorDataset::new(
            env::current_exe().unwrap(),
            8,
            shape,
            kind,
            timeout,
            limited,
        )
    };
    let t = Duration::from_secs(5);
    assert!(build(&[0], Kind::Float, t).is_err());
    assert!(build(&[usize::MAX, 2], Kind::Float, t).is_err());
    assert!(build(&[2], Kind::QInt8, t).is_err());
    assert!(build(&[2], Kind::Int64, Duration::ZERO).is_err());
    assert!(build(&[3], Kind::Int64, t).is_err());
    assert_eq!(
        build(&[2], Kind::Int64, t)?
            .get_batch(&[0, 1])
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidInput
    );
    assert!(ProcessTensorDataset::new("relative", 8, &[2], Kind::Float, t, limited).is_err());
    Ok(())
}

#[test]
fn process_cancellation_and_file_cleanup_release_resources()
-> Result<(), Box<dyn std::error::Error>> {
    use rusttorch_data::{CancellationToken, Deadline, WorkerContext, WorkerInfo};
    let data = ProcessTensorDataset::new(
        env::current_exe()?,
        9,
        &[1024],
        Kind::Uint8,
        Duration::from_secs(20),
        ResourceLimits::default(),
    )?
    .arg("--exact")
    .arg("process_dataset_worker");
    let record = Vec::<u8>::try_from(&data.get(8)?)?;
    let path = PathBuf::from(std::str::from_utf8(
        record.split(|&v| v == 0).next().unwrap(),
    )?);
    assert!(!path.exists() && !path.parent().unwrap().exists());
    let token = CancellationToken::new();
    let ctx = WorkerContext::new(
        WorkerInfo::new(0, 1, 0, 0)?,
        token.clone(),
        Deadline::none(),
    );
    let cancel = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(250));
        token.cancel();
    });
    let start = Instant::now();
    let error = data.get_batch_with_context(&[4], &ctx).unwrap_err();
    cancel.join().unwrap();
    assert_eq!(error.kind(), io::ErrorKind::Interrupted);
    assert!(start.elapsed() < Duration::from_secs(10));
    Ok(())
}

#[test]
fn process_deadline_terminates_stalled_worker_and_allows_next_fetch() -> io::Result<()> {
    let d = dataset(8, 1)?;
    let start = Instant::now();
    assert_eq!(d.get(4).unwrap_err().kind(), io::ErrorKind::TimedOut);
    assert!(start.elapsed() < Duration::from_secs(10));
    assert_eq!(dataset(8, 20)?.get(2)?.int64_value(&[0]), 2);
    Ok(())
}
