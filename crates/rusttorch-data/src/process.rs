//! Bounded, batch-scoped IPC for trusted local tensor producers.

use crate::{Dataset, ResourceLimits, WorkerContext};
use rusttorch_core::{Device, Kind, Tensor};
use std::{
    env,
    ffi::OsString,
    fs::{self, DirBuilder, File},
    io,
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, Instant},
};

fn invalid(reason: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason.to_string())
}

struct Scratch(PathBuf);

impl Scratch {
    fn create() -> io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let builder = DirBuilder::new();
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt;
            let mut private = builder;
            private.mode(0o700);
            private
        };
        for _ in 0..64 {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!("rusttorch-batch-{}-{id}", std::process::id()));
            match builder.create(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "scratch directory unavailable",
        ))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.0.join("batch"));
        let _ = fs::remove_dir(&self.0);
    }
}

// Reap on timeout, cancellation, I/O failure and unwinding. Workers must
// not spawn descendants that retain access to the scratch file.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

/// A map dataset that launches a trusted executable once per index batch.
///
/// Use [`crate::DataLoaderBuilder::workers`] to run several batches concurrently.
/// The executable receives comma-separated indices in `RUSTTORCH_BATCH_INDICES`
/// and a new empty file at `RUSTTORCH_BATCH_FILE`. Write one contiguous CPU
/// tensor in native byte order with shape `[indices.len(), ..sample_shape]`,
/// no header or padding, then close the file and exit successfully. The loader
/// validates the size, maps the file and returns owned samples in request order.
///
/// The worker runs with caller privileges and inherits its environment.
/// Use a trusted executable, arguments and temporary directory. Do not fork
/// descendants, replace the file or continue writing after exit. The deadline
/// covers direct child execution. Resource limits constrain accepted payloads,
/// not worker resource use or temporary disk writes between polls.
///
/// ```no_run
/// use rusttorch_core::Kind;
/// use rusttorch_data::{DataLoader, ProcessTensorDataset, ResourceLimits};
/// use std::time::Duration;
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let data = ProcessTensorDataset::new(
///     "/opt/decoder", 500, &[3, 32, 32], Kind::Float,
///     Duration::from_secs(10), ResourceLimits::default(),
/// )?.arg("train");
/// let mut loader = DataLoader::builder(data).workers(2).batch_size(16).build()?;
/// let batch = loader.iter().next().unwrap()?;
/// assert_eq!(batch.size(), [16, 3, 32, 32]);
/// # Ok(()) }
/// ```
#[derive(Debug, Clone)]
pub struct ProcessTensorDataset {
    executable: PathBuf,
    args: Vec<OsString>,
    len: usize,
    shape: Vec<usize>,
    kind: Kind,
    timeout: Duration,
    limits: ResourceLimits,
}

impl ProcessTensorDataset {
    /// Configures an absolute executable and fixed sample layout. Supported
    /// kinds are Uint8, Int32 (`Int`), Int64, Float and Double. A sample may
    /// be scalar or have up to 63 positive dimensions. The timeout must be
    /// positive. Requests are limited to 1024 indices and the resource ceilings.
    pub fn new(
        executable: impl Into<PathBuf>,
        len: usize,
        shape: &[usize],
        kind: Kind,
        timeout: Duration,
        limits: ResourceLimits,
    ) -> io::Result<Self> {
        let executable = executable.into();
        if !executable.is_absolute() {
            return Err(invalid("worker executable must be an absolute path"));
        }
        #[cfg(windows)]
        if !executable
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(std::ffi::OsStr::new("exe")))
        {
            return Err(invalid("a Windows worker must be an .exe"));
        }
        if timeout.is_zero() || Instant::now().checked_add(timeout).is_none() {
            return Err(invalid("worker timeout must be positive and representable"));
        }
        if shape.len() > 63
            || shape.contains(&0)
            || !matches!(
                kind,
                Kind::Uint8 | Kind::Int | Kind::Int64 | Kind::Float | Kind::Double
            )
        {
            return Err(invalid("invalid worker sample shape or dtype"));
        }
        limits
            .check("dataset size", len, limits.max_records)
            .map_err(invalid)?;
        let data = Self {
            executable,
            args: Vec::new(),
            len,
            shape: shape.to_vec(),
            kind,
            timeout,
            limits,
        };
        data.layout(1)?;
        Ok(data)
    }

    /// Appends a literal argument. No command line is interpreted by a shell.
    #[must_use]
    pub fn arg(mut self, argument: impl Into<OsString>) -> Self {
        self.args.push(argument.into());
        self
    }

    fn layout(&self, count: usize) -> io::Result<(Vec<i64>, i64, u64)> {
        self.limits
            .check(
                "process batch size",
                count,
                self.limits.max_records.min(1024),
            )
            .map_err(invalid)?;
        let mut shape = vec![count];
        shape.extend(&self.shape);
        let n = self.limits.tensor_elements(&shape).map_err(invalid)?;
        let bytes = n
            .checked_mul(self.kind.elt_size_in_bytes())
            .ok_or_else(|| invalid("batch size overflow"))?;
        self.limits
            .check(
                "process batch bytes",
                bytes,
                self.limits.max_decoded_bytes.min(isize::MAX as usize),
            )
            .map_err(invalid)?;
        Ok((
            shape.into_iter().map(|d| d as i64).collect(),
            n as i64,
            bytes as u64,
        ))
    }

    fn fetch(&self, indices: &[usize], context: Option<&WorkerContext>) -> io::Result<Vec<Tensor>> {
        if indices.is_empty() {
            return Ok(Vec::new());
        }
        let (shape, n, bytes) = self.layout(indices.len())?;
        if indices.iter().any(|&i| i >= self.len) {
            return Err(invalid("worker index out of bounds"));
        }
        let started = Instant::now();
        let check = || {
            if context.is_some_and(|ctx| ctx.cancellation.is_cancelled()) {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "worker cancelled",
                ));
            }
            if started.elapsed() >= self.timeout
                || context.is_some_and(|ctx| ctx.deadline.is_expired())
            {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "worker deadline exceeded",
                ));
            }
            Ok(())
        };
        check()?;
        let scratch = Scratch::create()?;
        let path = scratch.0.join("batch");
        let name = path
            .to_str()
            .ok_or_else(|| invalid("worker path must be UTF-8"))?;
        let file = File::create_new(&path)?;
        let requested = indices
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let mut worker = Running(
            Command::new(&self.executable)
                .args(&self.args)
                .env("RUSTTORCH_BATCH_FILE", &path)
                .env("RUSTTORCH_BATCH_INDICES", requested)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()?,
        );
        loop {
            check()?;
            if let Some(status) = worker.0.try_wait()? {
                if !status.success() {
                    return Err(io::Error::other(format!(
                        "tensor worker failed with {status}"
                    )));
                }
                break;
            }
            if file.metadata()?.len() > bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "worker payload exceeds requested size",
                ));
            }
            thread::sleep(Duration::from_millis(2));
        }
        let metadata = fs::symlink_metadata(&path)?;
        if !metadata.is_file() || metadata.len() != bytes || file.metadata()?.len() != bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "worker must return exactly the requested tensor bytes",
            ));
        }
        // The worker has exited. Copy out of the mapping before deleting the
        // scratch file, including on Windows where open mappings prevent removal.
        let mapped = Tensor::f_from_file(name, true, n, (self.kind, Device::Cpu))
            .map_err(io::Error::other)?;
        let mut owned = mapped.f_zeros_like().map_err(io::Error::other)?;
        owned.f_copy_(&mapped).map_err(io::Error::other)?;
        owned
            .f_reshape(&shape)
            .and_then(|b| b.f_unbind(0))
            .map_err(io::Error::other)
    }
}

impl Dataset for ProcessTensorDataset {
    type Sample = Tensor;
    type Error = io::Error;

    fn len(&self) -> usize {
        self.len
    }
    fn get(&self, index: usize) -> io::Result<Tensor> {
        self.fetch(&[index], None)?
            .pop()
            .ok_or_else(|| io::Error::other("missing worker sample"))
    }
    fn get_batch(&self, indices: &[usize]) -> io::Result<Vec<Tensor>> {
        self.fetch(indices, None)
    }
    fn get_batch_with_context(
        &self,
        indices: &[usize],
        context: &WorkerContext,
    ) -> io::Result<Vec<Tensor>> {
        self.fetch(indices, Some(context))
    }
}
