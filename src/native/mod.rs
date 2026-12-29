//! Narrow, opt-in operations absent from tch 0.26. The C++ side catches
//! exceptions. Owning handles have one Rust destructor per allocation.

pub(crate) mod callbacks;
pub(crate) mod objects;

use crate::{Device, Result, RustTorchError, Tensor, data::ResourceLimits};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

const WORDS: usize = 624;

// Keep in sync with Snapshot in runtime.cpp. Only fixed-width numeric fields
// cross the ABI. The serialized form below never includes struct padding.
#[repr(C)]
#[derive(Clone)]
struct Snapshot {
    seed: u64,
    next: u32,
    words: [u32; WORDS],
    normal_f32: f32,
    normal_f64: f64,
    caches: u32,
}

unsafe extern "C" {
    fn rusttorch_cpu_capture(out: *mut Snapshot) -> i32;
    fn rusttorch_cpu_restore(state: *const Snapshot) -> i32;
    fn rusttorch_cpu_seed(seed: u64, random: i32, out: *mut Snapshot) -> i32;
    fn rusttorch_cpu_draw(state: *mut Snapshot, count: i64, normal: i32, out: *mut f32) -> i32;
    fn rusttorch_enter_dual(level: *mut u64) -> i32;
    fn rusttorch_exit_dual(level: u64) -> i32;
    fn rusttorch_enter_batch() -> i64;
    fn rusttorch_exit_batch(level: i64) -> i32;
}

pub(crate) fn invalid(reason: &str) -> RustTorchError {
    RustTorchError::InvalidConfiguration {
        field: "native-runtime",
        reason: reason.into(),
    }
}

pub(crate) fn check(status: i32, reason: &str) -> Result<()> {
    if status != 0 {
        Err(invalid(reason))
    } else {
        Ok(())
    }
}

enum Source {
    Shared,
    Seeded(u64),
    Random,
}

impl Snapshot {
    fn read(source: Source) -> Result<Self> {
        let mut state = Self {
            seed: 0,
            next: 0,
            words: [0; WORDS],
            normal_f32: 0.,
            normal_f64: 0.,
            caches: 0,
        };
        // SAFETY: single writable, initialized Snapshot valid through the call.
        let status = unsafe {
            match source {
                Source::Shared => rusttorch_cpu_capture(&mut state),
                Source::Seeded(seed) => rusttorch_cpu_seed(seed, 0, &mut state),
                Source::Random => rusttorch_cpu_seed(0, 1, &mut state),
            }
        };
        check(status, "cannot capture CPU generator")?;
        Ok(state)
    }
}

/// A versioned LibTorch CPU stream position, including cached Gaussian values.
///
/// Enable the `native-runtime` feature. Put this in the typed application
/// state of a training checkpoint. Recreate the model first, then restore the
/// stream immediately before the next stochastic operation. Other CPU users
/// share the default generator, so pause concurrent draws during this sequence.
///
/// ```
/// use rusttorch::{Device, Kind, Tensor, reproducibility::CpuRngState};
/// let state = CpuRngState::capture()?;
/// let expected = Tensor::randn([3], (Kind::Float, Device::Cpu));
/// state.restore()?;
/// assert!(expected.f_equal(&Tensor::randn([3], (Kind::Float, Device::Cpu)))?);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CpuRngState {
    version: u32,
    seed: u64,
    next: u32,
    words: Vec<u32>,
    normal_f32: Option<f32>,
    normal_f64: Option<f64>,
}

impl From<&Snapshot> for CpuRngState {
    fn from(state: &Snapshot) -> Self {
        Self {
            version: 1,
            seed: state.seed,
            next: state.next,
            words: state.words.to_vec(),
            normal_f32: (state.caches & 1 != 0).then_some(state.normal_f32),
            normal_f64: (state.caches & 2 != 0).then_some(state.normal_f64),
        }
    }
}

impl CpuRngState {
    /// Copies the default CPU generator under its native lock.
    pub fn capture() -> Result<Self> {
        Ok(Self::from(&Snapshot::read(Source::Shared)?))
    }

    /// Check a decoded state before restoring any model or optimizer tensors.
    pub fn validate(&self) -> Result<()> {
        if self.version != 1
            || self.next as usize > WORDS
            || self.words.len() != WORDS
            || self.words.iter().all(|&v| v == 0)
            || self.normal_f32.is_some_and(|x| !x.is_finite())
            || self.normal_f64.is_some_and(|x| !x.is_finite())
        {
            return Err(invalid("invalid CPU generator state"));
        }
        Ok(())
    }

    fn snapshot(&self) -> Result<Snapshot> {
        self.validate()?;
        let mut words = [0; WORDS];
        words.copy_from_slice(&self.words);
        Ok(Snapshot {
            seed: self.seed,
            next: self.next,
            words,
            normal_f32: self.normal_f32.unwrap_or_default(),
            normal_f64: self.normal_f64.unwrap_or_default(),
            caches: u32::from(self.normal_f32.is_some())
                | (u32::from(self.normal_f64.is_some()) << 1),
        })
    }

    /// Restore the process-wide CPU stream under its native lock. Accelerator
    /// streams are independent and are unaffected.
    pub fn restore(&self) -> Result<()> {
        let snapshot = self.snapshot()?;
        // SAFETY: validated immutable snapshot is borrowed for this call only.
        check(
            unsafe { rusttorch_cpu_restore(&snapshot) },
            "cannot restore CPU generator",
        )
    }
}

/// An isolated LibTorch CPU generator for Float32 uniform and normal draws.
///
/// Each draw recreates a private native generator from owned state. Draws and
/// restores require exclusive access. Global reseeding does not affect it.
///
/// ```
/// use rusttorch::reproducibility::CpuGenerator;
/// let mut rng = CpuGenerator::new(243)?;
/// let saved = rng.state_dict();
/// let expected = rng.normal(&[5])?;
/// rng.load_state_dict(saved)?;
/// assert!(expected.f_equal(&rng.normal(&[5])?)?);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
#[derive(Clone)]
pub struct CpuGenerator(Snapshot);

impl CpuGenerator {
    /// Seed a fresh private CPU generator.
    pub fn new(seed: u64) -> Result<Self> {
        Ok(Self(Snapshot::read(Source::Seeded(seed))?))
    }

    /// The device on which this generator draws its samples.
    pub const fn device(&self) -> Device {
        Device::Cpu
    }

    /// Read the seed that started this stream. Subsequent draws preserve it.
    pub const fn initial_seed(&self) -> u64 {
        self.0.seed
    }

    /// Reset the stream and both cached normal samples to a chosen seed.
    pub fn manual_seed(&mut self, seed: u64) -> Result<&mut Self> {
        self.0 = Snapshot::read(Source::Seeded(seed))?;
        Ok(self)
    }

    /// Ask LibTorch for a nondeterministic seed and reset this private stream.
    /// The returned seed can replay the stream with [`Self::manual_seed`].
    pub fn seed(&mut self) -> Result<u64> {
        self.0 = Snapshot::read(Source::Random)?;
        Ok(self.initial_seed())
    }

    /// Resume from an owned CPU stream snapshot.
    pub fn from_state(state: CpuRngState) -> Result<Self> {
        Ok(Self(state.snapshot()?))
    }

    /// Copy the stream position. The result outlives this generator.
    pub fn state_dict(&self) -> CpuRngState {
        CpuRngState::from(&self.0)
    }

    /// Validate and restore state. Invalid state leaves the generator unchanged.
    pub fn load_state_dict(&mut self, state: CpuRngState) -> Result<()> {
        self.0 = state.snapshot()?;
        Ok(())
    }

    /// Sample a dense Float32 CPU tensor uniformly on `[0, 1)`.
    pub fn uniform(&mut self, shape: &[i64]) -> Result<Tensor> {
        self.draw(shape, false)
    }

    /// Sample a dense Float32 CPU tensor from a standard normal distribution.
    pub fn normal(&mut self, shape: &[i64]) -> Result<Tensor> {
        self.draw(shape, true)
    }

    fn draw(&mut self, shape: &[i64], normal: bool) -> Result<Tensor> {
        if shape.len() > 64 {
            return Err(invalid("expected at most 64 dimensions"));
        }
        let dimensions = shape
            .iter()
            .map(|&n| usize::try_from(n).map_err(|_| invalid("expected nonnegative dimensions")))
            .collect::<Result<Vec<_>>>()?;
        let count = ResourceLimits::default().tensor_elements(&dimensions)?;
        let mut next = self.0.clone();
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| invalid("cannot allocate CPU draw"))?;
        values.resize(count, 0_f32);
        // SAFETY: the two disjoint buffers live for this call. The native
        // routine writes exactly count floats, none for a zero-sized draw.
        check(
            unsafe {
                rusttorch_cpu_draw(&mut next, count as i64, normal.into(), values.as_mut_ptr())
            },
            "native CPU draw failed",
        )?;
        let result = Tensor::f_from_slice(&values)?.f_reshape(shape)?;
        self.0 = next;
        Ok(result)
    }
}

// LibTorch has process-wide dual levels. Never block a recursive or concurrent
// caller (including one spawned and joined by the differentiated closure).
static ACTIVE: AtomicBool = AtomicBool::new(false);
struct Level(Option<u64>);
impl Level {
    fn close(&mut self) -> Result<()> {
        let Some(id) = self.0.take() else {
            return Ok(());
        };
        // SAFETY: the private guard uniquely owns a successfully entered level.
        // Keep the flag set if native cleanup fails, rather than reusing it.
        check(
            unsafe { rusttorch_exit_dual(id) },
            "cannot exit forward AD level",
        )?;
        ACTIVE.store(false, Ordering::Release);
        Ok(())
    }
}
impl Drop for Level {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

pub(crate) fn with_level<T>(f: impl FnOnce(i64) -> Result<T>) -> Result<T> {
    if ACTIVE.swap(true, Ordering::AcqRel) {
        return Err(invalid("a forward AD level is already active"));
    }
    let mut id = 0;
    // SAFETY: id is a valid output for this call. An entered level is closed
    // on this same thread on normal return, error and panic unwinding.
    if unsafe { rusttorch_enter_dual(&mut id) } != 0 {
        ACTIVE.store(false, Ordering::Release);
        return Err(invalid("cannot enter native forward AD level"));
    }
    let mut level = Level(Some(id));
    let result = f(id as i64);
    level.close()?;
    result
}

pub(crate) fn with_batch_level<T>(f: impl FnOnce(i64) -> Result<T>) -> Result<T> {
    // The guard never leaves this stack frame, including on panic.
    struct Batch(Option<i64>);
    impl Batch {
        fn close(&mut self) -> Result<()> {
            if let Some(level) = self.0.take() {
                // SAFETY: this thread entered the level, and the native side
                // checks that it is still the top of the nesting stack.
                check(
                    unsafe { rusttorch_exit_batch(level) },
                    "cannot exit batch level",
                )?;
            }
            Ok(())
        }
    }
    impl Drop for Batch {
        fn drop(&mut self) {
            let _ = self.close();
        }
    }
    // SAFETY: no pointers cross this call. Only this thread's dispatch state
    // changes. The matching guard closes the level before returning to callers.
    let level = unsafe { rusttorch_enter_batch() };
    if level <= 0 {
        return Err(invalid("cannot enter native batch level"));
    }
    let mut batch = Batch(Some(level));
    let result = f(level);
    batch.close()?;
    result
}
