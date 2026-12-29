//! Native accelerator stream, event, memory and random-state operations.
//!
//! Enable `native-runtime`. Every operation requires the requested physical
//! device. Unsupported backend functions return an error. A new stream
//! may alias the default stream on a single-stream backend.
//!
//! ```no_run
//! use rusttorch::{Device, Kind, Tensor, accelerator::{RngState, Stream}};
//! let device = Device::Cuda(0);
//! let before = RngState::capture(device)?;
//! let stream = Stream::current(device)?;
//! let sample = Tensor::f_randn([8], (Kind::Float, device))?;
//! let ready = stream.record_event()?;
//! ready.synchronize()?;
//! before.restore()?;
//! assert!(sample.f_equal(&Tensor::f_randn([8], (Kind::Float, device))?)?);
//! # Ok::<(), rusttorch::RustTorchError>(())
//! ```
use crate::{
    Device, Result, Tensor,
    native::{check, invalid},
};
use std::{ffi::c_void, ptr::NonNull};
use torch_sys::C_tensor;

unsafe extern "C" {
    fn rt_rng_capture(id: i32) -> *mut C_tensor;
    fn rt_rng_restore(id: i32, state: *const C_tensor) -> i32;
    fn rt_memory(id: i32, out: *mut i64) -> i32;
    fn rt_stream(id: i32, current: i32) -> *mut c_void;
    fn rt_stream_drop(stream: *mut c_void);
    fn rt_stream_enter(stream: *mut c_void) -> *mut c_void;
    fn rt_stream_exit(guard: *mut c_void);
    fn rt_stream_sync(stream: *mut c_void) -> i32;
    fn rt_record(stream: *mut c_void) -> *mut c_void;
    fn rt_event_drop(event: *mut c_void);
    fn rt_wait(event: *mut c_void, stream: *mut c_void) -> i32;
}

fn id(device: Device) -> Result<i32> {
    match device {
        Device::Cuda(i) if i <= i8::MAX as usize => Ok(i as i32),
        Device::Mps => Ok(-1),
        _ => Err(invalid("expected MPS or a valid CUDA device index")),
    }
}

/// In-process snapshot of the default generator on one CUDA or MPS device.
/// Coordinate concurrent users when capturing or rewinding the shared RNG.
pub struct RngState {
    device: i32,
    state: Tensor,
}
impl RngState {
    /// Capture the device generator while holding its native mutex.
    pub fn capture(device: Device) -> Result<Self> {
        let device = id(device)?;
        // SAFETY: only a numeric device tag crosses into the native call.
        let ptr = unsafe { rt_rng_capture(device) };
        if ptr.is_null() {
            return Err(invalid("cannot capture accelerator RNG"));
        }
        // SAFETY: unaliased new at::Tensor from the matching torch-sys ABI.
        let state = unsafe { Tensor::from_ptr(ptr) };
        Ok(Self { device, state })
    }
    /// Rewind the same generator to the saved state under its mutex.
    pub fn restore(&self) -> Result<()> {
        // SAFETY: the snapshot is private, never modified and still owned.
        check(
            unsafe { rt_rng_restore(self.device, self.state.as_ptr()) },
            "cannot restore accelerator RNG",
        )
    }
}

/// Current and peak byte counts from the CUDA caching allocator.
/// These are device-wide counts for this process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryStats {
    /// Bytes in live allocations.
    pub allocated: i64,
    /// High-water mark of live allocations.
    pub peak_allocated: i64,
    /// Bytes held by the caching allocator, including unused blocks.
    pub reserved: i64,
    /// High-water mark of reserved space.
    pub peak_reserved: i64,
}

/// Read native CUDA allocator counters without resetting them.
///
/// ```no_run
/// let stats = rusttorch::accelerator::memory_stats(rusttorch::Device::Cuda(0))?;
/// assert!(stats.peak_allocated >= stats.allocated);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub fn memory_stats(device: Device) -> Result<MemoryStats> {
    if !matches!(device, Device::Cuda(_)) {
        return Err(invalid("allocator statistics require CUDA"));
    }
    let mut out = [0_i64; 4];
    // SAFETY: four initialized i64 slots, borrowed only through this call.
    check(
        unsafe { rt_memory(id(device)?, out.as_mut_ptr()) },
        "cannot read CUDA allocator statistics",
    )?;
    let [allocated, peak_allocated, reserved, peak_reserved] = out;
    Ok(MemoryStats {
        allocated,
        peak_allocated,
        reserved,
        peak_reserved,
    })
}

/// An owned reference to a backend stream on the calling thread.
pub struct Stream {
    device: Device,
    ptr: NonNull<c_void>,
}
/// A recorded accelerator event. The stream handle can be dropped first.
pub struct Event {
    device: Device,
    ptr: NonNull<c_void>,
}
struct CurrentStream(NonNull<c_void>);
impl Drop for CurrentStream {
    fn drop(&mut self) {
        // SAFETY: this private guard cannot leave the thread or scope.
        unsafe { rt_stream_exit(self.0.as_ptr()) }
    }
}
impl Stream {
    fn create(device: Device, current: bool) -> Result<Self> {
        // SAFETY: native code verifies the requested tag and device count.
        let ptr = unsafe { rt_stream(id(device)?, i32::from(current)) };
        Ok(Self {
            device,
            ptr: NonNull::new(ptr).ok_or_else(|| invalid("accelerator stream unavailable"))?,
        })
    }
    /// Obtain the current stream without modifying the device or stream.
    pub fn current(device: Device) -> Result<Self> {
        Self::create(device, true)
    }
    /// Request a stream from the native backend.
    pub fn new(device: Device) -> Result<Self> {
        Self::create(device, false)
    }
    /// Temporarily change the calling thread's current stream and device.
    /// Both are restored on return, error or panic. No implicit waits.
    ///
    /// # Safety
    ///
    /// Order all cross-stream reads and writes with events or synchronization.
    /// Keep every allocation alive until work using it completes, including
    /// on errors or unwinding. Native caching allocators can otherwise recycle
    /// memory while an asynchronous kernel still accesses it.
    pub unsafe fn with_current<T>(&self, run: impl FnOnce() -> Result<T>) -> Result<T> {
        // SAFETY: the borrowed stream and new native guard remain on this thread.
        let guard = unsafe { rt_stream_enter(self.ptr.as_ptr()) };
        let _scope =
            CurrentStream(NonNull::new(guard).ok_or_else(|| invalid("cannot select stream"))?);
        run()
    }
    /// Wait on the host for previously enqueued work.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: stream is live through the synchronous native call.
        check(
            unsafe { rt_stream_sync(self.ptr.as_ptr()) },
            "stream synchronization failed",
        )
    }
    /// Enqueue a fresh completion marker on this stream.
    pub fn record_event(&self) -> Result<Event> {
        // SAFETY: stream lives through event creation. The event is independent.
        let ptr = unsafe { rt_record(self.ptr.as_ptr()) };
        Ok(Event {
            device: self.device,
            ptr: NonNull::new(ptr).ok_or_else(|| invalid("cannot record event"))?,
        })
    }
    /// Enqueue a same-device wait without blocking the host.
    pub fn wait_event(&self, event: &Event) -> Result<()> {
        if self.device != event.device {
            return Err(invalid("event and stream must share a device"));
        }
        // SAFETY: both owned handles are live and used on this thread.
        check(
            unsafe { rt_wait(event.ptr.as_ptr(), self.ptr.as_ptr()) },
            "cannot wait on event",
        )
    }
}
impl Event {
    /// Block the host until this event completes.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: null stream selects the host wait, event is still owned.
        check(
            unsafe { rt_wait(self.ptr.as_ptr(), std::ptr::null_mut()) },
            "event synchronization failed",
        )
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: the unique event owner releases the allocation once.
        unsafe { rt_event_drop(self.ptr.as_ptr()) }
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: the unique owner releases the stream wrapper once.
        unsafe { rt_stream_drop(self.ptr.as_ptr()) }
    }
}
