use crate::{
    Result,
    native::{check, invalid},
};

#[repr(C)]
#[derive(Clone)]
struct RawEvent {
    nanos: u64,
    name: [u8; 192],
}
unsafe extern "C" {
    fn rt_profile_start(events: *mut RawEvent, limit: usize) -> i32;
    fn rt_profile_end(used: *mut usize) -> i32;
}

/// One completed native dispatcher call, including child operator time.
#[derive(Debug, Clone)]
pub struct OperatorEvent {
    /// LibTorch operation name, truncated at 191 UTF-8 bytes.
    pub name: String,
    /// Elapsed host time. GPU work may still be queued.
    pub host_time: std::time::Duration,
}

/// Current-thread native operator observations in completion order.
#[derive(Debug)]
pub struct OperatorTrace {
    /// First completed calls, up to the requested maximum.
    pub events: Vec<OperatorEvent>,
    /// More calls completed after the supplied capacity was reached.
    pub truncated: bool,
}

struct Session;
impl Drop for Session {
    fn drop(&mut self) {
        let mut used = 0;
        // SAFETY: always on the registering thread. The event array lives
        // until after this guard's destruction, including when run panics.
        unsafe {
            rt_profile_end(&mut used);
        }
    }
}

/// Observe real LibTorch dispatcher calls on this thread during `run`.
///
/// Enable `native-runtime`. The bound (1..=100,000) limits recorded events,
/// not executed operations. Separate threads can profile independently.
/// Nested calls on this thread are rejected. The thread-local callback is disabled on
/// return, error or panic. These are inclusive host times, not GPU timings.
/// No inputs or tensor data are retained.
///
/// ```
/// use rusttorch::{Tensor,profiling::profile_operators};
/// let x=Tensor::from_slice(&[1_f32,2.]);
/// let (value,trace)=profile_operators(32,||Ok(x.f_sin()?))?;
/// assert!(trace.events.iter().any(|e|e.name=="aten::sin"));
/// # Ok::<(),rusttorch::RustTorchError>(())
/// ```
pub fn profile_operators<T>(
    limit: usize,
    run: impl FnOnce() -> Result<T>,
) -> Result<(T, OperatorTrace)> {
    if !(1..=100_000).contains(&limit) {
        return Err(invalid("operator trace limit must be 1..=100000"));
    }
    let mut buffer = vec![
        RawEvent {
            nanos: 0,
            name: [0; 192]
        };
        limit
    ];
    // SAFETY: fixed allocation, repr(C) matches Observation. Only the
    // registering thread's native TLS writes into it until rt_profile_end.
    check(
        unsafe { rt_profile_start(buffer.as_mut_ptr(), limit) },
        "native profiler unavailable or already active",
    )?;
    let session = Session;
    let value = run()?;
    let mut used = 0;
    // SAFETY: same thread, initialized output slot. End clears TLS before
    // disabling the callback, even if the native operation fails.
    let status = unsafe { rt_profile_end(&mut used) };
    std::mem::forget(session);
    if status < 0 || used > limit {
        return Err(invalid("native profiling failed"));
    }
    let events = buffer
        .into_iter()
        .take(used)
        .map(|event| {
            let len = event
                .name
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(event.name.len());
            OperatorEvent {
                name: String::from_utf8_lossy(&event.name[..len]).into_owned(),
                host_time: std::time::Duration::from_nanos(event.nanos),
            }
        })
        .collect();
    Ok((
        value,
        OperatorTrace {
            events,
            truncated: status != 0,
        },
    ))
}
