//! Owned native interoperable objects, available with `native-runtime`.
use super::{check, invalid};
use crate::{Result, Tensor, data::ResourceLimits};
use std::ffi::{CString, c_char, c_void};
use std::path::Path;
use std::ptr::NonNull;
use std::time::Duration;
use torch_sys::C_tensor;

unsafe extern "C" {
    fn rt_dl_export(tensor: *const C_tensor, shared: i32) -> *mut c_void;
    fn rt_dl_import(ptr: *mut c_void) -> *mut C_tensor;
    fn rt_dl_drop(ptr: *mut c_void);
    fn rt_load_package(path: *const c_char) -> *mut c_void;
    fn rt_package_drop(loader: *mut c_void);
    fn rt_package_run(
        loader: *mut c_void,
        tensor: *const C_tensor,
        shape: *const i64,
        rank: usize,
    ) -> *mut C_tensor;
    fn rt_store_open(path: *const c_char, workers: i32, ms: i64) -> *mut c_void;
    fn rt_store_drop(store: *mut c_void);
    fn rt_store_set(store: *mut c_void, key: *const c_char, src: *const u8, len: usize) -> i32;
    fn rt_store_get(store: *mut c_void, key: *const c_char, out: *mut u8, cap: usize) -> i32;
    fn rt_store_add(store: *mut c_void, key: *const c_char, n: i64, value: *mut i64) -> i32;
}

fn native_path(path: &Path) -> Result<CString> {
    let s = path
        .to_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid("expected nonempty UTF-8 path"))?;
    CString::new(s).map_err(|_| invalid("NUL in path"))
}

/// A single-use DLPack `DLManagedTensor` lease on CPU tensor storage.
///
/// Safe export makes a private copy. For zero-copy interchange see
/// [`DlPack::export_shared`] and its storage lifetime requirements.
/// Only unversioned DLPack, native-endian, dense strided CPU data is accepted.
///
/// ```
/// use rusttorch::{Tensor, interop::DlPack};
/// let lease = DlPack::export(&Tensor::from_slice(&[1_f32, 2.]))?;
/// let tensor = lease.into_tensor()?;
/// assert_eq!(tensor.double_value(&[1]), 2.);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub struct DlPack(NonNull<c_void>);

impl DlPack {
    /// Copy a detached CPU tensor. Lazy conjugates, negative views,
    /// nested, sparse and quantized tensors must be materialized first.
    pub fn export(tensor: &Tensor) -> Result<Self> {
        // SAFETY: the source is borrowed only while cloning its data.
        let ptr = unsafe { rt_dl_export(tensor.as_ptr(), 0) };
        NonNull::new(ptr)
            .map(Self)
            .ok_or_else(|| invalid("cannot copy tensor to CPU DLPack"))
    }

    /// Export a detached CPU tensor with zero-copy storage sharing.
    ///
    /// # Safety
    ///
    /// Until the last consumer alias is released, nobody may reallocate,
    /// resize, rebind or change the metadata of the producer or its aliases.
    /// Synchronize reads and writes across all users. External writes bypass
    /// autograd version checks. Never share storage needed for backward.
    pub unsafe fn export_shared(tensor: &Tensor) -> Result<Self> {
        // SAFETY: the caller guarantees stable, synchronized storage while
        // the native producer keeps an owning shallow copy alive.
        let ptr = unsafe { rt_dl_export(tensor.as_ptr(), 1) };
        NonNull::new(ptr)
            .map(Self)
            .ok_or_else(|| invalid("cannot export tensor as CPU DLPack"))
    }

    /// Take ownership of a foreign unversioned `DLManagedTensor*`.
    ///
    /// # Safety
    ///
    /// The non-null pointer must be a live, exclusively transferred DLPack
    /// CPU lease for writable, aligned, in-bounds strided data with valid
    /// dtype, dimensions, offset and strides. Its producer must allow PyTorch
    /// access and keep all metadata, storage and deleter code alive until
    /// release. The deleter must be thread-safe and must never throw or
    /// unwind. Synchronize all other users. Never pass a Python capsule
    /// pointer, a versioned struct, or an already consumed lease.
    pub unsafe fn from_raw(ptr: NonNull<c_void>) -> Self {
        Self(ptr)
    }

    /// Transfer the lease to an external consumer. That consumer must
    /// eventually invoke the DLPack deleter exactly once when present.
    pub fn into_raw(self) -> NonNull<c_void> {
        let ptr = self.0;
        std::mem::forget(self);
        ptr
    }

    /// Consume the lease once. An unsuccessful conversion also releases it.
    pub fn into_tensor(self) -> Result<Tensor> {
        // SAFETY: both constructors guarantee a valid transferred lease.
        // rt_dl_import assumes ownership on entry, including failures.
        let ptr = unsafe { rt_dl_import(self.into_raw().as_ptr()) };
        if ptr.is_null() {
            return Err(invalid("cannot import CPU DLPack tensor"));
        }
        // SAFETY: a new heap at::Tensor, now owned solely by tch.
        Ok(unsafe { Tensor::from_ptr(ptr) })
    }
}
impl Drop for DlPack {
    fn drop(&mut self) {
        // SAFETY: ownership transfers suppress this destructor.
        unsafe { rt_dl_drop(self.0.as_ptr()) }
    }
}

/// A trusted, single-input CPU AOTInductor package compiled by PyTorch 2.13.0.
///
/// This loads native machine code. A portable exported PT2 graph instead uses
/// [`crate::deployment::Model::load_pt2`]. The two formats can share a suffix.
///
/// ```no_run
/// use rusttorch::{Tensor, deployment::AotiModel};
/// // SAFETY: built locally by tests/native-runtime/export_square.py.
/// let mut square = unsafe { AotiModel::load("square.pt2", &[3])? };
/// let output = square.run(&Tensor::from_slice(&[-2_f32, 1., 0.]))?;
/// assert_eq!(output.double_value(&[0]), 4.);
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub struct AotiModel {
    handle: NonNull<c_void>,
    shape: Vec<i64>,
}
impl AotiModel {
    /// Load the default `model` entry. Empty dimensions and more than 64
    /// axes are rejected. The input must fit the default tensor budget.
    ///
    /// # Safety
    ///
    /// The archive, all loaded libraries and their dependencies must be
    /// trusted, immutable during use and built for this exact runtime and
    /// processor. The caller must verify the model accepts one contiguous
    /// CPU Float32 tensor of **exactly** `shape` for all input values and
    /// returns one dense CPU Float32 tensor. A false signature can cause
    /// invalid native memory accesses before any runtime check can intervene.
    pub unsafe fn load(path: impl AsRef<Path>, shape: &[i64]) -> Result<Self> {
        if shape.len() > 64 || shape.iter().any(|d| *d <= 0) || !path.as_ref().is_file() {
            return Err(invalid(
                "expected a compiled package file and positive static dimensions",
            ));
        }
        let dims = shape
            .iter()
            .map(|&d| usize::try_from(d).map_err(|_| invalid("input dimension overflow")))
            .collect::<Result<Vec<_>>>()?;
        ResourceLimits::default().tensor_elements(&dims)?;
        let path = native_path(path.as_ref())?;
        // SAFETY: trusted package per caller contract. The loader copies
        // the name and owns its runtime resources until rt_package_drop.
        let handle = unsafe { rt_load_package(path.as_ptr()) };
        Ok(Self {
            handle: NonNull::new(handle)
                .ok_or_else(|| invalid("AOTInductor package load failed"))?,
            shape: shape.to_vec(),
        })
    }
    /// Validate the tensor, run inference and return an independent copy.
    /// Input strides may differ. Gradient-tracked arguments are rejected.
    pub fn run(&mut self, input: &Tensor) -> Result<Tensor> {
        // SAFETY: the live exclusive loader and input/shape are borrowed
        // until return. C++ checks dtype, shape and device before execution.
        let ptr = unsafe {
            rt_package_run(
                self.handle.as_ptr(),
                input.as_ptr(),
                self.shape.as_ptr(),
                self.shape.len(),
            )
        };
        if ptr.is_null() {
            return Err(invalid("invalid AOTInductor input or execution failed"));
        }
        // SAFETY: C++ returns an independent owned heap at::Tensor.
        Ok(unsafe { Tensor::from_ptr(ptr) })
    }
}
impl Drop for AotiModel {
    fn drop(&mut self) {
        // SAFETY: this object uniquely owns the successful loader allocation.
        unsafe { rt_package_drop(self.handle.as_ptr()) }
    }
}

/// Native c10d file rendezvous for trusted peers on a locking filesystem.
///
/// Choose a new path in a private directory for each run. Peers must agree
/// on worker count. Never reuse a stale file or modify it outside c10d.
/// The timeout controls missing keys. It cannot interrupt filesystem I/O.
/// Values up to 1 MiB are intended for control messages, not model tensors.
///
/// ```no_run
/// use rusttorch::distributed::FileStore;
/// use std::time::Duration;
/// let mut store = FileStore::open("new-session.store", 2, Duration::from_secs(5))?;
/// store.set("rank0", b"ready")?;
/// let peer = store.get("rank1")?;
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub struct FileStore(NonNull<c_void>);
impl FileStore {
    const LIMIT: usize = 1 << 20;
    /// Open or join a c10d store. Specify 1 ms to one day and a positive
    /// number of participants. Fractional milliseconds are rounded down.
    pub fn open(path: impl AsRef<Path>, workers: i32, timeout: Duration) -> Result<Self> {
        if workers < 1 || !(1..=86400000).contains(&timeout.as_millis()) {
            return Err(invalid("invalid worker count or store timeout"));
        }
        let path = native_path(path.as_ref())?;
        // SAFETY: path valid through construction. Native code copies it.
        let ptr = unsafe { rt_store_open(path.as_ptr(), workers, timeout.as_millis() as i64) };
        NonNull::new(ptr)
            .map(Self)
            .ok_or_else(|| invalid("c10d FileStore creation failed"))
    }
    fn key(key: &str) -> Result<CString> {
        if key.is_empty() || key.len() > 4096 {
            return Err(invalid("expected 1..=4096 key bytes"));
        }
        CString::new(key).map_err(|_| invalid("NUL in store key"))
    }
    /// Set a byte value. Do not mix byte and counter operations on one key.
    pub fn set(&mut self, key: &str, value: &[u8]) -> Result<()> {
        if value.len() > Self::LIMIT {
            return Err(invalid("store value exceeds 1 MiB"));
        }
        let key = Self::key(key)?;
        // SAFETY: exclusive handle, key and slice remain valid through call.
        check(
            unsafe { rt_store_set(self.0.as_ptr(), key.as_ptr(), value.as_ptr(), value.len()) },
            "c10d FileStore set failed",
        )
    }
    /// Wait for a value up to the configured native timeout.
    pub fn get(&mut self, key: &str) -> Result<Vec<u8>> {
        let key = Self::key(key)?;
        let mut bytes = vec![0; Self::LIMIT];
        // SAFETY: native code checks capacity before writing. No pointers escape.
        let n = unsafe {
            rt_store_get(
                self.0.as_ptr(),
                key.as_ptr(),
                bytes.as_mut_ptr(),
                bytes.len(),
            )
        };
        if n < 0 {
            return Err(invalid("c10d FileStore read failed, expired or oversized"));
        }
        bytes.truncate(n as usize);
        Ok(bytes)
    }
    /// Atomically increment a counter across peers, creating it from zero.
    /// All participants must keep the sum within the signed 64-bit range.
    pub fn add(&mut self, key: &str, n: i64) -> Result<i64> {
        let key = Self::key(key)?;
        let mut value = 0;
        // SAFETY: exclusive handle, native output is one writable i64.
        check(
            unsafe { rt_store_add(self.0.as_ptr(), key.as_ptr(), n, &mut value) },
            "c10d FileStore counter failed",
        )?;
        Ok(value)
    }
}
impl Drop for FileStore {
    fn drop(&mut self) {
        // SAFETY: unique owner of the native intrusive_ptr wrapper.
        unsafe { rt_store_drop(self.0.as_ptr()) }
    }
}
