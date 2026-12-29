//! Native tensor callbacks. See callbacks.cpp for the matching ABI.
use super::{check, invalid};
use crate::{Result, Tensor};
use std::ffi::{CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::NonNull;
use torch_sys::C_tensor;

type Invoke =
    unsafe extern "C" fn(*mut c_void, *const C_tensor, *const C_tensor, *mut C_tensor) -> i32;
type Release = unsafe extern "C" fn(*mut c_void);
type Function = dyn Fn(&Tensor, Option<&Tensor>) -> Result<Tensor> + Send + Sync;
struct Callback(Box<Function>);
fn context(
    f: impl Fn(&Tensor, Option<&Tensor>) -> Result<Tensor> + Send + Sync + 'static,
) -> *mut c_void {
    Box::into_raw(Box::new(Callback(Box::new(f)))).cast()
}

unsafe extern "C" {
    fn rt_callback_result(out: *mut C_tensor, value: *const C_tensor) -> i32;
    fn rt_register_hook(
        ctx: *mut c_void,
        run: Invoke,
        drop: Release,
        input: *const C_tensor,
    ) -> *mut c_void;
    fn rt_remove_hook(ptr: *mut c_void) -> i32;
    fn rt_drop_hook(ptr: *mut c_void);
    fn rt_backward(
        ctx: *mut c_void,
        run: Invoke,
        drop: Release,
        input: *const C_tensor,
        value: *const C_tensor,
    ) -> *mut C_tensor;
    fn rt_register_unary(
        ctx: *mut c_void,
        run: Invoke,
        drop: Release,
        name: *const c_char,
    ) -> *mut c_void;
    fn rt_call_unary(handle: *mut c_void, input: *const C_tensor) -> *mut C_tensor;
    fn rt_drop_unary(ptr: *mut c_void);
}
unsafe extern "C" fn invoke(
    ctx: *mut c_void,
    value: *const C_tensor,
    saved: *const C_tensor,
    out: *mut C_tensor,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: C++ holds an owning shared_ptr during invocation and
        // supplies live at::Tensor objects. Shallow copies have their own
        // tch handles, so Rust cannot destroy the C++ caller's handles.
        let (function, value, saved) = unsafe {
            (
                &*ctx.cast::<Callback>(),
                Tensor::clone_from_ptr(value.cast_mut()),
                (!saved.is_null()).then(|| Tensor::clone_from_ptr(saved.cast_mut())),
            )
        };
        let Ok(result) = (function.0)(&value, saved.as_ref()) else {
            return -1;
        };
        // SAFETY: out denotes a live writable at::Tensor. Native assignment
        // retains the result before the Rust handle is dropped.
        unsafe { rt_callback_result(out, result.as_ptr()) }
    }))
    .unwrap_or_else(|payload| {
        // A panic payload can itself panic in Drop. Do not let a second
        // unwind reach the native stack.
        discard_panic(payload);
        -1
    })
}
unsafe extern "C" fn release(ctx: *mut c_void) {
    if let Err(payload) = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: only the final C++ owner invokes this deleter, even
        // on a failed registration. ctx is the original thin Box pointer.
        unsafe { drop(Box::from_raw(ctx.cast::<Callback>())) }
    })) {
        discard_panic(payload);
    }
}

fn discard_panic(payload: Box<dyn std::any::Any + Send>) {
    if let Err(second) = catch_unwind(AssertUnwindSafe(|| drop(payload))) {
        std::mem::forget(second);
    }
}

/// A native gradient hook. Drop the handle to unregister it or use
/// [`GradientHook::remove`] to check for a removal error.
pub struct GradientHook(NonNull<c_void>);
impl GradientHook {
    /// Unregister this hook. Removing an already removed hook is harmless.
    pub fn remove(&mut self) -> Result<()> {
        // SAFETY: this wrapper owns the live Hook until Drop.
        check(
            unsafe { rt_remove_hook(self.0.as_ptr()) },
            "cannot remove tensor hook",
        )
    }
}
impl Drop for GradientHook {
    fn drop(&mut self) {
        // SAFETY: final owner, only released once. The native wrapper
        // retains the tensor and unregisters a still-active hook.
        unsafe { rt_drop_hook(self.0.as_ptr()) }
    }
}

/// Register a gradient replacement on a tensor requiring gradients.
///
/// Return a new gradient matching the shape, device and dtype. Do not mutate
/// the argument, retain a reference to the hooked graph or modify hooks
/// during backward. Native engine threads may invoke the closure. An error
/// or unwinding panic causes the fallible backward call to fail.
///
/// ```
/// use rusttorch::{Tensor, autograd::register_hook};
/// let x=Tensor::from(2_f32).set_requires_grad(true);
/// // SAFETY: this graph is private, with hook changes outside backward.
/// let mut hook=unsafe { register_hook(&x, |g| Ok(g.f_neg()?))? };
/// x.f_square()?.f_backward()?;
/// assert_eq!(x.grad().double_value(&[]),-4.);
/// hook.remove()?;
/// # Ok::<(),rusttorch::RustTorchError>(())
/// ```
///
/// # Safety
///
/// Serialize installation, removal and handle drop with all backward passes
/// and hook mutations involving this tensor, including through shallow
/// aliases. Never remove a hook from a running callback.
pub unsafe fn register_hook(
    input: &Tensor,
    hook: impl Fn(&Tensor) -> Result<Tensor> + Send + Sync + 'static,
) -> Result<GradientHook> {
    let ctx = context(move |g, _| hook(g));
    // SAFETY: the callee takes ownership of ctx on all paths. The borrowed
    // input remains valid until C++ retains its own tensor reference.
    let ptr = unsafe { rt_register_hook(ctx, invoke, release, input.as_ptr()) };
    NonNull::new(ptr)
        .map(GradientHook)
        .ok_or_else(|| invalid("gradient hook registration failed"))
}

/// Attach a custom vector-Jacobian product to one real input and a
/// precomputed real output on the same device. The result is a detached
/// copy of the value with a new backward edge to `input` alone.
///
/// The closure receives the saved input and the upstream gradient. Return
/// a tensor matching the input. Avoid retaining the graph in the closure.
/// Use a fallible backward call so failed callbacks can be reported.
///
/// ```
/// use rusttorch::{Tensor, autograd::custom_backward};
/// let x=Tensor::from(1.7_f64).set_requires_grad(true);
/// let y=custom_backward(&x, &x.f_round()?, |_,g| Ok(g.shallow_clone()))?;
/// y.f_backward()?;
/// assert_eq!(x.grad().double_value(&[]),1.);
/// # Ok::<(),rusttorch::RustTorchError>(())
/// ```
pub fn custom_backward(
    input: &Tensor,
    value: &Tensor,
    backward: impl Fn(&Tensor, &Tensor) -> Result<Tensor> + Send + Sync + 'static,
) -> Result<Tensor> {
    let ctx = context(move |g, x| backward(x.ok_or_else(|| invalid("input was not saved"))?, g));
    // SAFETY: C++ owns ctx upon entry and saves an independent handle for
    // autograd. Both borrowed tensor pointers live until the call returns.
    let ptr = unsafe { rt_backward(ctx, invoke, release, input.as_ptr(), value.as_ptr()) };
    if ptr.is_null() {
        return Err(invalid("cannot attach backward function"));
    }
    // SAFETY: the non-null pointer is a unique heap at::Tensor.
    Ok(unsafe { Tensor::from_ptr(ptr) })
}

/// A process-wide dispatcher registration with schema
/// `rusttorch::name(Tensor input) -> Tensor`. Drop to unregister.
///
/// Use a unique ASCII identifier and a pure, non-mutating tensor function.
/// RustTorch copies the returned value to avoid aliases. The registration
/// must outlive every user, including compiled graphs. Coordinate changes to
/// the global dispatcher with other threads. This API has no fake kernels,
/// mutation schemas, device overrides or export support.
///
/// ```
/// use rusttorch::{Tensor,UnaryOperator};
/// // SAFETY: this name is private to the example. Only this call uses
/// // it, without graph capture, and it completes before the handle drops.
/// let op=unsafe { UnaryOperator::register("square_demo",|x|Ok(x.f_square()?))? };
/// assert_eq!(op.call(&Tensor::from(3_f32))?.double_value(&[]),9.);
/// # Ok::<(),rusttorch::RustTorchError>(())
/// ```
pub struct UnaryOperator(NonNull<c_void>);
impl UnaryOperator {
    /// Register a named kernel with the LibTorch dispatcher.
    ///
    /// # Safety
    ///
    /// Coordinate registration and drop with every user of this name, including
    /// native code on other threads. Finish all dispatches and release all
    /// cached operator handles before drop, including during unwinding. Never
    /// unregister from a callback. JIT graphs may retain non-owning schema
    /// pointers. Keep the registration for the lifetime of the process if
    /// such graphs or caches can reference it.
    ///
    /// ```compile_fail,E0133
    /// let _ = rusttorch::UnaryOperator::register("example", |x| Ok(x.f_neg()?));
    /// ```
    pub unsafe fn register(
        name: &str,
        kernel: impl Fn(&Tensor) -> Result<Tensor> + Send + Sync + 'static,
    ) -> Result<Self> {
        if name.len() > 128
            || !name.starts_with(|c: char| c.is_ascii_alphabetic())
            || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        {
            return Err(invalid("invalid dispatcher operator name"));
        }
        let name = CString::new(name).map_err(|_| invalid("NUL in name"))?;
        let ctx = context(move |x, _| kernel(x));
        // SAFETY: registration takes ctx even on error and copies the name.
        let ptr = unsafe { rt_register_unary(ctx, invoke, release, name.as_ptr()) };
        NonNull::new(ptr)
            .map(Self)
            .ok_or_else(|| invalid("operator registration failed"))
    }
    /// Resolve and execute the registered op through native dispatch.
    pub fn call(&self, input: &Tensor) -> Result<Tensor> {
        // SAFETY: both registration and input remain live across dispatch.
        let ptr = unsafe { rt_call_unary(self.0.as_ptr(), input.as_ptr()) };
        if ptr.is_null() {
            return Err(invalid("dispatcher call failed"));
        }
        // SAFETY: C++ returned a unique heap at::Tensor to be owned by tch.
        Ok(unsafe { Tensor::from_ptr(ptr) })
    }
}
impl Drop for UnaryOperator {
    fn drop(&mut self) {
        // SAFETY: sole owner of the library wrapper. The registration
        // contract excludes outstanding consumers, including native caches.
        unsafe { rt_drop_unary(self.0.as_ptr()) }
    }
}
