//! Pointwise tensor operations with fallible native dispatch.
//!
//! The binary functions use tensor operands and native broadcasting. Optional
//! parameters use the PyTorch defaults. The output preserves native autograd
//! and dtype behavior. Domain errors can produce NaN or infinity.
//!
//! ```
//! use rusttorch::{Tensor, ops};
//! let x = Tensor::from_slice(&[1_f32, 4., 9.]);
//! let result = ops::add(&ops::sqrt(&x)?, &Tensor::from(1_f32))?;
//! assert_eq!(Vec::<f32>::try_from(result)?, [2., 3., 4.]);
//! # Ok::<(), rusttorch::RustTorchError>(())
//! ```

use crate::{Result, RustTorchError, Tensor};

fn check(input: &Tensor) -> Result<()> {
    if !input.defined() {
        return Err(RustTorchError::InvalidConfiguration {
            field: "input",
            reason: "pointwise operations require defined inputs".into(),
        });
    }
    Ok(())
}

macro_rules! unary {
    ($name:ident, $native:ident) => {
        #[doc = concat!("Apply `", stringify!($name), "` to each element. See the [pointwise example](crate::ops).")]
        pub fn $name(input: &Tensor) -> Result<Tensor> {
            check(input)?;
            Ok(input.$native()?)
        }
    };
}

macro_rules! binary {
    ($name:ident, $native:ident) => {
        #[doc = concat!("Apply `", stringify!($name), "` with broadcasting and default options. See [crate::ops].")]
        pub fn $name(input: &Tensor, other: &Tensor) -> Result<Tensor> {
            check(input)?;
            check(other)?;
            Ok(input.$native(other)?)
        }
    };
}

unary!(abs, f_abs);
unary!(absolute, f_absolute);
unary!(acos, f_acos);
unary!(acosh, f_acosh);
unary!(angle, f_angle);
unary!(arccos, f_arccos);
unary!(arccosh, f_arccosh);
unary!(arcsin, f_arcsin);
unary!(arcsinh, f_arcsinh);
unary!(arctan, f_arctan);
unary!(arctanh, f_arctanh);
unary!(asin, f_asin);
unary!(asinh, f_asinh);
unary!(atan, f_atan);
unary!(atanh, f_atanh);
unary!(ceil, f_ceil);
unary!(conj, f_conj);
unary!(conj_physical, f_conj_physical);
unary!(cos, f_cos);
unary!(cosh, f_cosh);
unary!(deg2rad, f_deg2rad);
unary!(digamma, f_digamma);
unary!(erf, f_erf);
unary!(erfc, f_erfc);
unary!(erfinv, f_erfinv);
unary!(exp, f_exp);
unary!(exp2, f_exp2);
unary!(expm1, f_expm1);
unary!(fix, f_fix);
unary!(floor, f_floor);
unary!(frac, f_frac);
unary!(i0, f_i0);
unary!(lgamma, f_lgamma);
unary!(log, f_log);
unary!(log10, f_log10);
unary!(log1p, f_log1p);
unary!(log2, f_log2);
unary!(neg, f_neg);
unary!(negative, f_negative);
unary!(positive, f_positive);
unary!(rad2deg, f_rad2deg);
unary!(real, f_real);
unary!(reciprocal, f_reciprocal);
unary!(round, f_round);
unary!(rsqrt, f_rsqrt);
unary!(sgn, f_sgn);
unary!(sigmoid, f_sigmoid);
unary!(sign, f_sign);
unary!(sin, f_sin);
unary!(sinc, f_sinc);
unary!(sinh, f_sinh);
unary!(sqrt, f_sqrt);
unary!(square, f_square);
unary!(tan, f_tan);
unary!(tanh, f_tanh);
unary!(trunc, f_trunc);
binary!(add, f_add);
binary!(arctan2, f_arctan2);
binary!(atan2, f_atan2);
binary!(copysign, f_copysign);
binary!(div, f_div);
binary!(divide, f_divide);
binary!(floor_divide, f_floor_divide);
binary!(fmax, f_fmax);
binary!(fmin, f_fmin);
binary!(hypot, f_hypot);
binary!(igamma, f_igamma);
binary!(igammac, f_igammac);
binary!(logaddexp, f_logaddexp);
binary!(logaddexp2, f_logaddexp2);
binary!(maximum, f_maximum);
binary!(minimum, f_minimum);
binary!(mul, f_mul);
binary!(multiply, f_multiply);
binary!(nextafter, f_nextafter);
binary!(pow, f_pow);
binary!(sub, f_sub);
binary!(subtract, f_subtract);
binary!(true_divide, f_true_divide);
binary!(xlogy, f_xlogy);

/// Special functions for densities, tails and related numerical work.
///
/// ```
/// use rusttorch::{Tensor, ops::special};
/// let log_cdf = special::log_ndtr(&Tensor::from(-40_f64))?;
/// assert!(log_cdf.double_value(&[]).is_finite());
/// # Ok::<(), rusttorch::RustTorchError>(())
/// ```
pub mod special {
    use super::*;
    unary!(bessel_j0, f_special_bessel_j0);
    unary!(bessel_j1, f_special_bessel_j1);
    unary!(bessel_y0, f_special_bessel_y0);
    unary!(bessel_y1, f_special_bessel_y1);
    unary!(digamma, f_special_digamma);
    unary!(entr, f_special_entr);
    unary!(erf, f_special_erf);
    unary!(erfc, f_special_erfc);
    unary!(erfcx, f_special_erfcx);
    unary!(erfinv, f_special_erfinv);
    unary!(exp2, f_special_exp2);
    unary!(expit, f_special_expit);
    unary!(expm1, f_special_expm1);
    unary!(gammaln, f_special_gammaln);
    unary!(i0, f_special_i0);
    unary!(i0e, f_special_i0e);
    unary!(i1, f_special_i1);
    unary!(i1e, f_special_i1e);
    unary!(log1p, f_special_log1p);
    unary!(log_ndtr, f_special_log_ndtr);
    unary!(modified_bessel_i0, f_special_modified_bessel_i0);
    unary!(modified_bessel_i1, f_special_modified_bessel_i1);
    unary!(modified_bessel_k0, f_special_modified_bessel_k0);
    unary!(modified_bessel_k1, f_special_modified_bessel_k1);
    unary!(ndtr, f_special_ndtr);
    unary!(ndtri, f_special_ndtri);
    unary!(psi, f_special_psi);
    unary!(sinc, f_special_sinc);
    binary!(gammainc, f_special_gammainc);
    binary!(gammaincc, f_special_gammaincc);
    binary!(xlog1py, f_special_xlog1py);
    binary!(xlogy, f_special_xlogy);
    binary!(zeta, f_special_zeta);
}
