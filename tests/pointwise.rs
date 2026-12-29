//! Compare both the functional interface and native tensor methods.
use rusttorch::{Device, Kind, Result, RustTorchError, Tensor};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::env;

fn observe<E: Into<RustTorchError>>(
    device: Device,
    name: &str,
    binary: bool,
    differentiate: bool,
    operation: impl FnOnce(&Tensor, &Tensor) -> std::result::Result<Tensor, E>,
) -> Result<Value> {
    let high = matches!(name, "acosh" | "arccosh" | "special.zeta");
    let base = Tensor::from_slice(&[0.125_f32, 0.25, 0.375, 0.5, 0.625, 0.875]);
    let base = if high { base.f_add_scalar(2.)? } else { base };
    let x = base
        .to_device(device)
        .view([2, 3])
        .transpose(0, 1)
        .set_requires_grad(true);
    let y = Tensor::from_slice(&[0.35_f32, 0.65])
        .to_device(device)
        .set_requires_grad(true);
    let result = operation(&x, &y).map_err(Into::into)?;
    assert_eq!(result.size(), [3, 2], "{name}");
    assert_eq!(result.device(), device);
    assert_eq!(result.kind(), Kind::Float);
    let mut tensors = vec![("output", &result)];
    let gx;
    let gy;
    if differentiate {
        result.f_square()?.f_sum(Kind::Float)?.f_backward()?;
        gx = x.grad();
        tensors.push(("dx", &gx));
        if binary {
            gy = y.grad();
            tensors.push(("dy", &gy));
        }
    }
    let mut shapes = json!({});
    let mut strides = json!({});
    let mut values = json!({});
    for (key, t) in tensors {
        assert!(t.defined());
        assert_eq!(t.device(), device);
        assert_eq!(t.kind(), Kind::Float);
        shapes[key] = json!(t.size());
        strides[key] = json!(t.stride());
        let data = Vec::<f32>::try_from(t.to_device(Device::Cpu).reshape([-1]))?;
        assert!(data.iter().all(|n| n.is_finite()), "{name} {key}");
        values[key] = json!(data);
    }
    let device = match device {
        Device::Cpu => "cpu",
        Device::Cuda(0) => "cuda",
        Device::Mps => "mps",
        _ => unreachable!(),
    };
    Ok(json!({"device":device,"dtype":"float32","layout":"strided",
        "metadata":{"shapes":shapes,"strides":strides,"requires_grad":result.requires_grad()},
        "values":values}))
}

#[test]
fn paired_pointwise_operations() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let device = match env::var("RUSTTORCH_BEHAVIOR_DEVICE").as_deref() {
        Ok("cpu") | Err(env::VarError::NotPresent) => Device::Cpu,
        Ok("mps") => Device::Mps,
        Ok("cuda") => Device::Cuda(0),
        _ => panic!("invalid qualification device"),
    };
    let requested = env::var("RUSTTORCH_BEHAVIOR_CASES")
        .ok()
        .map(|s| serde_json::from_str::<BTreeSet<String>>(&s))
        .transpose()?;
    let mut observations = BTreeMap::new();
    macro_rules! evaluate {
        ($name:literal,$binary:expr,$backward:literal,$apply:expr) => {{
            let key = $name.replace('_', "-");
            if requested.as_ref().is_none_or(|ids| ids.contains(&key)) {
                let name = $name.splitn(3, '.').nth(2).unwrap();
                let result = observe(device, name, $binary, $backward, $apply)?;
                assert!(observations.insert(key, result).is_none());
            }
        }};
    }
    macro_rules! unary {
        ($name:literal, $backward:literal, $f:path) => {
            evaluate!($name, false, $backward, |x, _| $f(x));
        };
    }
    macro_rules! binary {
        ($name:literal, $backward:literal, $f:path) => {
            evaluate!($name, true, $backward, $f);
        };
    }
    unary!("pointwise.function.abs", true, rusttorch::ops::abs);
    unary!("pointwise.method.abs", true, rusttorch::Tensor::f_abs);
    unary!(
        "pointwise.function.absolute",
        true,
        rusttorch::ops::absolute
    );
    unary!(
        "pointwise.method.absolute",
        true,
        rusttorch::Tensor::f_absolute
    );
    unary!("pointwise.function.acos", true, rusttorch::ops::acos);
    unary!("pointwise.method.acos", true, rusttorch::Tensor::f_acos);
    unary!("pointwise.function.acosh", true, rusttorch::ops::acosh);
    unary!("pointwise.method.acosh", true, rusttorch::Tensor::f_acosh);
    unary!("pointwise.function.angle", true, rusttorch::ops::angle);
    unary!("pointwise.method.angle", true, rusttorch::Tensor::f_angle);
    unary!("pointwise.function.arccos", true, rusttorch::ops::arccos);
    unary!("pointwise.method.arccos", true, rusttorch::Tensor::f_arccos);
    unary!("pointwise.function.arccosh", true, rusttorch::ops::arccosh);
    unary!(
        "pointwise.method.arccosh",
        true,
        rusttorch::Tensor::f_arccosh
    );
    unary!("pointwise.function.arcsin", true, rusttorch::ops::arcsin);
    unary!("pointwise.method.arcsin", true, rusttorch::Tensor::f_arcsin);
    unary!("pointwise.function.arcsinh", true, rusttorch::ops::arcsinh);
    unary!(
        "pointwise.method.arcsinh",
        true,
        rusttorch::Tensor::f_arcsinh
    );
    unary!("pointwise.function.arctan", true, rusttorch::ops::arctan);
    unary!("pointwise.method.arctan", true, rusttorch::Tensor::f_arctan);
    unary!("pointwise.function.arctanh", true, rusttorch::ops::arctanh);
    unary!(
        "pointwise.method.arctanh",
        true,
        rusttorch::Tensor::f_arctanh
    );
    unary!("pointwise.function.asin", true, rusttorch::ops::asin);
    unary!("pointwise.method.asin", true, rusttorch::Tensor::f_asin);
    unary!("pointwise.function.asinh", true, rusttorch::ops::asinh);
    unary!("pointwise.method.asinh", true, rusttorch::Tensor::f_asinh);
    unary!("pointwise.function.atan", true, rusttorch::ops::atan);
    unary!("pointwise.method.atan", true, rusttorch::Tensor::f_atan);
    unary!("pointwise.function.atanh", true, rusttorch::ops::atanh);
    unary!("pointwise.method.atanh", true, rusttorch::Tensor::f_atanh);
    unary!("pointwise.function.ceil", true, rusttorch::ops::ceil);
    unary!("pointwise.method.ceil", true, rusttorch::Tensor::f_ceil);
    unary!("pointwise.function.conj", true, rusttorch::ops::conj);
    unary!("pointwise.method.conj", true, rusttorch::Tensor::f_conj);
    unary!(
        "pointwise.function.conj_physical",
        true,
        rusttorch::ops::conj_physical
    );
    unary!(
        "pointwise.method.conj_physical",
        true,
        rusttorch::Tensor::f_conj_physical
    );
    unary!("pointwise.function.cos", true, rusttorch::ops::cos);
    unary!("pointwise.method.cos", true, rusttorch::Tensor::f_cos);
    unary!("pointwise.function.cosh", true, rusttorch::ops::cosh);
    unary!("pointwise.method.cosh", true, rusttorch::Tensor::f_cosh);
    unary!("pointwise.function.deg2rad", true, rusttorch::ops::deg2rad);
    unary!(
        "pointwise.method.deg2rad",
        true,
        rusttorch::Tensor::f_deg2rad
    );
    unary!("pointwise.function.digamma", true, rusttorch::ops::digamma);
    unary!(
        "pointwise.method.digamma",
        true,
        rusttorch::Tensor::f_digamma
    );
    unary!("pointwise.function.erf", true, rusttorch::ops::erf);
    unary!("pointwise.method.erf", true, rusttorch::Tensor::f_erf);
    unary!("pointwise.function.erfc", true, rusttorch::ops::erfc);
    unary!("pointwise.method.erfc", true, rusttorch::Tensor::f_erfc);
    unary!("pointwise.function.erfinv", true, rusttorch::ops::erfinv);
    unary!("pointwise.method.erfinv", true, rusttorch::Tensor::f_erfinv);
    unary!("pointwise.function.exp", true, rusttorch::ops::exp);
    unary!("pointwise.method.exp", true, rusttorch::Tensor::f_exp);
    unary!("pointwise.function.exp2", true, rusttorch::ops::exp2);
    unary!("pointwise.function.expm1", true, rusttorch::ops::expm1);
    unary!("pointwise.method.expm1", true, rusttorch::Tensor::f_expm1);
    unary!("pointwise.function.fix", true, rusttorch::ops::fix);
    unary!("pointwise.method.fix", true, rusttorch::Tensor::f_fix);
    unary!("pointwise.function.floor", true, rusttorch::ops::floor);
    unary!("pointwise.method.floor", true, rusttorch::Tensor::f_floor);
    unary!("pointwise.function.frac", true, rusttorch::ops::frac);
    unary!("pointwise.method.frac", true, rusttorch::Tensor::f_frac);
    unary!("pointwise.function.i0", true, rusttorch::ops::i0);
    unary!("pointwise.method.i0", true, rusttorch::Tensor::f_i0);
    unary!("pointwise.function.lgamma", true, rusttorch::ops::lgamma);
    unary!("pointwise.method.lgamma", true, rusttorch::Tensor::f_lgamma);
    unary!("pointwise.function.log", true, rusttorch::ops::log);
    unary!("pointwise.method.log", true, rusttorch::Tensor::f_log);
    unary!("pointwise.function.log10", true, rusttorch::ops::log10);
    unary!("pointwise.method.log10", true, rusttorch::Tensor::f_log10);
    unary!("pointwise.function.log1p", true, rusttorch::ops::log1p);
    unary!("pointwise.method.log1p", true, rusttorch::Tensor::f_log1p);
    unary!("pointwise.function.log2", true, rusttorch::ops::log2);
    unary!("pointwise.method.log2", true, rusttorch::Tensor::f_log2);
    unary!("pointwise.function.neg", true, rusttorch::ops::neg);
    unary!("pointwise.method.neg", true, rusttorch::Tensor::f_neg);
    unary!(
        "pointwise.function.negative",
        true,
        rusttorch::ops::negative
    );
    unary!(
        "pointwise.method.negative",
        true,
        rusttorch::Tensor::f_negative
    );
    unary!(
        "pointwise.function.positive",
        true,
        rusttorch::ops::positive
    );
    unary!(
        "pointwise.method.positive",
        true,
        rusttorch::Tensor::f_positive
    );
    unary!("pointwise.function.rad2deg", true, rusttorch::ops::rad2deg);
    unary!(
        "pointwise.method.rad2deg",
        true,
        rusttorch::Tensor::f_rad2deg
    );
    unary!("pointwise.function.real", true, rusttorch::ops::real);
    unary!("pointwise.method.real", true, rusttorch::Tensor::f_real);
    unary!(
        "pointwise.function.reciprocal",
        true,
        rusttorch::ops::reciprocal
    );
    unary!(
        "pointwise.method.reciprocal",
        true,
        rusttorch::Tensor::f_reciprocal
    );
    unary!("pointwise.function.round", true, rusttorch::ops::round);
    unary!("pointwise.method.round", true, rusttorch::Tensor::f_round);
    unary!("pointwise.function.rsqrt", true, rusttorch::ops::rsqrt);
    unary!("pointwise.method.rsqrt", true, rusttorch::Tensor::f_rsqrt);
    unary!("pointwise.function.sgn", true, rusttorch::ops::sgn);
    unary!("pointwise.method.sgn", true, rusttorch::Tensor::f_sgn);
    unary!("pointwise.function.sigmoid", true, rusttorch::ops::sigmoid);
    unary!(
        "pointwise.method.sigmoid",
        true,
        rusttorch::Tensor::f_sigmoid
    );
    unary!("pointwise.function.sign", true, rusttorch::ops::sign);
    unary!("pointwise.method.sign", true, rusttorch::Tensor::f_sign);
    unary!("pointwise.function.sin", true, rusttorch::ops::sin);
    unary!("pointwise.method.sin", true, rusttorch::Tensor::f_sin);
    unary!("pointwise.function.sinc", true, rusttorch::ops::sinc);
    unary!("pointwise.method.sinc", true, rusttorch::Tensor::f_sinc);
    unary!("pointwise.function.sinh", true, rusttorch::ops::sinh);
    unary!("pointwise.method.sinh", true, rusttorch::Tensor::f_sinh);
    unary!("pointwise.function.sqrt", true, rusttorch::ops::sqrt);
    unary!("pointwise.method.sqrt", true, rusttorch::Tensor::f_sqrt);
    unary!("pointwise.function.square", true, rusttorch::ops::square);
    unary!("pointwise.method.square", true, rusttorch::Tensor::f_square);
    unary!("pointwise.function.tan", true, rusttorch::ops::tan);
    unary!("pointwise.method.tan", true, rusttorch::Tensor::f_tan);
    unary!("pointwise.function.tanh", true, rusttorch::ops::tanh);
    unary!("pointwise.method.tanh", true, rusttorch::Tensor::f_tanh);
    unary!("pointwise.function.trunc", true, rusttorch::ops::trunc);
    unary!("pointwise.method.trunc", true, rusttorch::Tensor::f_trunc);
    binary!("pointwise.function.add", true, rusttorch::ops::add);
    binary!("pointwise.method.add", true, rusttorch::Tensor::f_add);
    binary!("pointwise.function.arctan2", true, rusttorch::ops::arctan2);
    binary!(
        "pointwise.method.arctan2",
        true,
        rusttorch::Tensor::f_arctan2
    );
    binary!("pointwise.function.atan2", true, rusttorch::ops::atan2);
    binary!("pointwise.method.atan2", true, rusttorch::Tensor::f_atan2);
    binary!(
        "pointwise.function.copysign",
        true,
        rusttorch::ops::copysign
    );
    binary!(
        "pointwise.method.copysign",
        true,
        rusttorch::Tensor::f_copysign
    );
    binary!("pointwise.function.div", true, rusttorch::ops::div);
    binary!("pointwise.method.div", true, rusttorch::Tensor::f_div);
    binary!("pointwise.function.divide", true, rusttorch::ops::divide);
    binary!("pointwise.method.divide", true, rusttorch::Tensor::f_divide);
    binary!(
        "pointwise.function.floor_divide",
        false,
        rusttorch::ops::floor_divide
    );
    binary!(
        "pointwise.method.floor_divide",
        false,
        rusttorch::Tensor::f_floor_divide
    );
    binary!("pointwise.function.fmax", true, rusttorch::ops::fmax);
    binary!("pointwise.method.fmax", true, rusttorch::Tensor::f_fmax);
    binary!("pointwise.function.fmin", true, rusttorch::ops::fmin);
    binary!("pointwise.method.fmin", true, rusttorch::Tensor::f_fmin);
    binary!("pointwise.function.hypot", true, rusttorch::ops::hypot);
    binary!("pointwise.method.hypot", true, rusttorch::Tensor::f_hypot);
    binary!("pointwise.function.igamma", false, rusttorch::ops::igamma);
    binary!(
        "pointwise.method.igamma",
        false,
        rusttorch::Tensor::f_igamma
    );
    binary!("pointwise.function.igammac", false, rusttorch::ops::igammac);
    binary!(
        "pointwise.method.igammac",
        false,
        rusttorch::Tensor::f_igammac
    );
    binary!(
        "pointwise.function.logaddexp",
        true,
        rusttorch::ops::logaddexp
    );
    binary!(
        "pointwise.method.logaddexp",
        true,
        rusttorch::Tensor::f_logaddexp
    );
    binary!(
        "pointwise.function.logaddexp2",
        true,
        rusttorch::ops::logaddexp2
    );
    binary!(
        "pointwise.method.logaddexp2",
        true,
        rusttorch::Tensor::f_logaddexp2
    );
    binary!("pointwise.function.maximum", true, rusttorch::ops::maximum);
    binary!(
        "pointwise.method.maximum",
        true,
        rusttorch::Tensor::f_maximum
    );
    binary!("pointwise.function.minimum", true, rusttorch::ops::minimum);
    binary!(
        "pointwise.method.minimum",
        true,
        rusttorch::Tensor::f_minimum
    );
    binary!("pointwise.function.mul", true, rusttorch::ops::mul);
    binary!("pointwise.method.mul", true, rusttorch::Tensor::f_mul);
    binary!(
        "pointwise.function.multiply",
        true,
        rusttorch::ops::multiply
    );
    binary!(
        "pointwise.method.multiply",
        true,
        rusttorch::Tensor::f_multiply
    );
    binary!(
        "pointwise.function.nextafter",
        true,
        rusttorch::ops::nextafter
    );
    binary!(
        "pointwise.method.nextafter",
        true,
        rusttorch::Tensor::f_nextafter
    );
    binary!("pointwise.function.pow", true, rusttorch::ops::pow);
    binary!("pointwise.method.pow", true, rusttorch::Tensor::f_pow);
    binary!("pointwise.function.sub", true, rusttorch::ops::sub);
    binary!("pointwise.method.sub", true, rusttorch::Tensor::f_sub);
    binary!(
        "pointwise.function.subtract",
        true,
        rusttorch::ops::subtract
    );
    binary!(
        "pointwise.method.subtract",
        true,
        rusttorch::Tensor::f_subtract
    );
    binary!(
        "pointwise.function.true_divide",
        true,
        rusttorch::ops::true_divide
    );
    binary!(
        "pointwise.method.true_divide",
        true,
        rusttorch::Tensor::f_true_divide
    );
    binary!("pointwise.function.xlogy", true, rusttorch::ops::xlogy);
    binary!("pointwise.method.xlogy", true, rusttorch::Tensor::f_xlogy);
    unary!(
        "pointwise.function.special.bessel_j0",
        false,
        rusttorch::ops::special::bessel_j0
    );
    unary!(
        "pointwise.function.special.bessel_j1",
        false,
        rusttorch::ops::special::bessel_j1
    );
    unary!(
        "pointwise.function.special.bessel_y0",
        false,
        rusttorch::ops::special::bessel_y0
    );
    unary!(
        "pointwise.function.special.bessel_y1",
        false,
        rusttorch::ops::special::bessel_y1
    );
    unary!(
        "pointwise.function.special.digamma",
        true,
        rusttorch::ops::special::digamma
    );
    unary!(
        "pointwise.function.special.entr",
        true,
        rusttorch::ops::special::entr
    );
    unary!(
        "pointwise.function.special.erf",
        true,
        rusttorch::ops::special::erf
    );
    unary!(
        "pointwise.function.special.erfc",
        true,
        rusttorch::ops::special::erfc
    );
    unary!(
        "pointwise.function.special.erfcx",
        true,
        rusttorch::ops::special::erfcx
    );
    unary!(
        "pointwise.function.special.erfinv",
        true,
        rusttorch::ops::special::erfinv
    );
    unary!(
        "pointwise.function.special.exp2",
        true,
        rusttorch::ops::special::exp2
    );
    unary!(
        "pointwise.function.special.expit",
        true,
        rusttorch::ops::special::expit
    );
    unary!(
        "pointwise.function.special.expm1",
        true,
        rusttorch::ops::special::expm1
    );
    unary!(
        "pointwise.function.special.gammaln",
        true,
        rusttorch::ops::special::gammaln
    );
    unary!(
        "pointwise.function.special.i0",
        true,
        rusttorch::ops::special::i0
    );
    unary!(
        "pointwise.function.special.i0e",
        true,
        rusttorch::ops::special::i0e
    );
    unary!(
        "pointwise.function.special.i1",
        true,
        rusttorch::ops::special::i1
    );
    unary!(
        "pointwise.function.special.i1e",
        true,
        rusttorch::ops::special::i1e
    );
    unary!(
        "pointwise.function.special.log1p",
        true,
        rusttorch::ops::special::log1p
    );
    unary!(
        "pointwise.function.special.log_ndtr",
        true,
        rusttorch::ops::special::log_ndtr
    );
    unary!(
        "pointwise.function.special.modified_bessel_i0",
        false,
        rusttorch::ops::special::modified_bessel_i0
    );
    unary!(
        "pointwise.function.special.modified_bessel_i1",
        false,
        rusttorch::ops::special::modified_bessel_i1
    );
    unary!(
        "pointwise.function.special.modified_bessel_k0",
        false,
        rusttorch::ops::special::modified_bessel_k0
    );
    unary!(
        "pointwise.function.special.modified_bessel_k1",
        false,
        rusttorch::ops::special::modified_bessel_k1
    );
    unary!(
        "pointwise.function.special.ndtr",
        true,
        rusttorch::ops::special::ndtr
    );
    unary!(
        "pointwise.function.special.ndtri",
        true,
        rusttorch::ops::special::ndtri
    );
    unary!(
        "pointwise.function.special.psi",
        true,
        rusttorch::ops::special::psi
    );
    unary!(
        "pointwise.function.special.sinc",
        true,
        rusttorch::ops::special::sinc
    );
    binary!(
        "pointwise.function.special.gammainc",
        false,
        rusttorch::ops::special::gammainc
    );
    binary!(
        "pointwise.function.special.gammaincc",
        false,
        rusttorch::ops::special::gammaincc
    );
    binary!(
        "pointwise.function.special.xlog1py",
        true,
        rusttorch::ops::special::xlog1py
    );
    binary!(
        "pointwise.function.special.xlogy",
        true,
        rusttorch::ops::special::xlogy
    );
    binary!(
        "pointwise.function.special.zeta",
        false,
        rusttorch::ops::special::zeta
    );

    if let Some(ids) = requested {
        assert_eq!(ids, observations.keys().cloned().collect());
    }
    if let Some(path) = env::var_os("RUSTTORCH_BEHAVIOR_OUTPUT") {
        std::fs::write(path, serde_json::to_vec(&observations)?)?;
    }
    Ok(())
}

#[test]
fn pointwise_preserves_domains_broadcasting_and_native_errors() -> Result<()> {
    use rusttorch::ops;
    let x = Tensor::from_slice(&[-1_f64, 0., 1.]);
    let logs = ops::log(&x)?;
    assert!(logs.double_value(&[0]).is_nan());
    assert_eq!(logs.double_value(&[1]), f64::NEG_INFINITY);
    assert_eq!(logs.double_value(&[2]), 0.);
    let empty = Tensor::zeros([0, 3], (Kind::Double, Device::Cpu));
    let out = ops::add(&empty, &x)?;
    assert_eq!(out.size(), [0, 3]);
    assert_eq!(out.kind(), Kind::Double);
    assert!(ops::sqrt(&Tensor::new()).is_err());
    assert!(ops::add(&x, &Tensor::new()).is_err());
    assert!(ops::mul(&x, &x.narrow(0, 0, 2)).is_err());
    let ints = Tensor::from_slice(&[1_i64, 2, 3]);
    assert_eq!(ops::div(&ints, &ints)?.kind(), Kind::Float);
    assert_eq!(ops::add(&x, &ints)?.kind(), Kind::Double);
    Ok(())
}
