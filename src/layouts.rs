//! Checked frontends for compressed sparse matrices, strided nested tensors,
//! complex views and affine quantization. These call LibTorch kernels.
//!
//! Behavior references PyTorch v2.13.0 (cf30153c4c131c8164ee7798e5022d810682e2cb),
//! torch/sparse/__init__.py, torch/nested/__init__.py and
//! aten/src/ATen/native/native_functions.yaml.

use crate::{Kind, Result, RustTorchError, Tensor, device::ensure_device};

fn invalid(field: &'static str, reason: &str) -> RustTorchError {
    RustTorchError::InvalidConfiguration {
        field,
        reason: reason.into(),
    }
}

fn dense(input: &Tensor) -> Result<Vec<i64>> {
    if !input.defined() || input.is_mkldnn() || input.f_sparse_dim()? != 0 {
        return Err(invalid("input", "expected a defined dense strided tensor"));
    }
    // A native nested tensor does not implement ordinary size metadata.
    Ok(Vec::try_from(input.f_internal_shape_as_tensor()?)?)
}

fn real(input: &Tensor) -> Result<()> {
    if !matches!(input.f_kind()?, Kind::Float | Kind::Double) {
        return Err(invalid("dtype", "expected float32 or float64"));
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Compressed {
    Csr,
    Csc,
    Bsr,
    Bsc,
}

fn compressed_matrix(
    format: Compressed,
    offsets: &Tensor,
    indices: &Tensor,
    values: &Tensor,
    size: [i64; 2],
) -> Result<Tensor> {
    let pointers = dense(offsets)?;
    let positions = dense(indices)?;
    let shape = dense(values)?;
    real(values)?;
    ensure_device("offsets", offsets, values.device())?;
    ensure_device("indices", indices, values.device())?;
    if values.requires_grad() {
        return Err(invalid(
            "values",
            "detach explicitly before compressed construction",
        ));
    }
    if !matches!(indices.f_kind()?, Kind::Int | Kind::Int64)
        || offsets.f_kind()? != indices.f_kind()?
        || pointers.len() != 1
        || positions.len() != 1
        || shape.first() != positions.first()
    {
        return Err(invalid(
            "indices",
            "expected equal integer vector dtypes and one index per entry",
        ));
    }
    let block = match (format, shape.as_slice()) {
        (Compressed::Csr | Compressed::Csc, [_]) => [1, 1],
        (Compressed::Bsr | Compressed::Bsc, [_, h, w]) if *h > 0 && *w > 0 => [*h, *w],
        _ => {
            return Err(invalid(
                "values",
                "expected [entries] or [entries, block_rows, block_columns]",
            ));
        }
    };
    let axis = usize::from(matches!(format, Compressed::Csc | Compressed::Bsc));
    if size.iter().zip(block).any(|(&n, k)| n < 0 || n % k != 0)
        || size[0].checked_mul(size[1]).is_none()
        || (size[axis] / block[axis]).checked_add(1) != Some(pointers[0])
    {
        return Err(invalid(
            "size",
            "expected nonnegative whole blocks and one extra compressed offset",
        ));
    }
    // Copy before validation. Mutation through a caller's tensor must never
    // change the sparse structure after the native invariant check.
    let offsets = offsets.f_contiguous()?.f_detach_copy()?;
    let indices = indices.f_contiguous()?.f_detach_copy()?;
    let values = values.f_contiguous()?.f_detach_copy()?;
    let options = (values.f_kind()?, values.device());
    // A malformed index must not trigger a device-side assertion on CUDA.
    // Validate the copied metadata on the host before dispatching to CUDA.
    if indices.device().is_cuda() {
        Tensor::f_internal_validate_compressed_sparse_indices(
            axis == 0,
            &offsets.f_to_device(crate::Device::Cpu)?,
            &indices.f_to_device(crate::Device::Cpu)?,
            size[axis] / block[axis],
            size[1 - axis] / block[1 - axis],
            positions[0],
        )?;
    }
    let validate = match format {
        Compressed::Csr => Tensor::f_internal_validate_sparse_csr_tensor_args,
        Compressed::Csc => Tensor::f_internal_validate_sparse_csc_tensor_args,
        Compressed::Bsr => Tensor::f_internal_validate_sparse_bsr_tensor_args,
        Compressed::Bsc => Tensor::f_internal_validate_sparse_bsc_tensor_args,
    };
    let build = match format {
        Compressed::Csr => Tensor::f_sparse_csr_tensor_crow_col_value_size,
        Compressed::Csc => Tensor::f_sparse_csc_tensor_ccol_row_value_size,
        Compressed::Bsr => Tensor::f_sparse_bsr_tensor_crow_col_value_size,
        Compressed::Bsc => Tensor::f_sparse_bsc_tensor_ccol_row_value_size,
    };
    validate(&offsets, &indices, &values, size, false)?;
    Ok(build(&offsets, &indices, &values, size, options)?)
}

/// Build a two-dimensional compressed sparse row matrix. The index vectors
/// must both use int32 or both int64. Within each row indices must be sorted
/// and unique. All three inputs are copied. The native factory disconnects
/// gradients, so provide detached float32 or float64 values.
///
/// ```
/// use rusttorch::{Tensor, layouts::sparse_csr_tensor};
/// let offsets = Tensor::from_slice(&[0_i64,1,2]);
/// let columns = Tensor::from_slice(&[1_i64,0]);
/// let matrix = sparse_csr_tensor(&offsets, &columns, &Tensor::from_slice(&[2_f32,3.]), [2,2])?;
/// assert_eq!(matrix.f_to_dense(None,false)?.double_value(&[1,0]),3.);
/// # Ok::<(),rusttorch::RustTorchError>(())
/// ```
pub fn sparse_csr_tensor(
    crow: &Tensor,
    columns: &Tensor,
    values: &Tensor,
    size: [i64; 2],
) -> Result<Tensor> {
    compressed_matrix(Compressed::Csr, crow, columns, values, size)
}

/// Compressed sparse column matrix. Use column offsets and sorted unique row
/// indices in the [`sparse_csr_tensor`] example. The same copy and dtype rules apply.
pub fn sparse_csc_tensor(
    ccol: &Tensor,
    rows: &Tensor,
    values: &Tensor,
    size: [i64; 2],
) -> Result<Tensor> {
    compressed_matrix(Compressed::Csc, ccol, rows, values, size)
}

/// Build a block sparse row matrix. Values have shape `[blocks, height, width]`.
/// Matrix dimensions must be divisible by the corresponding block dimensions.
/// The index and copy rules are those of [`sparse_csr_tensor`] applied to blocks.
///
/// ```
/// use rusttorch::{Tensor, layouts::sparse_bsr_tensor};
/// let blocks = Tensor::from_slice(&[1_f32,2.,3.,4.]).reshape([1,2,2]);
/// let x = sparse_bsr_tensor(&Tensor::from_slice(&[0_i64,1]), &Tensor::from_slice(&[1_i64]), &blocks, [2,4])?;
/// assert_eq!(x.f_to_dense(None,false)?.double_value(&[1,3]),4.);
/// # Ok::<(),rusttorch::RustTorchError>(())
/// ```
pub fn sparse_bsr_tensor(
    crow: &Tensor,
    columns: &Tensor,
    values: &Tensor,
    size: [i64; 2],
) -> Result<Tensor> {
    compressed_matrix(Compressed::Bsr, crow, columns, values, size)
}

/// Block sparse column matrix. Pass column offsets and row indices in blocks.
/// See [`sparse_bsr_tensor`] for the shape, copy and validation protocol.
pub fn sparse_bsc_tensor(
    ccol: &Tensor,
    rows: &Tensor,
    values: &Tensor,
    size: [i64; 2],
) -> Result<Tensor> {
    compressed_matrix(Compressed::Bsc, ccol, rows, values, size)
}

fn check_coo(input: &Tensor) -> Result<()> {
    if !input.defined() || !input.is_sparse() || input.dim() != 2 || input.f_sparse_dim()? != 2 {
        return Err(invalid("input", "expected a two-dimensional COO matrix"));
    }
    real(input)?;
    let coordinates = input.f_internal_indices()?;
    let values = input.f_internal_values()?;
    if values.dim() != 1 || coordinates.size() != [2, values.size()[0]] {
        return Err(invalid("input", "coordinates must match the value count"));
    }
    if values.size()[0] > 0 {
        for (axis, limit) in input.size().into_iter().enumerate() {
            let ids = coordinates.f_select(0, axis as i64)?;
            if ids.f_min()?.f_int64_value(&[])? < 0 || ids.f_max()?.f_int64_value(&[])? >= limit {
                return Err(invalid("input", "out-of-bounds COO coordinate"));
            }
        }
    }
    Ok(())
}

/// Normalize stored COO entries over a row or column axis. Unspecified entries
/// contribute no mass to the softmax denominator. Supports float32 and float64.
///
/// ```
/// use rusttorch::{Tensor, layouts::{sparse_softmax, sparse_sum}};
/// let x = Tensor::from_slice(&[0_f32,1.,2.,3.]).reshape([2,2]).f_to_sparse_sparse_dim(2)?;
/// let probabilities = sparse_softmax(&x, 1)?;
/// let totals = sparse_sum(&probabilities, &[1])?.f_to_dense(None,true)?;
/// assert_eq!(totals.double_value(&[0]), 1.);
/// # Ok::<(),rusttorch::RustTorchError>(())
/// ```
pub fn sparse_softmax(input: &Tensor, dim: i64) -> Result<Tensor> {
    check_coo(input)?;
    Ok(input.f_internal_sparse_softmax(dim, false)?)
}

/// Log probabilities on stored COO entries. See [`sparse_softmax`] for usage.
/// Densification fills unspecified positions with zero, even for log probabilities.
pub fn sparse_log_softmax(input: &Tensor, dim: i64) -> Result<Tensor> {
    check_coo(input)?;
    Ok(input.f_internal_sparse_log_softmax(dim, false)?)
}

/// Sum a real COO matrix over the given axes. An empty slice sums all entries.
/// Reducing one axis returns a sparse vector. See [`sparse_softmax`].
pub fn sparse_sum(input: &Tensor, dims: &[i64]) -> Result<Tensor> {
    check_coo(input)?;
    Ok(if dims.is_empty() {
        input.f_internal_sparse_sum()?
    } else {
        input.f_internal_sparse_sum_dim(dims)?
    })
}

/// Construct a native strided nested tensor from a nonempty list of nonempty
/// vectors or matrices. Inputs have equal rank, device and dtype (float32,
/// float64 or int64). Storage is copied while preserving autograd history.
///
/// ```
/// use rusttorch::{Tensor, Kind, layouts::{as_nested_tensor, to_padded_tensor}};
/// let rows = [Tensor::from_slice(&[1_f32, 2.]).set_requires_grad(true),
///             Tensor::from_slice(&[3_f32]).set_requires_grad(true)];
/// let batch = as_nested_tensor(&rows)?;
/// let dense = to_padded_tensor(&batch, -1., None)?;
/// assert_eq!(dense.size(), [2,2]);
/// dense.sum(Kind::Float).f_backward()?;
/// assert_eq!(rows[1].grad().double_value(&[0]),1.);
/// # Ok::<(),rusttorch::RustTorchError>(())
/// ```
pub fn as_nested_tensor(items: &[Tensor]) -> Result<Tensor> {
    let first = items
        .first()
        .ok_or_else(|| invalid("items", "expected at least one tensor"))?;
    let rank = dense(first)?.len();
    if !(1..=2).contains(&rank)
        || !matches!(first.f_kind()?, Kind::Float | Kind::Double | Kind::Int64)
    {
        return Err(invalid(
            "items",
            "expected real vectors or matrices, or int64 tokens",
        ));
    }
    let mut dimensions = Vec::new();
    let mut pieces = Vec::with_capacity(items.len());
    for item in items {
        let shape = dense(item)?;
        ensure_device("items", item, first.device())?;
        if shape.len() != rank || shape.contains(&0) || item.f_kind()? != first.f_kind()? {
            return Err(invalid(
                "items",
                "expected nonempty tensors of equal rank and dtype",
            ));
        }
        dimensions.extend(shape);
        pieces.push(item.f_reshape([-1])?);
    }
    // Derive all offsets and strides from the same shapes used for flattening.
    // The buffer is copied by cat, even for a list containing a single item.
    let data = Tensor::f_cat(&pieces, 0)?;
    let sizes = Tensor::f_from_slice(&dimensions)?.f_reshape([-1, rank as i64])?;
    let (strides, offsets) = Tensor::f_internal_nested_compute_contiguous_strides_offsets(&sizes)?;
    Ok(data.f_internal_nested_view_from_buffer(&sizes, &strides, &offsets)?)
}

/// Create an independent nested leaf. Unlike [`as_nested_tensor`], this breaks
/// input history. Pass `true` for gradients on the new floating-point leaf.
/// See [`as_nested_tensor`] for the input and padding protocol.
pub fn nested_tensor(items: &[Tensor], requires_grad: bool) -> Result<Tensor> {
    let nested = as_nested_tensor(items)?.f_detach()?;
    Ok(nested.f_set_requires_grad(requires_grad)?)
}

/// Pad the native strided nested entries to their per-axis maxima. An explicit
/// output size includes the batch dimension and may only extend the result.
/// See [`as_nested_tensor`] for a differentiable round trip.
pub fn to_padded_tensor(
    input: &Tensor,
    padding: f64,
    output_size: Option<&[i64]>,
) -> Result<Tensor> {
    if !input.defined() {
        return Err(invalid("input", "expected a nested tensor"));
    }
    if let Some(size) = output_size
        && (size.len() != input.dim()
            || size.iter().any(|&n| n <= 0)
            || size
                .iter()
                .try_fold(input.f_kind()?.elt_size_in_bytes() as i64, |n, &d| {
                    n.checked_mul(d)
                })
                .is_none())
    {
        return Err(invalid(
            "output_size",
            "expected positive non-overflowing dimensions including the batch",
        ));
    }
    Ok(input.f_to_padded_tensor(padding, output_size)?)
}

fn real_pair(x: &Tensor, y: &Tensor) -> Result<()> {
    dense(x)?;
    dense(y)?;
    ensure_device("second operand", y, x.device())?;
    real(x)?;
    if x.f_kind()? != y.f_kind()? {
        return Err(invalid("dtype", "expected matching real types"));
    }
    Ok(())
}

/// Combine real and imaginary parts with native broadcasting and gradients.
/// Input tensors must share a device and both be float32 or both float64.
///
/// ```
/// use rusttorch::{Tensor, layouts::{complex, view_as_real, view_as_complex}};
/// let z = complex(&Tensor::from_slice(&[3_f32]), &Tensor::from_slice(&[4_f32]))?;
/// let pairs = view_as_real(&z)?;
/// assert_eq!(pairs.size(), [1, 2]);
/// assert_eq!(view_as_complex(&pairs)?.abs().double_value(&[0]),5.);
/// # Ok::<(),rusttorch::RustTorchError>(())
/// ```
pub fn complex(real: &Tensor, imag: &Tensor) -> Result<Tensor> {
    real_pair(real, imag)?;
    Ok(Tensor::f_complex(real, imag)?)
}

/// Complex values from nonnegative magnitudes and angles in radians.
/// Reject negative or NaN magnitudes and infinite angles, where upstream
/// behavior is undefined. Input dtype and broadcasting follow [`complex`].
///
/// ```
/// use rusttorch::{Tensor, layouts::polar};
/// let z = polar(&Tensor::from(2_f32), &Tensor::from(0_f32))?;
/// assert_eq!(z.real().double_value(&[]), 2.);
/// # Ok::<(),rusttorch::RustTorchError>(())
/// ```
pub fn polar(magnitude: &Tensor, angle: &Tensor) -> Result<Tensor> {
    real_pair(magnitude, angle)?;
    if magnitude.f_ge(0.)?.f_all()?.f_int64_value(&[])? == 0
        || angle.f_isinf()?.f_any()?.f_int64_value(&[])? != 0
    {
        return Err(invalid("polar", "invalid magnitude or angle"));
    }
    Ok(Tensor::f_polar(magnitude, angle)?)
}

/// Share a float32 or float64 tensor's final pair axis as complex storage.
/// Native stride and offset constraints apply. See [`complex`].
pub fn view_as_complex(input: &Tensor) -> Result<Tensor> {
    dense(input)?;
    real(input)?;
    Ok(input.f_view_as_complex()?)
}

/// Share complex storage as a real tensor with final axis `[real, imaginary]`.
/// Resolve lazy conjugation with [`Tensor::f_resolve_conj`] first. See [`complex`].
pub fn view_as_real(input: &Tensor) -> Result<Tensor> {
    dense(input)?;
    Ok(input.f_view_as_real()?)
}

fn affine(
    input: &Tensor,
    scales: &[f64],
    zero_points: &[i64],
    axis: Option<i64>,
    min: i64,
    max: i64,
) -> Result<()> {
    let shape = dense(input)?;
    if input.f_kind()? != Kind::Float || input.f_isfinite()?.f_all()?.f_int64_value(&[])? == 0 {
        return Err(invalid("input", "expected finite float32 values"));
    }
    let channels = match axis {
        Some(i) if i >= 0 && (i as usize) < shape.len() => shape[i as usize] as usize,
        Some(_) => return Err(invalid("axis", "channel dimension out of range")),
        None => 1,
    };
    if channels == 0
        || scales.len() != channels
        || zero_points.len() != channels
        || min >= max
        || min < i32::MIN as i64
        || max > i32::MAX as i64
        || scales
            .iter()
            .any(|&s| !(s as f32).is_finite() || (s as f32) <= 0.)
        || zero_points.iter().any(|z| !(min..=max).contains(z))
    {
        return Err(invalid(
            "quantization",
            "expected positive float32 scales and in-range zero points for every channel",
        ));
    }
    Ok(())
}

/// Quantize detached finite float32 data with per-channel affine parameters.
/// The zero points must fit QInt8 or QUInt8. Scales must remain positive
/// and finite in float32. Pinned PyTorch deprecates legacy quantized tensors.
///
/// ```
/// use rusttorch::{Tensor, Kind, layouts::quantize_per_channel};
/// let weights = Tensor::from_slice(&[1_f32,-2.,3.,4.]).reshape([2,2]);
/// let q = quantize_per_channel(&weights, &[0.5,0.25], &[0,2], 0, Kind::QInt8)?;
/// assert!(weights.equal(&q.f_dequantize()?));
/// # Ok::<(),rusttorch::RustTorchError>(())
/// ```
pub fn quantize_per_channel(
    input: &Tensor,
    scales: &[f64],
    zero_points: &[i64],
    axis: i64,
    kind: Kind,
) -> Result<Tensor> {
    let (min, max) = match kind {
        Kind::QInt8 => (-128, 127),
        Kind::QUInt8 => (0, 255),
        _ => return Err(invalid("kind", "expected QInt8 or QUInt8")),
    };
    affine(input, scales, zero_points, Some(axis), min, max)?;
    if input.requires_grad() {
        return Err(invalid(
            "input",
            "detach before quantization or use fake quantization",
        ));
    }
    let scales = Tensor::f_from_slice(scales)?.f_to_device(input.device())?;
    let zeros = Tensor::f_from_slice(zero_points)?.f_to_device(input.device())?;
    Ok(input.f_quantize_per_channel(&scales, &zeros, axis, kind)?)
}

/// Simulate per-channel affine quantization with native gradients through
/// the unsaturated range. Input data is finite float32. See
/// [`fake_quantize_per_tensor_affine`] for a scalar example.
pub fn fake_quantize_per_channel_affine(
    input: &Tensor,
    scales: &[f64],
    zero_points: &[i64],
    axis: i64,
    min: i64,
    max: i64,
) -> Result<Tensor> {
    affine(input, scales, zero_points, Some(axis), min, max)?;
    let scales = Tensor::f_from_slice(scales)?
        .f_to_kind(Kind::Float)?
        .f_to_device(input.device())?;
    let zeros = Tensor::f_from_slice(zero_points)?
        .f_to_kind(Kind::Int)?
        .f_to_device(input.device())?;
    Ok(input.f_fake_quantize_per_channel_affine(&scales, &zeros, axis, min, max)?)
}

/// Fake-quantize finite float32 values using one affine scale and zero point.
/// The quantized range and zero point must fit signed 32-bit integers.
///
/// ```
/// use rusttorch::{Tensor, Kind, layouts::fake_quantize_per_tensor_affine};
/// let x = Tensor::from_slice(&[-1_f32, 0., 25.]).set_requires_grad(true);
/// let y = fake_quantize_per_tensor_affine(&x, 0.5, 0, -8, 7)?;
/// y.sum(Kind::Float).f_backward()?;
/// assert_eq!(Vec::<f32>::try_from(x.grad())?, [1., 1., 0.]);
/// # Ok::<(),rusttorch::RustTorchError>(())
/// ```
pub fn fake_quantize_per_tensor_affine(
    input: &Tensor,
    scale: f64,
    zero_point: i64,
    min: i64,
    max: i64,
) -> Result<Tensor> {
    affine(input, &[scale], &[zero_point], None, min, max)?;
    Ok(input.f_fake_quantize_per_tensor_affine(scale, zero_point, min, max)?)
}
