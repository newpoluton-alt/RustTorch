use rusttorch::{Device, Kind, Result, Tensor, layouts};

#[test]
fn compressed_sparse_constructors_validate_and_copy() -> Result<()> {
    let offsets = Tensor::from_slice(&[0_i64, 1, 2]);
    let mut ids = Tensor::from_slice(&[1_i64, 0]);
    let mut values = Tensor::from_slice(&[2_f32, 3.]);
    let blocks = values.reshape([2, 1, 1]);
    let row = rusttorch::layouts::sparse_csr_tensor(&offsets, &ids, &values, [2, 2])?;
    let column = rusttorch::layouts::sparse_csc_tensor(&offsets, &ids, &values, [2, 2])?;
    let br = rusttorch::layouts::sparse_bsr_tensor(&offsets, &ids, &blocks, [2, 2])?;
    let bc = rusttorch::layouts::sparse_bsc_tensor(&offsets, &ids, &blocks, [2, 2])?;
    let expected = Tensor::from_slice(&[0_f32, 2., 3., 0.]).view([2, 2]);
    let _ = ids.fill_(9);
    let _ = values.fill_(0.);
    for matrix in [row, br] {
        assert!(matrix.f_to_dense(None, false)?.equal(&expected));
    }
    for matrix in [column, bc] {
        assert!(
            matrix
                .f_to_dense(None, false)?
                .equal(&expected.transpose(0, 1))
        );
    }
    let ids = Tensor::from_slice(&[0_i64, 1]);
    for bad in [[0, 3, 2], [1, 1, 2], [0, 1, 1]] {
        assert!(
            layouts::sparse_csr_tensor(
                &Tensor::from_slice(&bad.map(i64::from)),
                &ids,
                &values,
                [2, 2]
            )
            .is_err()
        );
    }
    let dup = Tensor::from_slice(&[0_i64, 0]);
    assert!(
        layouts::sparse_csc_tensor(&Tensor::from_slice(&[0_i64, 2, 2]), &dup, &values, [2, 2])
            .is_err()
    );
    assert!(layouts::sparse_csr_tensor(&offsets, &(&ids + 1), &values, [2, 2]).is_err());
    assert!(layouts::sparse_bsr_tensor(&offsets, &ids, &values, [2, 2]).is_err());
    assert!(
        layouts::sparse_bsc_tensor(
            &offsets,
            &ids,
            &Tensor::zeros([2, 0, 1], (Kind::Float, Device::Cpu)),
            [2, 2]
        )
        .is_err()
    );
    assert!(
        layouts::sparse_csc_tensor(&offsets, &ids, &values.set_requires_grad(true), [2, 2])
            .is_err()
    );
    Ok(())
}

#[test]
fn sparse_reductions_preserve_gradients_and_reject_bad_coo() -> Result<()> {
    let input = Tensor::from_slice(&[1_f64, -1., 0., 0., 0., 2.])
        .view([2, 3])
        .set_requires_grad(true);
    let coo = input.f_to_sparse_sparse_dim(2)?;
    let probs = rusttorch::layouts::sparse_softmax(&coo, -1)?;
    let logs = rusttorch::layouts::sparse_log_softmax(&coo, 1)?;
    let sums = rusttorch::layouts::sparse_sum(&coo, &[1])?;
    assert!(
        logs.f_values()?
            .exp()
            .allclose(&probs.f_values()?, 1e-8, 1e-9, false)
    );
    assert_eq!(probs.f_to_dense(None, true)?.double_value(&[1, 2]), 1.);
    assert_eq!(
        Vec::<f64>::try_from(sums.f_to_dense(None, true)?)?,
        [0., 2.]
    );
    let total = rusttorch::layouts::sparse_sum(&coo, &[])?;
    assert_eq!(total.double_value(&[]), 2.);
    total.f_backward()?;
    assert!(input.grad().equal(&input.ne(0.).to_kind(Kind::Double)));
    assert!(layouts::sparse_softmax(&input, 0).is_err());
    assert!(layouts::sparse_sum(&coo, &[2]).is_err());
    let bad = Tensor::f_sparse_coo_tensor_indices_size(
        &Tensor::from_slice(&[0_i64, 3]).reshape([2, 1]),
        &Tensor::from_slice(&[1_f64]),
        [2, 3],
        (Kind::Double, Device::Cpu),
        false,
    )?;
    assert!(layouts::sparse_softmax(&bad, 1).is_err());
    Ok(())
}

#[test]
fn nested_sequences_preserve_or_detach_history() -> Result<()> {
    let items = [
        Tensor::from_slice(&[1_f32, 2., 3., 4.])
            .view([2, 2])
            .transpose(0, 1)
            .set_requires_grad(true),
        Tensor::from_slice(&[5_f32, 6.])
            .view([1, 2])
            .set_requires_grad(true),
    ];
    let nested = rusttorch::layouts::as_nested_tensor(&items)?;
    let padded = rusttorch::layouts::to_padded_tensor(&nested, -1., None)?;
    assert_eq!(padded.size(), [2, 2, 2]);
    assert_eq!(
        Vec::<f32>::try_from(padded.reshape([-1]))?,
        [1., 3., 2., 4., 5., 6., -1., -1.]
    );
    padded.square().sum(Kind::Float).f_backward()?;
    for item in &items {
        assert!(item.grad().equal(&(item * 2.)));
    }
    let leaf = rusttorch::layouts::nested_tensor(&items, true)?;
    assert!(leaf.is_leaf());
    assert_eq!(
        layouts::to_padded_tensor(&leaf, 0., Some(&[2, 3, 4]))?.size(),
        [2, 3, 4]
    );
    assert!(layouts::to_padded_tensor(&nested, 0., Some(&[2, 1, 2])).is_err());
    assert!(layouts::to_padded_tensor(&items[0], 0., None).is_err());
    assert!(layouts::as_nested_tensor(&[]).is_err());
    assert!(
        layouts::as_nested_tensor(&[items[0].shallow_clone(), items[1].flatten(0, -1)]).is_err()
    );
    assert!(layouts::as_nested_tensor(&[Tensor::new()]).is_err());
    Ok(())
}

#[test]
fn complex_views_preserve_aliases_and_gradients() -> Result<()> {
    let x = Tensor::from_slice(&[1_f64, 2.]).set_requires_grad(true);
    let y = Tensor::from_slice(&[3_f64, 4.]).set_requires_grad(true);
    let z = rusttorch::layouts::complex(&x, &y)?;
    assert!(rusttorch::Tensor::f_is_complex(&z)?);
    let pairs = rusttorch::layouts::view_as_real(&z)?;
    let back = rusttorch::layouts::view_as_complex(&pairs)?;
    assert!(back.equal(&z));
    assert!(rusttorch::Tensor::f_imag(&back)?.equal(&y));
    let conjugate = back.f_conj()?;
    assert!(rusttorch::Tensor::f_is_conj(&conjugate)?);
    assert!(layouts::view_as_real(&conjugate).is_err());
    let resolved = rusttorch::Tensor::f_resolve_conj(&conjugate)?;
    assert!(!resolved.is_conj());
    assert!(rusttorch::layouts::polar(&z.abs(), &z.angle())?.allclose(&z, 1e-10, 1e-10, false));
    pairs.square().sum(Kind::Double).f_backward()?;
    assert!(x.grad().equal(&(&x * 2.)));
    assert!(y.grad().equal(&(&y * 2.)));
    let storage = Tensor::zeros([3, 2], (Kind::Float, Device::Cpu));
    let values = layouts::view_as_complex(&storage)?;
    let _ = values.imag().fill_(7.);
    assert_eq!(storage.double_value(&[1, 1]), 7.);
    assert!(layouts::view_as_complex(&storage.transpose(0, 1)).is_err());
    assert!(layouts::complex(&x, &y.to_kind(Kind::Float)).is_err());
    assert!(layouts::polar(&(-&x), &y).is_err());
    assert!(layouts::view_as_real(&Tensor::new()).is_err());
    Ok(())
}

#[test]
fn channel_quantization_preserves_parameters_and_clips_gradients() -> Result<()> {
    let x = Tensor::from_slice(&[-50_f32, -0.5, 0.5, 2., 3., 150.]).view([2, 3]);
    let q = rusttorch::layouts::quantize_per_channel(&x, &[0.25, 0.5], &[0, 2], 0, Kind::QInt8)?;
    assert_eq!(rusttorch::Tensor::f_q_per_channel_axis(&q)?, 0);
    assert_eq!(
        Vec::<f64>::try_from(rusttorch::Tensor::f_q_per_channel_scales(&q)?)?,
        [0.25, 0.5]
    );
    assert_eq!(
        Vec::<i64>::try_from(rusttorch::Tensor::f_q_per_channel_zero_points(&q)?)?,
        [0, 2]
    );
    assert_eq!(
        Vec::<i8>::try_from(rusttorch::Tensor::f_int_repr(&q)?.flatten(0, -1))?,
        [-128, -2, 2, 6, 8, 127]
    );
    let decoded = rusttorch::Tensor::f_dequantize(&q)?;
    let unsigned = layouts::quantize_per_channel(&x, &[0.25, 0.5], &[128, 130], 0, Kind::QUInt8)?;
    assert!(decoded.equal(&unsigned.f_dequantize()?));
    let single = rusttorch::tensor::quantize_per_tensor(&x, 0.5, 2, Kind::QInt8)?;
    assert_eq!(rusttorch::Tensor::f_q_scale(&single)?, 0.5);
    assert_eq!(rusttorch::Tensor::f_q_zero_point(&single)?, 2);
    let x = x.set_requires_grad(true);
    let fake = rusttorch::layouts::fake_quantize_per_channel_affine(
        &x,
        &[0.25, 0.5],
        &[0, 2],
        0,
        -128,
        127,
    )?;
    assert!(fake.equal(&decoded));
    fake.sum(Kind::Float).f_backward()?;
    assert_eq!(
        Vec::<f32>::try_from(x.grad().flatten(0, -1))?,
        [0., 1., 1., 1., 1., 0.]
    );
    let tensor = rusttorch::layouts::fake_quantize_per_tensor_affine(&x, 0.5, 2, -128, 127)?;
    assert!(tensor.equal(&single.f_dequantize()?));
    assert!(layouts::quantize_per_channel(&x, &[1., 2.], &[0, 2], 0, Kind::QInt8).is_err());
    for bad in [0., -1., 1e-200, f64::INFINITY, f64::NAN] {
        assert!(
            layouts::fake_quantize_per_channel_affine(&x, &[bad, 1.], &[0, 2], 0, -128, 127)
                .is_err()
        );
    }
    assert!(
        layouts::quantize_per_channel(&x.detach(), &[1., 2.], &[0, -1], 0, Kind::QUInt8).is_err()
    );
    assert!(
        layouts::fake_quantize_per_channel_affine(&x, &[1., 2.], &[0, 2], 1, -128, 127).is_err()
    );
    assert!(layouts::fake_quantize_per_tensor_affine(&x, 1., 2, 10, 0).is_err());
    Ok(())
}
