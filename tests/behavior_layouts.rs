use rusttorch::{Device, Kind, Result, Tensor, layouts};
use serde_json::{Value, json};
use std::env;

fn record(
    device: Device,
    layout: &str,
    dtype: &str,
    details: Value,
    observations: &[(&str, Tensor)],
) -> Result<Value> {
    let mut shapes = json!({});
    let mut strides = json!({});
    let mut values = json!({});
    for (name, t) in observations {
        assert!(t.defined());
        assert_eq!(t.device(), device);
        assert_eq!(t.kind(), Kind::Float);
        shapes[*name] = json!(t.size());
        strides[*name] = json!(t.stride());
        let flat = Vec::<f32>::try_from(t.to_device(Device::Cpu).flatten(0, -1))?;
        assert!(flat.iter().all(|v| v.is_finite()));
        values[*name] = json!(flat);
    }
    let label = match device {
        Device::Cpu => "cpu",
        Device::Cuda(0) => "cuda",
        Device::Mps => "mps",
        _ => unreachable!(),
    };
    Ok(
        json!({"device":label,"layout":layout,"dtype":dtype,"metadata":{"shapes":shapes,"strides":strides,"details":details},"values":values}),
    )
}

fn compressed(device: Device, layout: &str) -> Result<Value> {
    let offsets = Tensor::from_slice(&[0_i64, 1, 2]).to_device(device);
    let indices = Tensor::from_slice(&[1_i64, 0]).to_device(device);
    let blocked = layout.starts_with('b');
    let values = if blocked {
        Tensor::arange_start(1, 9, (Kind::Float, device)).view([2, 2, 2])
    } else {
        Tensor::from_slice(&[2_f32, -3.]).to_device(device)
    };
    let size = if blocked { [4, 4] } else { [2, 2] };
    let build = match layout {
        "csr" => layouts::sparse_csr_tensor,
        "csc" => layouts::sparse_csc_tensor,
        "bsr" => layouts::sparse_bsr_tensor,
        "bsc" => layouts::sparse_bsc_tensor,
        _ => unreachable!(),
    };
    let x = build(&offsets, &indices, &values, size)?;
    assert_eq!(x.device(), device);
    let (ptr, ids) = if layout.ends_with('r') {
        (x.f_crow_indices()?, x.f_col_indices()?)
    } else {
        (x.f_ccol_indices()?, x.f_row_indices()?)
    };
    let rejected = build(&offsets.narrow(0, 0, 2), &indices, &values, size).is_err();
    record(
        device,
        layout,
        "float32",
        json!({
            "offsets":Vec::<i64>::try_from(ptr.to_device(Device::Cpu))?,
            "indices":Vec::<i64>::try_from(ids.to_device(Device::Cpu))?,
            "rejected":rejected,
        }),
        &[
            ("output", x.f_to_dense(None, false)?),
            ("stored", x.f_values()?),
        ],
    )
}

fn sparse(device: Device, op: &str) -> Result<Value> {
    let x = Tensor::from_slice(&[1_f32, -1., 0., 0., 0., 2.])
        .to_device(device)
        .view([2, 3])
        .set_requires_grad(true);
    let matrix = x.f_to_sparse_sparse_dim(2)?;
    let result = match op {
        "softmax" => layouts::sparse_softmax(&matrix, 1)?,
        "log-softmax" => layouts::sparse_log_softmax(&matrix, 1)?,
        "sum" => layouts::sparse_sum(&matrix, &[1])?,
        _ => unreachable!(),
    };
    assert!(result.is_sparse());
    let output = result.f_to_dense(None, true)?;
    output.square().sum(Kind::Float).f_backward()?;
    let ids = result.f_coalesce()?.f_indices()?.to_device(Device::Cpu);
    record(
        device,
        "coo",
        "float32",
        json!({"indices": Vec::<Vec<i64>>::try_from(ids)?, "coalesced":result.f_is_coalesced()?}),
        &[("output", output), ("dx", x.grad())],
    )
}

fn nested(device: Device, op: &str) -> Result<Value> {
    let a = Tensor::from_slice(&[1_f32, 2., 3., 4.])
        .to_device(device)
        .view([2, 2])
        .transpose(0, 1)
        .set_requires_grad(true);
    let b = Tensor::from_slice(&[5_f32, 6.])
        .to_device(device)
        .view([1, 2])
        .set_requires_grad(true);
    let items = [a, b];
    let x = if op == "leaf" {
        layouts::nested_tensor(&items, true)?
    } else {
        layouts::as_nested_tensor(&items)?
    };
    let size = [2_i64, 3, 3];
    let output = layouts::to_padded_tensor(&x, -1., (op == "pad").then_some(&size[..]))?;
    output.square().sum(Kind::Float).f_backward()?;
    let grads = if op == "leaf" {
        layouts::to_padded_tensor(&x.grad(), 0., None)?
    } else {
        Tensor::f_pad_sequence(&[items[0].grad(), items[1].grad()], true, 0., "right")?
    };
    record(
        device,
        "nested-strided",
        "float32",
        json!({"leaf":x.is_leaf(),"input_grad":items[0].grad().defined(),
        "rejected":layouts::to_padded_tensor(&x,0.,Some(&[2,1,2])).is_err()}),
        &[("output", output), ("gradient", grads)],
    )
}

fn complex(device: Device, op: &str) -> Result<Value> {
    let x = Tensor::from_slice(&[1_f32, 2., 3., 4.])
        .to_device(device)
        .view([2, 2])
        .set_requires_grad(true);
    let y = Tensor::from_slice(&[0.25_f32, -0.5])
        .to_device(device)
        .set_requires_grad(true);
    let z = match op {
        "polar" => layouts::polar(&x, &y)?,
        "view-as-complex" => {
            layouts::view_as_complex(&Tensor::stack(&[&x, &y.expand_as(&x)], -1).transpose(0, 1))?
        }
        "resolve-conj" => layouts::complex(&x, &y)?.f_conj()?.f_resolve_conj()?,
        _ => layouts::complex(&x, &y)?,
    };
    assert_eq!(z.kind(), Kind::ComplexFloat);
    let output = if op == "imag" {
        z.f_imag()?
    } else {
        layouts::view_as_real(&z)?
    };
    output.square().sum(Kind::Float).f_backward()?;
    let dtype = if matches!(op, "imag" | "view-as-real") {
        "float32"
    } else {
        "complex64"
    };
    record(
        device,
        "strided",
        dtype,
        json!({"shape":z.size(),"stride":z.stride(),"conjugated":z.is_conj()}),
        &[("output", output), ("dx", x.grad()), ("dy", y.grad())],
    )
}

fn quantized(device: Device, op: &str) -> Result<Value> {
    let x = Tensor::from_slice(&[-50_f32, -0.375, 0.5, 2., 3., 150.])
        .to_device(device)
        .view([2, 3]);
    let scales = [0.25, 0.5];
    if op.starts_with("fake") {
        let x = x.set_requires_grad(true);
        let y = if op == "fake-channel" {
            layouts::fake_quantize_per_channel_affine(&x, &scales, &[0, 2], 0, -128, 127)?
        } else {
            layouts::fake_quantize_per_tensor_affine(&x, 0.25, 0, -128, 127)?
        };
        y.sum(Kind::Float).f_backward()?;
        return record(
            device,
            "strided",
            "float32",
            json!({"requires_grad":y.requires_grad()}),
            &[("output", y), ("dx", x.grad())],
        );
    }
    let (zeros, kind, dtype) = if op == "signed" {
        ([0, 2], Kind::QInt8, "qint8")
    } else {
        ([128, 130], Kind::QUInt8, "quint8")
    };
    let q = layouts::quantize_per_channel(&x, &scales, &zeros, 0, kind)?;
    assert_eq!(q.kind(), kind);
    assert_eq!(q.device(), device);
    let detail = json!({"axis":q.f_q_per_channel_axis()?,
        "scales":Vec::<f64>::try_from(q.f_q_per_channel_scales()?.to_device(Device::Cpu))?,
        "zero_points":Vec::<i64>::try_from(q.f_q_per_channel_zero_points()?.to_device(Device::Cpu))?,
        "integers":Vec::<i64>::try_from(q.f_int_repr()?.to_device(Device::Cpu).to_kind(Kind::Int64).flatten(0,-1))?,
    });
    record(
        device,
        "per-channel-affine",
        dtype,
        detail,
        &[("output", q.f_dequantize()?)],
    )
}

#[test]
fn paired_layouts() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let device = match env::var("RUSTTORCH_BEHAVIOR_DEVICE").as_deref() {
        Ok("cpu") | Err(env::VarError::NotPresent) => Device::Cpu,
        Ok("mps") => Device::Mps,
        Ok("cuda") => Device::Cuda(0),
        _ => panic!("unknown device"),
    };
    let requested = env::var("RUSTTORCH_BEHAVIOR_CASES")
        .ok()
        .map(|s| serde_json::from_str::<Vec<String>>(&s))
        .transpose()?;
    let mut observations = json!({});
    for (family, ops) in [
        ("compressed", "csr csc bsr bsc"),
        ("sparse", "softmax log-softmax sum"),
        ("nested", "leaf linked pad"),
        (
            "complex",
            "complex polar view-as-real view-as-complex imag resolve-conj",
        ),
        ("quantized", "signed unsigned fake-channel fake-tensor"),
    ] {
        for op in ops.split_whitespace() {
            let id = format!("layouts.{family}.{op}");
            if requested.as_ref().is_some_and(|ids| !ids.contains(&id)) {
                continue;
            }
            let probe = match family {
                "compressed" => compressed,
                "sparse" => sparse,
                "nested" => nested,
                "complex" => complex,
                "quantized" => quantized,
                _ => unreachable!(),
            };
            observations[id] = probe(device, op)?;
        }
    }
    if let Some(path) = env::var_os("RUSTTORCH_BEHAVIOR_OUTPUT") {
        std::fs::write(path, serde_json::to_vec(&observations)?)?;
    }
    Ok(())
}
