"""Public PyTorch v2.13.0 CPU and accelerator probes for specialized layouts.

Uses torch/sparse/__init__.py, torch/nested/__init__.py and native operations
at cf30153c4c131c8164ee7798e5022d810682e2cb. Run via scripts/pytorch_behavior.py.
"""

import torch


def record(device, layout, dtype, details, **values):
    for value in values.values():
        assert value.device.type == device and value.dtype == torch.float32
    return {
        "device": device, "layout": layout, "dtype": dtype,
        "metadata": {
            "shapes": {k: list(x.shape) for k, x in values.items()},
            "strides": {k: list(x.stride()) for k, x in values.items()},
            "details": details,
        },
        "values": {k: x.detach().flatten().tolist() for k, x in values.items()},
    }


def rejected(call):
    try:
        call()
    except (RuntimeError, ValueError):
        return True
    return False


def compressed(device, layout):
    offsets = torch.tensor([0, 1, 2], device=device)
    indices = torch.tensor([1, 0], device=device)
    if layout.startswith("b"):
        values = torch.arange(1, 9, device=device, dtype=torch.float32).reshape(2, 2, 2)
        size = (4, 4)
    else:
        values = torch.tensor([2., -3.], device=device)
        size = (2, 2)
    build = getattr(torch, f"sparse_{layout}_tensor")
    x = build(offsets, indices, values, size, check_invariants=True)
    assert x.layout == getattr(torch, f"sparse_{layout}")
    ptr, ids = ((x.crow_indices(), x.col_indices()) if layout.endswith("r")
                else (x.ccol_indices(), x.row_indices()))
    details = {
        "offsets": ptr.tolist(), "indices": ids.tolist(),
        "rejected": rejected(lambda: build(offsets[:2], indices, values, size, check_invariants=True)),
    }
    return record(device, layout, "float32", details, output=x.to_dense(), stored=x.values())


def sparse(device, op):
    x = torch.tensor([[1., -1., 0.], [0., 0., 2.]], device=device, requires_grad=True)
    result = getattr(torch.sparse, op)(x.to_sparse(), 1)
    assert result.layout == torch.sparse_coo
    output = result.to_dense()
    output.square().sum().backward()
    details = {"indices": result.coalesce().indices().tolist(), "coalesced": result.is_coalesced()}
    return record(device, "coo", "float32", details, output=output, dx=x.grad)


def nested(device, op):
    a = torch.tensor([[1., 2.], [3., 4.]], device=device).T.requires_grad_()
    b = torch.tensor([[5., 6.]], device=device, requires_grad=True)
    if op == "nested_tensor":
        x = torch.nested.nested_tensor([a, b], requires_grad=True, device=device)
    else:
        x = torch.nested.as_nested_tensor([a, b], device=device)
    size = (2, 3, 3) if op == "to_padded_tensor" else None
    output = torch.nested.to_padded_tensor(x, -1., size)
    output.square().sum().backward()
    if op == "nested_tensor":
        gradient = torch.nested.to_padded_tensor(x.grad, 0.)
    else:
        gradient = torch.nn.utils.rnn.pad_sequence([a.grad, b.grad], batch_first=True)
    details = {
        "leaf": x.is_leaf, "input_grad": a.grad is not None,
        "rejected": rejected(lambda: torch.nested.to_padded_tensor(x, 0., (2, 1, 2))),
    }
    return record(device, "nested-strided", "float32", details, output=output, gradient=gradient)


def complex_case(device, op):
    x = torch.tensor([[1., 2.], [3., 4.]], device=device, requires_grad=True)
    y = torch.tensor([.25, -.5], device=device, requires_grad=True)
    if op == "polar":
        z = torch.polar(x, y)
    elif op == "view_as_complex":
        z = torch.view_as_complex(torch.stack([x, y.expand_as(x)], -1).transpose(0, 1))
    elif op == "resolve_conj":
        z = torch.resolve_conj(torch.complex(x, y).conj())
    else:
        z = torch.complex(x, y)
    assert z.dtype == torch.complex64
    output = torch.imag(z) if op == "imag" else torch.view_as_real(z)
    output.square().sum().backward()
    dtype = "float32" if op in {"imag", "view_as_real"} else "complex64"
    details = {"shape": list(z.shape), "stride": list(z.stride()), "conjugated": z.is_conj()}
    return record(device, "strided", dtype, details, output=output, dx=x.grad, dy=y.grad)


def quantized(device, op, unsigned):
    x = torch.tensor([[-50., -.375, .5], [2., 3., 150.]], device=device)
    if op.startswith("fake"):
        x.requires_grad_()
        if op == "fake_quantize_per_channel_affine":
            scales = torch.tensor([.25, .5], device=device)
            zeros = torch.tensor([0, 2], device=device, dtype=torch.int32)
            y = torch.fake_quantize_per_channel_affine(x, scales, zeros, 0, -128, 127)
        else:
            y = torch.fake_quantize_per_tensor_affine(x, .25, 0, -128, 127)
        y.sum().backward()
        return record(device, "strided", "float32", {"requires_grad": y.requires_grad},
                      output=y, dx=x.grad)
    scales = torch.tensor([.25, .5], dtype=torch.double, device=device)
    zeros = torch.tensor([128, 130] if unsigned else [0, 2], device=device)
    q = torch.quantize_per_channel(x, scales, zeros, 0, torch.quint8 if unsigned else torch.qint8)
    assert q.qscheme() == torch.per_channel_affine
    details = {"axis": q.q_per_channel_axis(), "scales": q.q_per_channel_scales().tolist(),
               "zero_points": q.q_per_channel_zero_points().tolist(),
               "integers": q.int_repr().flatten().tolist()}
    return record(device, "per-channel-affine", str(q.dtype).removeprefix("torch."),
                  details, output=q.dequantize())


def test_layouts(device, requests):
    results = {}
    for case, identity in requests.items():
        name = identity.removeprefix("python:torch.")
        if name.startswith("sparse_"):
            observation = compressed(device, name.split("_")[1])
        elif name.startswith("sparse."):
            observation = sparse(device, name.split(".")[1])
        elif name.startswith("nested."):
            observation = nested(device, name.split(".")[1])
        elif "quantize" in name:
            observation = quantized(device, name, case.endswith(".unsigned"))
        else:
            observation = complex_case(device, name)
        results[case] = observation
    return results
