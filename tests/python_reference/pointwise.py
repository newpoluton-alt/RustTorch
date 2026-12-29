"""One independently computed PyTorch reference observation per exact entry."""
import torch

BINARY = set("""
    add arctan2 atan2 copysign div divide floor_divide fmax fmin hypot igamma igammac
    logaddexp logaddexp2 maximum minimum mul multiply nextafter pow sub subtract
    true_divide xlogy special.gammainc special.gammaincc special.xlog1py special.xlogy
    special.zeta
""".split())
FORWARD_ONLY = set("""
    floor_divide igamma igammac special.gammainc special.gammaincc special.zeta
    special.bessel_j0 special.bessel_j1 special.bessel_y0 special.bessel_y1
    special.modified_bessel_i0 special.modified_bessel_i1 special.modified_bessel_k0
    special.modified_bessel_k1
""".split())


def observe(device, ident):
    name = ident.removeprefix("python:torch.")
    method = name.startswith("Tensor.")
    name = name.removeprefix("Tensor.")
    x = torch.tensor([.125, .25, .375, .5, .625, .875], dtype=torch.float32, device=device)
    if name in {"acosh", "arccosh", "special.zeta"}:
        x = x + 2
    x = x.reshape(2, 3).T.requires_grad_()
    y = torch.tensor([.35, .65], dtype=x.dtype, device=device, requires_grad=True)
    args = (y,) if name in BINARY else ()
    if method:
        result = x.real if name == "real" else getattr(x, name)(*args)
    elif name.startswith("special."):
        result = getattr(torch.special, name.split(".")[1])(x, *args)
    else:
        result = getattr(torch, name)(x, *args)
    tensors = {"output": result}
    if name not in FORWARD_ONLY:
        result.square().sum().backward()
        tensors["dx"] = x.grad
        if args:
            tensors["dy"] = y.grad
    for tensor in tensors.values():
        assert tensor.device.type == device and tensor.dtype == torch.float32
        assert tensor.layout == torch.strided
    return {
        "device": device, "dtype": "float32", "layout": "strided",
        "metadata": {
            "shapes": {k: list(t.shape) for k, t in tensors.items()},
            "strides": {k: list(t.stride()) for k, t in tensors.items()},
            "requires_grad": result.requires_grad,
        },
        "values": {k: t.detach().flatten().tolist() for k, t in tensors.items()},
    }


def test_pointwise_operations(device, requests):
    return {key: observe(device, ident) for key, ident in requests.items()}
