"""Small independent derivative and batching fixtures for the pinned CPU build."""
import json
from pathlib import Path
import tomllib

import torch

pin = tomllib.loads((Path(__file__).resolve().parents[2] / "compat/pytorch_reference.toml").read_text())
assert torch.version.git_version == pin["pytorch_commit"]
assert torch.__version__.split("+", 1)[0] == pin["pytorch_version"]


def generate():
    data = {}
    x = torch.tensor([1., 2.], dtype=torch.float64, requires_grad=True)
    y = torch.tensor(3., dtype=x.dtype)
    v = torch.tensor([2., -1.], dtype=x.dtype)
    objective = lambda a: a.pow(3).sum() + a.sum().square()
    data["hvp"] = torch.autograd.functional.hvp(objective, x, v)[1]
    data["vhp"] = torch.autograd.functional.vhp(objective, x, v)[1]
    j = torch.autograd.functional.jacobian(lambda a, b: (a * b, a.sum(), a.new_tensor(1.)), (x, y))
    h = torch.autograd.functional.hessian(lambda a, b: (a.square() * b).sum(), (x, y))
    for label, blocks in (("j", j), ("h", h)):
        for i, row in enumerate(blocks):
            for k, item in enumerate(row):
                data[f"{label}{i}{k}"] = item
    items = torch.arange(12, dtype=x.dtype).view(3, 4).requires_grad_()
    weights = torch.tensor([1., 2., -1.], dtype=x.dtype, requires_grad=True)
    mapped = torch.func.vmap(lambda a, b: (a.dot(b), a.square(), b), in_dims=(-1, None), out_dims=(0, 1, 0))
    data["scores"], data["squares"], data["constant"] = mapped(items, weights)
    data["scores"].sum().backward()
    data["dx"], data["dw"] = items.grad, weights.grad
    data["nested"] = torch.vmap(torch.vmap(torch.square))(items)
    return {key: {"values": t.detach().flatten().tolist(), "shape": list(t.size())}
            for key, t in data.items()}


if __name__ == "__main__":
    print(json.dumps(generate()))
