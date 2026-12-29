"""CPU values, input gradients and learned slopes from torch.nn 2.13.0."""
import json

import torch
from torch import nn

assert torch.__version__.split("+")[0] == "2.13.0"
results = {}
for layer in (
    nn.ReLU6(), nn.SELU(), nn.Mish(), nn.Hardsigmoid(), nn.Hardswish(),
    nn.LogSigmoid(), nn.Softplus(), nn.Softsign(), nn.Tanhshrink(), nn.GLU(),
    nn.PReLU(), nn.PReLU(3, -0.125), nn.Softplus(beta=2., threshold=6.),
):
    x = torch.tensor([[-100., -3., -2., -0.5], [0., 0.2, 1., 3.], [6., 10., 20., 100.]],
                     dtype=torch.float64, requires_grad=True)
    name = type(layer).__name__
    if name in results:
        name += "_custom"
    x = x.unsqueeze(0).detach().requires_grad_()
    y = layer.double()(x)
    y.sum().backward()
    values = [y, x.grad]
    if isinstance(layer, nn.PReLU):
        values.append(layer.weight.grad)
    results[name] = [t.detach().flatten().tolist() for t in values]
print(json.dumps(results, allow_nan=False))
