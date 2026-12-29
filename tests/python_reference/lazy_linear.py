"""CPU lazy linear registration and gradient fixture for the locked PyTorch."""
import json
import torch

assert torch.__version__.split("+")[0] == "2.13.0"
results = []
for bias in (True, False):
    torch.manual_seed(719)
    layer = torch.nn.LazyLinear(2, bias=bias, dtype=torch.float64)
    x = torch.tensor([[[0.4, -0.5, 0.6], [0.2, 0.7, -0.1]]],
                     dtype=torch.float64, requires_grad=True)
    y = layer(x)
    y.square().sum().backward()
    tensors = [layer.weight, y, x.grad, layer.weight.grad]
    if bias:
        tensors.extend([layer.bias, layer.bias.grad])
    results.append([t.detach().flatten().tolist() for t in tensors])
print(json.dumps(results, allow_nan=False))
