"""Generate CPU generator, dropout and native forward-mode results for this process."""
import json
from pathlib import Path
import tomllib

import torch

pin = tomllib.loads((Path(__file__).resolve().parents[2] / "compat/pytorch_reference.toml").read_text())
assert torch.version.git_version == pin["pytorch_commit"]
assert torch.__version__.split("+", 1)[0] == pin["pytorch_version"]

generator = torch.Generator(device="cpu").manual_seed(243)
torch.randn(5, generator=generator)
saved = generator.get_state()
copy = generator.clone_state()
assert copy.device == torch.device("cpu") and copy.initial_seed() == 243
uniform = torch.rand(2, 4, generator=generator)
normal = torch.randn(7, generator=generator)
assert torch.equal(uniform, torch.rand(2, 4, generator=copy))
assert torch.equal(normal, torch.randn(7, generator=copy))
seed = copy.seed()
assert copy.initial_seed() == seed
assert torch.equal(torch.randn(7, generator=copy), torch.randn(7, generator=copy.manual_seed(seed)))
generator.set_state(saved)
assert torch.equal(uniform, torch.rand(2, 4, generator=generator))
assert torch.equal(normal, torch.randn(7, generator=generator))

torch.manual_seed(42)
torch.randn(5)
cpu = torch.get_rng_state()
dropout = torch.nn.functional.dropout(torch.ones(64), p=0.3)
torch.set_rng_state(cpu)
assert torch.equal(dropout, torch.nn.functional.dropout(torch.ones(64), p=0.3))

x = torch.arange(6, dtype=torch.float64).reshape(2, 3).T
ad = torch.autograd.forward_ad
with ad.dual_level():
    output = ad.make_dual(x, x + 3).square()
    value, tangent = ad.unpack_dual(output)

def objective(x, y):
    z = x * y
    return z, z.square().sum()

x.requires_grad_()
y = torch.tensor(4., dtype=x.dtype, requires_grad=True)
outputs, directions = torch.func.jvp(objective, (x, y), (x + 3, torch.tensor(0.5, dtype=x.dtype)))
gradients = torch.autograd.grad(outputs, (x, y), (torch.ones_like(x), torch.tensor(0.5, dtype=x.dtype)))
print(json.dumps({key: tensor.flatten().tolist() for key, tensor in {
    "uniform": uniform, "normal": normal, "dropout": dropout,
    "value": value, "tangent": tangent,
    "direction_z": directions[0], "direction_loss": directions[1],
    "gradient_x": gradients[0], "gradient_y": gradients[1],
}.items()}))
