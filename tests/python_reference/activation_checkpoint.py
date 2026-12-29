"""Non-reentrant checkpoint, PyTorch 2.13.0 CPU."""
import json

import torch
from torch.utils.checkpoint import checkpoint

assert torch.__version__.split("+")[0] == "2.13.0"


def tensor(x):
    return torch.tensor(x, dtype=torch.float64, requires_grad=True)


def block(x, w):
    h = (x @ w).tanh()
    return h.sin(), h.square().sum()


x = tensor([[0.2, -0.5], [0.7, 0.1]])
w = tensor([[0.1, 0.4, -0.3], [0.5, 0.2, 0.6]])
y = checkpoint(block, x, w, use_reentrant=False, preserve_rng_state=False)
seeds = tensor([[1., -2., 3.], [-0.5, 0.25, 0.1]]), tensor(0.7)
gradients = torch.autograd.grad(y, (x, w), seeds)
print(json.dumps([t.detach().flatten().tolist() for t in (*y, *gradients)]))
