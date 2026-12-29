"""CPU checks for tuple first derivatives and seeded reverse-over-reverse gradients."""
import json
import torch

assert torch.__version__.split("+")[0] == "2.13.0"


def tensor(x):
    return torch.tensor(x, dtype=torch.float64, requires_grad=True)


def coupled(x, y):
    return (x * y).sin(), x.square().sum() * y


def wrong_first(x, y):
    return (x * y).sin(), x.square().sum() * y.detach()


def wrong_second(x, y):
    return (x * y).sin(), (x.square() + (x - x.detach()).square()).sum() * y


args = tensor([0.3, -0.7]), tensor(0.5)
seeds = tensor([0.4, -0.2]), tensor(1.3)
print(json.dumps([
    torch.autograd.gradcheck(coupled, args, raise_exception=False),
    torch.autograd.gradcheck(wrong_first, args, raise_exception=False),
    torch.autograd.gradgradcheck(coupled, args, seeds, raise_exception=False),
    torch.autograd.gradcheck(wrong_second, args, raise_exception=False),
    torch.autograd.gradgradcheck(wrong_second, args, seeds, raise_exception=False),
]))
