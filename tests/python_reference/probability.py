"""Scalar constraints, analytical KL and transformed Normal reference."""
from pathlib import Path
import sys
import tomllib

from safetensors.torch import save_file
import torch
from torch.distributions import (Bernoulli, Categorical, Normal, TransformedDistribution,
                                 constraints, kl_divergence, transforms)


def probability_reference(path):
    pin = tomllib.loads((Path(__file__).resolve().parents[2] /
                         "compat/pytorch_reference.toml").read_text())
    assert torch.__version__.split("+")[0] == pin["pytorch_version"]
    assert torch.version.git_version == pin["pytorch_commit"]
    torch.set_default_dtype(torch.float64)
    loc = torch.tensor([-0.25, 0.125], requires_grad=True)
    scale = torch.tensor(0.75, requires_grad=True)
    base = Normal(loc, scale)
    x = torch.tensor([-0.4, 0., 0.3, 0.8, 1., 1.1])
    results = {}
    for key, rule in [
        ("gt", constraints.greater_than(0.)), ("ge", constraints.greater_than_eq(0.)),
        ("lt", constraints.less_than(1.)), ("closed", constraints.interval(0., 1.)),
        ("half", constraints.half_open_interval(0., 1.)), ("integer", constraints.integer_interval(0, 1))
    ]:
        results[key] = rule.check(x)
    for name, transform in [("exp", transforms.ExpTransform()), ("sigmoid", transforms.SigmoidTransform()),
                            ("softplus", transforms.SoftplusTransform()), ("tanh", transforms.TanhTransform()),
                            ("affine", transforms.AffineTransform(0.25, -2.0))]:
        y = transform(x)
        results[name] = y
        results[name + "_inverse"] = transform.inv(y)
        results[name + "_jacobian"] = transform.log_abs_det_jacobian(x, y)
    model = TransformedDistribution(base, [transforms.AffineTransform(0.25, -2.),
                                           transforms.SigmoidTransform()])
    value = torch.tensor([[0.2], [0.75]])
    results["normal"] = kl_divergence(base, Normal(torch.tensor([[0.1], [-0.5]]), 2.))
    results["binary"] = kl_divergence(Bernoulli(logits=loc), Bernoulli(logits=scale))
    results["classes"] = kl_divergence(Categorical(logits=loc), Categorical(logits=torch.tensor([0.3, 0.6])))
    results["score"] = model.log_prob(value)
    results["cdf"] = model.cdf(value)
    results["quantile"] = model.icdf(value)
    torch.manual_seed(613)
    results["rsample"] = model.rsample((4,))
    torch.manual_seed(711)
    results["sample"] = model.sample((2,))
    loss = sum(results[key].sum() for key in ["normal", "binary", "classes", "score", "cdf", "quantile", "rsample"])
    results["dloc"], results["dscale"] = torch.autograd.grad(loss, (loc, scale))
    save_file({key: value.detach().contiguous().clone() for key, value in results.items()}, path)


if __name__ == "__main__":
    probability_reference(sys.argv[1])
