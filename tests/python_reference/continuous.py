"""Generate pinned CPU draws, scores and derivatives for tests/continuous.rs."""
from pathlib import Path
import sys
import tomllib

from safetensors.torch import save_file
import torch


def generate_continuous(destination):
    pin = tomllib.loads((Path(__file__).resolve().parents[2] /
                         "compat/pytorch_reference.toml").read_text())
    assert torch.__version__.split("+")[0] == pin["pytorch_version"]
    assert torch.version.git_version == pin["pytorch_commit"]
    expected = {}
    for family in ("Exponential", "Uniform", "Laplace", "Cauchy", "Normal"):
        scale = torch.tensor([1.25, 2.0, 3.5], dtype=torch.float64, requires_grad=True)
        loc = torch.tensor([[-0.5], [0.125]], dtype=torch.float64, requires_grad=True)
        parameters = (scale,) if family == "Exponential" else (loc, scale)
        distribution = getattr(torch.distributions, family)(*parameters)
        values = torch.tensor([0.25, 0.75], dtype=torch.float64).view(2, 1, 1)
        probabilities = torch.tensor([0.125, 0.4, 0.875], dtype=torch.float64).view(3, 1, 1)
        torch.manual_seed(847)
        draws = distribution.rsample((3,))
        scores = distribution.log_prob(values)
        cumulative = distribution.cdf(values)
        quantiles = distribution.icdf(probabilities)
        entropy = distribution.entropy()
        objective = (draws.sum() + scores.sum() + cumulative.sum()
                     + quantiles.sum() + entropy.sum())
        grad = torch.autograd.grad(objective, parameters)
        outputs = {
            "rsample": draws, "log_prob": scores, "cdf": cumulative,
            "icdf": quantiles, "entropy": entropy, "mean": distribution.mean,
            "mode": distribution.mode, "stddev": distribution.stddev,
            "variance": distribution.variance, "scale_grad": grad[-1],
        }
        if family != "Exponential":
            outputs["loc_grad"] = grad[0]
        if family != "Normal":
            torch.manual_seed(901)
            outputs["sample"] = distribution.sample((2, 2))
        for key, tensor in outputs.items():
            expected[f"{family}.{key}"] = tensor.detach().contiguous().clone()
    save_file(expected, destination)


if __name__ == "__main__":
    generate_continuous(sys.argv[1])
