"""Per-batch rates, momentum and model values on the pinned CPU version."""
from pathlib import Path
import json
import tomllib

import torch


def trajectory():
    pin = tomllib.loads((Path(__file__).resolve().parents[2] /
                         "compat/pytorch_reference.toml").read_text())
    assert torch.__version__.split("+")[0] == pin["pytorch_version"]
    assert torch.version.git_version == pin["pytorch_commit"]
    p = torch.tensor([0.4, -0.5], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.SGD([p], lr=0.1, foreach=False)
    cycle = torch.optim.lr_scheduler.CyclicLR(
        opt, base_lr=0.01, max_lr=0.07, step_size_up=3, step_size_down=2,
        base_momentum=0.75, max_momentum=0.95, mode="triangular")
    steps = []
    for _ in range(13):
        steps.append([cycle.get_last_lr()[0], opt.param_groups[0]["momentum"], *p.tolist()])
        opt.zero_grad()
        p.square().sum().backward()
        opt.step()
        cycle.step()
    return steps


if __name__ == "__main__":
    print(json.dumps(trajectory()))
