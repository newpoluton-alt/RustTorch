"""Generate deterministic Float64 optimizer trajectories with skipped gradients."""
import json
from pathlib import Path
import tomllib

import torch


def trajectory(name):
    p = torch.tensor([0.4, -0.7, 1.2], dtype=torch.float64, requires_grad=True)
    q = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    groups = [{"params": [p]}, {"params": [q], "lr": 0.017}]
    if name.startswith("radam"):
        opt = torch.optim.RAdam(groups, lr=0.03, betas=(0.8, 0.91), eps=1e-6,
                                weight_decay=0.02, decoupled_weight_decay=name == "radamw",
                                maximize=name == "radamw", foreach=False)
    else:
        opt = torch.optim.Rprop(groups, lr=0.01, etas=(0.4, 1.3), step_sizes=(0.002, 0.025),
                                maximize=name == "rprop_max", foreach=False)
    steps = []
    for i in range(16):
        if i == 8:
            for group in opt.param_groups:
                group["lr"] = 0.005
        opt.zero_grad(set_to_none=True)
        direction = [0.2, 0.3, -0.1, -0.4, -0.7, 0., 0.6, 0.3][i % 8]
        objective = (p * torch.tensor([direction, 0.01 * i, (-1.)**i], dtype=p.dtype)).sum()
        if i % 3:
            objective = objective + q * direction
        objective.backward()
        opt.step()
        steps.append(p.tolist() + [q.item()])
    return steps


if __name__ == "__main__":
    pin = tomllib.loads((Path(__file__).resolve().parents[2] /
                         "compat/pytorch_reference.toml").read_text())
    assert torch.__version__.split("+")[0] == pin["pytorch_version"]
    assert torch.version.git_version == pin["pytorch_commit"]
    print(json.dumps({name: trajectory(name) for name in ("radam", "radamw", "rprop", "rprop_max")}))
