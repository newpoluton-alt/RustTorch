"""Named Adam/AdamW checkpoint continuation on pinned PyTorch 2.13.0."""
from pathlib import Path
import sys

import torch


def build(family):
    torch.manual_seed(31)
    model = torch.nn.Sequential(torch.nn.Linear(2, 1))
    optimizer = (torch.optim.Adam if family == "adam" else torch.optim.AdamW)(
        model.named_parameters(), lr=0.012, weight_decay=0.03, betas=(0.8, 0.96),
        eps=1e-6, amsgrad=family == "adamw", foreach=False,
    )
    return model, optimizer


def update(model, optimizer):
    optimizer.zero_grad()
    model(torch.tensor([[0.5, -1.], [2., 0.25]])).square().mean().backward()
    optimizer.step()


def run(phase, directory):
    assert torch.version.git_version == "cf30153c4c131c8164ee7798e5022d810682e2cb"
    for family in ["adam", "adamw"]:
        model, optimizer = build(family)
        for _ in range(2):
            update(model, optimizer)
        if phase == "generate":
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "completed_steps": 2}, directory / f"{family}.pt")
            continue
        saved = torch.load(directory / f"{family}-continued.pt", map_location="cpu", weights_only=True)
        assert saved["completed_steps"] == 3
        restored, resumed = build(family)
        restored.load_state_dict(saved["model"])
        resumed.load_state_dict(saved["optimizer"])
        update(model, optimizer)
        for _ in range(2):
            torch.testing.assert_close(restored.state_dict(), model.state_dict())
            torch.testing.assert_close(resumed.state_dict()["state"], optimizer.state_dict()["state"])
            for key in ["param_names", "lr", "weight_decay", "betas", "eps", "amsgrad",
                        "decoupled_weight_decay"]:
                assert resumed.param_groups[0][key] == optimizer.param_groups[0][key]
            update(model, optimizer)
            update(restored, resumed)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
