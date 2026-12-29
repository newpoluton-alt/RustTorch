"""Generate CPU group rates and SGD updates with the locked PyTorch reference."""
import json

import torch
from torch.optim.lr_scheduler import (
    ConstantLR,
    CosineAnnealingWarmRestarts,
    LinearLR,
    PolynomialLR,
)


def trajectory(schedule, *args, epochs=None):
    p, q = (torch.tensor([x], dtype=torch.float64, requires_grad=True)
            for x in (0.4, -0.2))
    opt = torch.optim.SGD([dict(params=[p], lr=0.1), dict(params=[q], lr=0.04)],
                          momentum=0.8, foreach=False)
    scheduler = schedule(opt, *args)

    def snapshot():
        return [*scheduler.get_last_lr(), p.item(), q.item()]

    values = [snapshot()]
    for i, epoch in enumerate(epochs or [None] * 11):
        opt.zero_grad(set_to_none=True)
        (2 * p - 3 * q).sum().backward()
        opt.step()
        if i in (1, 7):
            opt.param_groups[1]["lr"] = 0.015
        if epoch is None:
            scheduler.step()
        else:
            scheduler.step(epoch)
        values.append(snapshot())
    return values


if __name__ == "__main__":
    assert torch.__version__.split("+")[0] == "2.13.0"
    print(json.dumps({
        "constant": trajectory(ConstantLR),
        "constant_custom": trajectory(ConstantLR, 0.25, 3),
        "linear": trajectory(LinearLR),
        "linear_decay": trajectory(LinearLR, 0.75, 0.1, 6),
        "polynomial": trajectory(PolynomialLR),
        "polynomial_custom": trajectory(PolynomialLR, 7, 0.7),
        "restarts": trajectory(CosineAnnealingWarmRestarts, 3),
        "restarts_custom": trajectory(CosineAnnealingWarmRestarts, 2, 2, 0.01),
        "fractional": trajectory(CosineAnnealingWarmRestarts, 2, 2, 0.01,
                                 epochs=[0.5, None, 2.0, 5.75, None, 14.0, 1.25, None]),
    }, allow_nan=False))
