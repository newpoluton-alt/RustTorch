"""Generate deterministic RGB, mask and pixel-gradient checks with pinned PyTorch."""
from pathlib import Path
import sys
import tomllib

from safetensors.torch import save_file
import torch


def generate(path):
    pin = tomllib.loads((Path(__file__).resolve().parents[3] /
                         "compat/pytorch_reference.toml").read_text())
    assert torch.__version__.split("+")[0] == pin["pytorch_version"]
    assert torch.version.git_version == pin["pytorch_commit"]
    pixels = (torch.arange(18, dtype=torch.float32).reshape(3, 2, 3) / 255).requires_grad_()
    mask = torch.tensor([[0, 1, 2], [3, 4, 1 << 40]])
    mean = torch.tensor([0.1, 0.2, 0.3])[:, None, None]
    std = torch.tensor([0.2, 0.5, 1.0])[:, None, None]
    image = torch.rot90((pixels - mean) / std, -1, (-2, -1)).flip([-2])
    mask = torch.rot90(mask, -1, (-2, -1)).flip([-2])
    image.square().sum().backward()
    save_file({"image": image.detach().contiguous(), "mask": mask.contiguous(),
               "gradient": pixels.grad}, path)


if __name__ == "__main__":
    generate(sys.argv[1])
