"""Contract boundaries for the optional, trusted Python training bridge."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch

from scripts import checkpoint_interop as bridge


class CheckpointInteropTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = directory / "torch.pt"
        self.archive = directory / "model.rtckpt"
        self.back = directory / "restored.pt"
        self.model = torch.nn.ParameterDict({
            "alpha": torch.nn.Parameter(torch.tensor([2., 3.])),
            "beta": torch.nn.Parameter(torch.tensor([4., 5.])),
        })
        self.optimizer = torch.optim.Adam(self.model.named_parameters(), lr=0.01)

    def state(self):
        self.model["alpha"].square().sum().backward()
        self.optimizer.step()
        return dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                    completed_steps=1)

    def test_orders_by_name_preserves_missing_steps_and_refuses_overwrite(self):
        original = self.state()
        torch.save(original, self.source)
        with patch.object(torch, "load", wraps=torch.load) as load:
            bridge.convert(self.source, self.archive)
            load.assert_called_once_with(self.source, map_location="cpu", weights_only=True)
        for invalid in [["alpha", "alpha"], ["alpha"], ["alpha", "bogus"]]:
            with self.assertRaises(ValueError):
                bridge.convert(self.archive, self.back, invalid)
            self.assertFalse(self.back.exists())
        bridge.convert(self.archive, self.back, ["beta", "alpha"])
        restored = torch.load(self.back, weights_only=True)
        self.assertEqual(list(restored["optimizer"]["state"]), [1])
        torch.testing.assert_close(original["optimizer"]["state"][0],
                                   restored["optimizer"]["state"][1])
        with self.assertRaises(ValueError):
            bridge.convert(self.source, self.archive)

    def test_import_rejects_ambiguous_names_modes_steps_and_slot_shapes(self):
        for fault in ("unnamed", "duplicated", "unsupported", "missing", "extra",
                      "fractional", "shape", "wrong-family", "shared", "progress", "betas"):
            with self.subTest(fault=fault):
                state = self.state()
                state["completed_steps"] = int(state["optimizer"]["state"][0]["step"])
                config = state["optimizer"]["param_groups"][0]
                slots = state["optimizer"]["state"][0]
                if fault == "unnamed":
                    del config["param_names"]
                elif fault == "duplicated":
                    config["param_names"] = ["alpha", "alpha"]
                elif fault == "unsupported":
                    config["maximize"] = True
                elif fault == "missing":
                    del slots["exp_avg"]
                elif fault == "extra":
                    slots["unknown"] = torch.ones(2)
                elif fault == "fractional":
                    slots["step"] = torch.tensor(1.5)
                elif fault == "shape":
                    slots["exp_avg"] = torch.zeros(1)
                elif fault == "wrong-family":
                    del config["betas"]
                elif fault == "betas":
                    config["betas"] = {0.8: True, 0.9: True}
                elif fault == "shared":
                    state["model"]["beta"] = state["model"]["alpha"]
                else:
                    state["completed_steps"] = 0
                torch.save(state, self.source)
                with self.assertRaises(ValueError):
                    bridge.convert(self.source, self.archive)
                self.assertFalse(self.archive.exists())
                # The optimizer snapshot can reference the live slots.
                self.optimizer.state.clear()

    def test_export_rejects_other_progress_and_duplicate_names(self):
        torch.save(self.state(), self.source)
        bridge.convert(self.source, self.archive)
        with zipfile.ZipFile(self.archive) as source:
            members = {name: source.read(name) for name in source.namelist()}
        for bad in [b'{"version":2,"state":{"epoch":1}}', b'{"version":2,"state":0}',
                    b'{"version":2,"state":2,"state":1}', b'{"version":1,"state":1}']:
            members["metadata.json"] = bad
            with zipfile.ZipFile(self.archive, "w") as archive:
                for name, value in members.items():
                    archive.writestr(name, value)
            with self.assertRaises(ValueError):
                bridge.convert(self.archive, self.back, ["alpha", "beta"])
            self.assertFalse(self.back.exists())
