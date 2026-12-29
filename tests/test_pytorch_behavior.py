from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHECKER = load_module('checker', 'check-compatibility.py')
BEHAVIOR = load_module('behavior', 'pytorch_behavior.py')


class BehaviorTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.document = tomllib.loads((ROOT / 'compat/pytorch_behavior.toml').read_text())
        self.case = next(case for case in self.document["case"]
                         if case["id"] == "index-select.repeated-rows.backward")
        case_id = self.case["id"]
        self.document["case"] = [self.case]
        self.inventory = {
            "pytorch_commit": self.document["pytorch_commit"],
            "pytorch_version": "2.13.0",
            "symbols": [{"id": self.case["inventory_id"]}],
        }
        self.mapping = {self.case["inventory_id"]: self.case["ledger"]}
        receipt_path = "compat/results/index-select-macos-arm64.json"
        self.document["observations"] = [receipt_path]
        self.receipt = self.root / receipt_path
        paths = [
            "src/tensor.rs", "Cargo.lock", receipt_path, self.case["documentation"],
            self.case["rust_test"].split("::")[0], self.case["reference_test"].split("::")[0],
        ]
        for path in paths:
            destination = self.root / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, destination)
        receipt = json.loads(self.receipt.read_text())
        for field in ["cases", "fingerprints"]:
            receipt[field] = {case_id: receipt[field][case_id]}
        self.receipt.write_text(json.dumps(receipt))

    def errors(self):
        errors = BEHAVIOR.validate_behavior(
            self.root, self.document, self.inventory, self.mapping, CHECKER._validate_evidence
        )
        return "\n".join(errors)

    def test_snapshot_is_valid(self):
        self.assertEqual(self.errors(), '')

    def test_grouped_execution_requires_one_result_per_exact_id(self):
        requests = {"x": "python:torch.abs", "y": "python:torch.sin"}
        actual = {"y": 2, "x": 1}
        expected = {"x": 1, "y": 2}
        paired = BEHAVIOR.paired_results(requests, actual, expected)
        self.assertEqual(paired["x"], {"rust": 1, "reference": 1, "outcome": "executed"})
        for broken in ({"x": 1}, {"x": 1, "z": 2}, {**actual, "z": 3}, []):
            with self.assertRaisesRegex(ValueError, "case IDs"):
                BEHAVIOR.paired_results(requests, broken, expected)
            with self.assertRaisesRegex(ValueError, "case IDs"):
                BEHAVIOR.paired_results(requests, actual, broken)
        self.case["grouped"] = 1
        self.assertIn("grouped must be a boolean", self.errors())

    def grouped_cases(self, reference):
        (self.root / "probe.py").write_text(reference)
        (self.root / "probe.rs").touch()
        return [
            dict(self.case, id=name, inventory_id=f"python:torch.{name}", grouped=True,
                 reference_test="probe.py::observe", rust_test="probe.rs::observe")
            for name in ("abs", "exp", "sin", "log")
        ]

    def run_group(self, cases, cargo):
        cache = {}
        with patch.object(BEHAVIOR.subprocess, "run", side_effect=cargo) as run, patch("builtins.print"):
            results = {
                case["id"]: BEHAVIOR.execute_cell(self.root, case, "cpu", self.root, cases, cache)
                for case in cases if case["devices"]["cpu"] != "upstream_inapplicable"
                and case["rust_test"] == "probe.rs::observe" and case["grouped"]
            }
        return results, run.call_count

    def test_grouped_python_failure_preserves_selected_siblings_only(self):
        cases = self.grouped_cases("""
def observe(device, requests):
    if "sin" in requests:
        raise NotImplementedError("no sin kernel")
    return requests
""")
        cases[1]["devices"] = {"cpu": "upstream_inapplicable"}
        cases += [dict(cases[0], id="other", rust_test="different.rs::observe"),
                  dict(cases[0], id="ungrouped", grouped=False)]
        selected = BEHAVIOR.select_cases(cases, ["abs", "exp", "sin", "other", "ungrouped"])

        def cargo(cmd, *, env, **kwargs):
            self.assertEqual(json.loads(env["RUSTTORCH_BEHAVIOR_CASES"]), ["abs"])
            Path(env["RUSTTORCH_BEHAVIOR_OUTPUT"]).write_text('{"abs": 1}')
            return subprocess.CompletedProcess(cmd, 0, stdout="")

        results, calls = self.run_group(selected, cargo)
        self.assertEqual(calls, 1)
        self.assertEqual(set(results), {"abs", "sin"})
        self.assertEqual(results["abs"], {"outcome": "executed", "rust": 1, "reference": "python:torch.abs"})
        self.assertEqual(results["sin"], {"outcome": "error", "reason": "no sin kernel"})

    def test_grouped_rust_failure_bisects_with_fresh_outputs_and_caches_results(self):
        cases = self.grouped_cases("def observe(device, requests): return requests")
        batches = []

        def cargo(cmd, *, env, **kwargs):
            ids = json.loads(env["RUSTTORCH_BEHAVIOR_CASES"])
            batches.append(ids)
            path = Path(env["RUSTTORCH_BEHAVIOR_OUTPUT"])
            self.assertFalse(path.exists())
            path.write_text(json.dumps({key: key for key in ids}))
            return subprocess.CompletedProcess(cmd, 101 if "exp" in ids else 0,
                                               stdout="running 1 test\n")

        results, calls = self.run_group(cases, cargo)
        self.assertEqual(calls, 5)
        self.assertEqual(batches, [["abs", "exp", "sin", "log"], ["abs", "exp"],
                                   ["abs"], ["exp"], ["sin", "log"]])
        self.assertEqual(results["exp"]["outcome"], "error")
        for key in ("abs", "sin", "log"):
            self.assertEqual(results[key]["rust"], key)
            self.assertEqual(results[key]["reference"], f"python:torch.{key}")

    def test_grouped_build_and_protocol_failures_do_not_retry(self):
        def build_failure(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 101, stdout="", stderr="could not compile")

        def missing_ids(cmd, *, env, **kwargs):
            Path(env["RUSTTORCH_BEHAVIOR_OUTPUT"]).write_text('{"abs": 1}')
            return subprocess.CompletedProcess(cmd, 0, stdout="")

        for reference, cargo, attempts in [
            ("requests", build_failure, 1),
            ("requests", missing_ids, 1),
            ("{'invalid': 1}", missing_ids, 0),
        ]:
            with self.subTest(reference=reference, cargo=cargo):
                cases = self.grouped_cases(f"def observe(device, requests): return {reference}")
                results, calls = self.run_group(cases, cargo)
                self.assertEqual(calls, attempts)
                self.assertTrue(all(cell["outcome"] == "error" for cell in results.values()))

    def test_select_cases_defaults_to_full_matrix_and_preserves_manifest_order(self):
        cases = [{"id": name} for name in ("first", "second", "third")]
        self.assertEqual(BEHAVIOR.select_cases(cases, None), cases)
        self.assertEqual(BEHAVIOR.select_cases(cases, ["third", "first"]), cases[::2])

    def test_bad_filter_cannot_silently_reduce_device_obligations(self):
        for selected in (["first", "typo"], ["firs"], ["first", "first"], []):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                BEHAVIOR.select_cases([{"id": "first"}], selected)

    def test_rejects_duplicate_and_missing_case_ids(self):
        self.document['case'].append(copy.deepcopy(self.case))
        self.assertIn('duplicate', self.errors())
        del self.case['id']
        self.assertIn('id', self.errors())

    def test_rejects_unknown_inventory_and_ledger(self):
        self.case['ledger'] = 'unknown'
        self.assertIn('ledger', self.errors())
        self.case['inventory_id'] = 'unknown'
        self.assertIn('inventory', self.errors())

    def test_device_obligations_cannot_be_dropped(self):
        self.document["case"] = [self.case]
        self.document["observations"] = []
        self.case["devices"] = {"cpu": "untested"}
        self.assertIn("device matrix", self.errors())

    def test_requires_runnable_evidence(self):
        self.case['rust_test'] += '_absent'
        self.case['reference_test'] += '_absent'
        errors = self.errors()
        self.assertIn('test declaration', errors)
        self.assertIn('reference', errors)

    def test_rejects_hardware_skip_as_pass(self):
        receipt = json.loads(self.receipt.read_text())
        receipt['cases'][self.case['id']]['cpu'] = {'outcome': 'skipped', 'reason': 'hardware unavailable'}
        self.receipt.write_text(json.dumps(receipt))
        self.assertIn('untested', self.errors())

    def test_rejects_wrong_hardware_and_changed_numeric_output(self):
        receipt = json.loads(self.receipt.read_text())
        cell = receipt['cases'][self.case['id']]['cpu']
        cell['rust']['device'] = 'cuda'
        cell['rust']['values']['gradient'][0] += 1.0
        self.receipt.write_text(json.dumps(receipt))
        self.assertIn('fail', self.errors())

    def test_rejects_unbound_or_stale_proof(self):
        receipt = json.loads(self.receipt.read_text())
        receipt['environment']['torch_commit'] = '0' * 40
        self.receipt.write_text(json.dumps(receipt))
        self.assertIn('torch', self.errors())
        self.receipt.unlink()
        self.assertIn('observation', self.errors())

    def test_untested_does_not_mean_upstream_inapplicable(self):
        self.case['devices']['cuda'] = 'upstream_inapplicable'
        self.assertIn('restriction', self.errors())

    def test_rejects_invalid_tolerance(self):
        self.case['tolerance']['atol'] = float('nan')
        self.assertIn('tolerance', self.errors())

    def test_rejects_reference_path_outside_repository(self):
        self.case['reference_test'] = '../outside.py::test_repeated_rows'
        self.assertIn('malformed', self.errors())

    def test_rejects_execution_on_gpu_missing_from_environment(self):
        receipt = json.loads(self.receipt.read_text())
        del receipt["environment"]["devices"]["mps"]
        self.receipt.write_text(json.dumps(receipt))
        self.assertIn("untested hardware", self.errors())

    def test_requires_all_observation_fields_on_both_sides(self):
        receipt = json.loads(self.receipt.read_text())
        cell = receipt["cases"][self.case["id"]]["cpu"]
        for side in ["rust", "reference"]:
            del cell[side]["values"]["gradient"]
        self.receipt.write_text(json.dumps(receipt))
        self.assertIn("fail", self.errors())

    def test_changed_production_source_invalidates_previous_pass(self):
        path = self.root / "src/tensor.rs"
        path.write_text(path.read_text() + "\n// implementation changed\n")
        self.assertIn("changed case", self.errors())

    def test_rejects_matching_but_truncated_values(self):
        receipt = json.loads(self.receipt.read_text())
        cell = receipt["cases"][self.case["id"]]["cpu"]
        for side in ["rust", "reference"]:
            cell[side]["values"]["gradient"] = []
        self.receipt.write_text(json.dumps(receipt))
        self.assertIn("fail", self.errors())

    def test_does_not_reuse_receipt_after_test_changed(self):
        source = self.root / self.case["reference_test"].split("::")[0]
        source.write_text(source.read_text() + "\n# changed\n")
        self.assertIn("changed case", self.errors())

    def test_strict_execution_requires_real_hardware_and_applicable_cases(self):
        cases = [self.case]
        with self.assertRaisesRegex(ValueError, "cuda.*unavailable"):
            BEHAVIOR.require_device(cases, {"cpu": "arm64"}, "cuda")
        self.case["devices"]["cuda"] = "upstream_inapplicable"
        with self.assertRaisesRegex(ValueError, "applicable"):
            BEHAVIOR.require_device(cases, {"cpu": "x86_64", "cuda": "GPU"}, "cuda")
        BEHAVIOR.require_device(cases, {"cpu": "arm64"}, "cpu")
        BEHAVIOR.require_device(cases, {"cpu": "arm64"}, None)
