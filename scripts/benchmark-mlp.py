"""Time a single-threaded CPU MLP in PyTorch, tch and RustTorch on shared data."""

import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time
import tomllib

from safetensors.torch import load_file, save_file
import torch


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TOLERANCE = {"rtol": 1e-5, "atol": 1e-6}


def cpu_name():
    if model := os.getenv("RUSTTORCH_BENCH_HARDWARE"):
        return model
    try:
        if platform.system() == "Darwin":
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL,
            ).strip()
        if Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.partition(":")[2].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return f"{platform.processor() or platform.machine()} (model unavailable)"


def environment(debug):
    packages = tomllib.loads((ROOT / "Cargo.lock").read_text())["package"]
    versions = {p["name"]: p["version"] for p in packages if p["name"] in ("rusttorch", "tch")}
    return {
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torch_revision": torch.version.git_version,
        "rustc": subprocess.check_output(["rustc", "--version"], text=True, cwd=ROOT).strip(),
        "cargo_profile": "dev" if debug else "release",
        "intra_op_threads": torch.get_num_threads(),
        "inter_op_threads": torch.get_num_interop_threads(),
        **versions,
    }


def measure(work, args):
    for _ in range(args.warmup):
        work()
    seconds = []
    for _ in range(args.samples):
        start = time.perf_counter_ns()
        result = work()
        seconds.append((time.perf_counter_ns() - start) / 1e9)
        del result
    return seconds


def summary(seconds):
    return {
        "seconds": seconds,
        "mean_seconds": statistics.fmean(seconds),
        "median_seconds": statistics.median(seconds),
        "population_variance_seconds_squared": statistics.pvariance(seconds),
    }


def compare(directory, args):
    torch.manual_seed(SEED)
    x = torch.randn(64, 128)
    y = torch.randn(64, 32)
    model = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.ReLU(), torch.nn.Linear(256, 32))
    save_file({"x": x, "y": y}, directory / "batch.safetensors")
    save_file(model.state_dict(), directory / "initial.safetensors")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, foreach=False, fused=False)

    @torch.no_grad()
    def inference():
        return model(x)

    def train():
        loss = torch.nn.functional.mse_loss(model(x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    command = ["cargo", "run", "--quiet", "--locked", "--offline", "--example", "benchmark_mlp"]
    if not args.debug:
        command.append("--release")
    command += ["--", str(directory), str(args.warmup), str(args.samples)]
    times = json.loads(subprocess.check_output(command, cwd=ROOT, text=True))

    model.eval()
    initial = inference()
    times["pytorch"] = {"inference": measure(inference, args)}
    model.train()
    times["pytorch"]["training"] = measure(train, args)
    model.eval()
    expected = {"initial": initial, "final": inference(), **model.state_dict()}
    errors = {}
    for name in ("tch", "rusttorch"):
        observed = load_file(directory / f"{name}-predictions.safetensors")
        observed.update(load_file(directory / f"{name}.safetensors"))
        torch.testing.assert_close(observed, expected, **TOLERANCE)
        errors[name] = {key: (observed[key] - ref).abs().max().item() for key, ref in expected.items()}
    return {
        "environment": environment(args.debug),
        "workload": {
            "model": "Linear(128,256), ReLU, Linear(256,32)",
            "device": "cpu", "dtype": "float32", "batch": 64, "seed": SEED,
            "loss": "mean squared error", "optimizer": "SGD(lr=0.01, momentum=0)",
            "warmup": args.warmup, "samples": args.samples,
            "steps_including_warmup": args.warmup + args.samples,
            "order": ["tch", "rusttorch", "pytorch"],
        },
        "verification": {"reference": "pytorch", "max_absolute_errors": errors, **TOLERANCE},
        "timings": {name: {task: summary(raw) for task, raw in tasks.items()}
                    for name, tasks in times.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--debug", action="store_true", help="use the Cargo dev profile for smoke tests")
    args = parser.parse_args()
    if not 0 <= args.warmup <= 1_000_000 or not 1 <= args.samples <= 1_000_000:
        parser.error("warmup must be in 0..1000000 and samples in 1..1000000")
    if os.environ.get("LIBTORCH_USE_PYTORCH") != "1":
        parser.error("first activate the locked environment with . scripts/dev-env.sh")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with tempfile.TemporaryDirectory(prefix="rusttorch-mlp-") as directory:
        print(json.dumps(compare(Path(directory), args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
