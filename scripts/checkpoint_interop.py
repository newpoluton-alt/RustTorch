"""Convert trusted single-group named Adam checkpoints to or from RustTorch v2.

PyTorch v2.13.0 cf30153c4c131c8164ee7798e5022d810682e2cb
torch/optim/{optimizer,adam,adamw}.py and torch/serialization.py.
The Rust schema is defined in src/checkpoint.rs and src/optim/stateful.rs.
"""

import argparse
import json
import math
import os
from pathlib import Path
import tempfile
import zipfile

from safetensors.torch import load, save
import torch

MIB = 1024 * 1024
MEMBERS = {"model.safetensors": 512 * MIB, "optimizer.safetensors": 512 * MIB,
           "metadata.json": 256 * MIB, "optimizer.json": 256 * MIB}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(obj, keys, where):
    require(isinstance(obj, dict) and set(obj) == set(keys.split()), f"unexpected {where} fields")


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate field {key}")
        result[key] = value
    return result


def scalar(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def validate(model, slots, header, metadata):
    fields(metadata, "version state", "metadata")
    fields(header, "algorithm default_learning_rate default_weight_decay completed_steps groups steps",
           "optimizer")
    total = header["completed_steps"]
    # PyTorch's ordinary Adam counter is float32. Leave room for another exact increment.
    require(type(total) is int and 0 <= total < 2**24, "invalid completed step counter")
    require(type(metadata["version"]) is int and metadata["version"] == 2 and
            type(metadata["state"]) is int and metadata["state"] == total,
            "expected v2 progress equal to completed_steps")
    fields(header["algorithm"], "Adam", "algorithm")
    adam = header["algorithm"]["Adam"]
    fields(adam, "beta1 beta2 eps amsgrad decoupled", "Adam")
    require(all(scalar(adam[k]) and adam[k] < 1 for k in ("beta1", "beta2")) and
            scalar(adam["eps"]) and type(adam["amsgrad"]) is bool and
            type(adam["decoupled"]) is bool, "invalid Adam settings")
    require(isinstance(header["groups"], list) and len(header["groups"]) == 1, "expected one group")
    group = header["groups"][0]
    fields(group, "id learning_rate weight_decay parameters", "group")
    require(type(group["id"]) is int and group["id"] == 0, "expected group zero")
    for key in ["learning_rate", "weight_decay"]:
        require(scalar(group[key]) and scalar(header[f"default_{key}"]) and
                group[key] == header[f"default_{key}"], f"invalid or distinct default {key}")
    require(isinstance(model, dict) and 0 < len(model) <= 100_000 and len(slots) <= 100_000,
            "invalid tensor counts")
    require(all(type(name) is str and 0 < len(name.encode()) <= 4096 and name != "__metadata__"
                for name in model), "invalid parameter name")
    require(group["parameters"] == sorted(model), "expected exactly the named model parameters")
    steps = unique(header["steps"])
    require(steps.keys() == model.keys(), "steps must name every parameter")
    required = {}
    for name, count in steps.items():
        require(type(count) is int and 0 <= count <= total, "invalid parameter step")
        if count:
            for field in ["exp_avg", "exp_avg_sq"] + (["max_exp_avg_sq"] if adam["amsgrad"] else []):
                required[f"{field}/{name}"] = name
    require(required.keys() == slots.keys(), "missing or extra optimizer moments")
    storage = set()
    for tensors in (model, slots):
        for name, value in tensors.items():
            require(type(value) is torch.Tensor and value.device.type == "cpu" and
                    value.layout == torch.strided and not value.is_nested and value.is_contiguous()
                    and not value.is_neg() and not value.is_conj()
                    and value.dtype in (torch.float32, torch.float64) and not value.requires_grad
                    and value.ndim <= 64 and value.numel() > 0, f"unsupported tensor {name}")
            key = value.untyped_storage().data_ptr()
            require(key not in storage, f"shared storage at {name}")
            storage.add(key)
            if tensors is slots:
                weight = model[required[name]]
                require(value.shape == weight.shape and value.dtype == weight.dtype,
                        f"moment differs from parameter {name}")
    return adam, group, steps


def from_pytorch(source, output):
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    fields(checkpoint, "model optimizer completed_steps", "PyTorch checkpoint")
    optimizer = checkpoint["optimizer"]
    fields(optimizer, "state param_groups", "PyTorch optimizer")
    require(len(optimizer["param_groups"]) == 1, "expected one parameter group")
    g = optimizer["param_groups"][0]
    fields(g, "params param_names lr weight_decay betas eps amsgrad decoupled_weight_decay "
           "maximize capturable differentiable foreach fused", "named Adam group")
    require(all(g[k] is False for k in ("maximize", "capturable", "differentiable"))
            and all(g[k] is False or g[k] is None for k in ("foreach", "fused")),
            "unsupported optimizer execution mode")
    ids, names = g["params"], g["param_names"]
    require(isinstance(ids, list) and isinstance(names, list) and len(ids) == len(names)
            and all(type(i) is int and i >= 0 for i in ids) and len(set(ids)) == len(ids)
            and len(set(names)) == len(names), "ambiguous parameter identities")
    state = optimizer["state"]
    require(isinstance(state, dict) and all(type(i) is int for i in state) and
            state.keys() <= set(ids), "unknown state IDs")
    steps, slots = [], {}
    for i, name in zip(ids, names, strict=True):
        count = 0
        if i in state:
            item = state[i]
            fields(item, "step exp_avg exp_avg_sq" + (" max_exp_avg_sq" if g["amsgrad"] else ""),
                   "Adam state")
            step = item["step"]
            require(type(step) is torch.Tensor and step.ndim == 0 and
                    step.dtype == torch.float32 and step.item().is_integer() and step.item() > 0,
                    "expected a positive integral float32 scalar step")
            count = int(step.item())
            slots.update({f"{k}/{name}": v for k, v in item.items() if k != "step"})
        steps.append([name, count])
    require(isinstance(g["betas"], (list, tuple)) and len(g["betas"]) == 2,
            "expected two scalar Adam betas")
    beta1, beta2 = g["betas"]
    adam = dict(beta1=beta1, beta2=beta2, eps=g["eps"], amsgrad=g["amsgrad"],
                decoupled=g["decoupled_weight_decay"])
    group = dict(id=0, learning_rate=g["lr"], weight_decay=g["weight_decay"], parameters=sorted(names))
    header = dict(algorithm={"Adam": adam}, default_learning_rate=g["lr"],
                  default_weight_decay=g["weight_decay"], completed_steps=checkpoint["completed_steps"],
                  groups=[group], steps=sorted(steps))
    metadata = dict(version=2, state=checkpoint["completed_steps"])
    model = checkpoint["model"]
    validate(model, slots, header, metadata)
    members = {"model.safetensors": save(model), "optimizer.safetensors": save(slots),
               "optimizer.json": json.dumps(header, allow_nan=False).encode(),
               "metadata.json": json.dumps(metadata, allow_nan=False).encode()}
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, data in members.items():
            require(len(data) <= MEMBERS[name], f"{name} exceeds size limit")
            archive.writestr(name, data)


def to_pytorch(source, output, order):
    with zipfile.ZipFile(source) as archive:
        require(sorted(archive.namelist()) == sorted(MEMBERS), "expected four v2 members")
        for entry in archive.infolist():
            require(entry.compress_type == zipfile.ZIP_STORED and
                    entry.file_size == entry.compress_size <= MEMBERS[entry.filename],
                    "expected bounded uncompressed members")
        model = load(archive.read("model.safetensors"))
        slots = load(archive.read("optimizer.safetensors"))
        header = json.loads(archive.read("optimizer.json"), object_pairs_hook=unique)
        metadata = json.loads(archive.read("metadata.json"), object_pairs_hook=unique)
    adam, group, steps = validate(model, slots, header, metadata)
    # Optimizer.load_state_dict pairs by position, even when param_names exist.
    require(sorted(order) == group["parameters"], "order must name every parameter exactly once")
    g = dict(params=list(range(len(order))), param_names=order, lr=group["learning_rate"],
             weight_decay=group["weight_decay"], betas=(adam["beta1"], adam["beta2"]),
             eps=adam["eps"], amsgrad=adam["amsgrad"], decoupled_weight_decay=adam["decoupled"],
             maximize=False, capturable=False, differentiable=False, foreach=False, fused=False)
    state = {}
    for i, name in enumerate(order):
        if steps[name]:
            state[i] = {"step": torch.tensor(steps[name], dtype=torch.float32)}
            for key in ["exp_avg", "exp_avg_sq"] + (["max_exp_avg_sq"] if adam["amsgrad"] else []):
                state[i][key] = slots[f"{key}/{name}"]
    torch.save(dict(model=model, optimizer=dict(state=state, param_groups=[g]),
                    completed_steps=metadata["state"]), output)


def convert(source, destination, order=None):
    require(source.is_file() and not source.is_symlink() and source.stat().st_size <= 1024 * MIB,
            "expected a regular source up to 1 GiB")
    require(not destination.exists(), "destination already exists")
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        if order is None:
            from_pytorch(source, temp)
        else:
            to_pytorch(source, temp, order)
        require(temp.stat().st_size <= 1024 * MIB, "converted archive exceeds 1 GiB")
        with temp.open("rb+") as saved:
            os.fsync(saved.fileno())
        os.link(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for direction in ("from-pytorch", "to-pytorch"):
        command = commands.add_parser(direction)
        command.add_argument("source", type=Path)
        command.add_argument("destination", type=Path)
        if direction == "to-pytorch":
            command.add_argument("--parameter-order", nargs="+", required=True, metavar="NAME")
    args = parser.parse_args()
    try:
        convert(args.source, args.destination, getattr(args, "parameter_order", None))
    except (OSError, ValueError, TypeError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
