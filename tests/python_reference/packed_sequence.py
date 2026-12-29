"""CPU oracle for torch.nn.utils.rnn and torch.nn recurrent modules.

Uses public APIs from torch/nn/utils/rnn.py and torch/nn/modules/rnn.py at
PyTorch v2.13.0 cf30153c4c131c8164ee7798e5022d810682e2cb. Generate locally
with scripts/run-python-parity.sh. No upstream implementation is copied.
"""

from pathlib import Path
import sys

import torch
from torch.nn.utils.rnn import (
    invert_permutation, pack_padded_sequence, pack_sequence, pad_packed_sequence,
    pad_sequence, unpack_sequence, unpad_sequence,
)

from common import write_json
from sequence import values


def record(value):
    return {"shape": list(value.shape), "data": value.detach().flatten().tolist()}


def example(family, *, batch_first=False, enforce_sorted=False, explicit=True,
            bidirectional=False, layers=1, bias=True, projection=0, dropout=0.0):
    options = dict(batch_first=batch_first, bidirectional=bidirectional,
                   num_layers=layers, bias=bias, dropout=dropout)
    torch.manual_seed(127)
    if family == "lstm":
        model = torch.nn.LSTM(2, 3, proj_size=projection, **options)
    elif family == "gru":
        model = torch.nn.GRU(2, 3, **options)
    else:
        model = torch.nn.RNN(2, 3, nonlinearity=family, **options)

    lengths = [4, 3, 3, 1] if enforce_sorted else [2, 3, 1, 4]
    x = values((4, 5, 2) if batch_first else (5, 4, 2))
    packed = pack_padded_sequence(x, lengths, batch_first, enforce_sorted)
    states = []
    if explicit:
        depth = layers * (2 if bidirectional else 1)
        states.append(values((depth, 4, projection or 3), 0.1))
        if family == "lstm":
            states.append(values((depth, 4, 3), -0.1))
    initial = None if not states else tuple(states) if family == "lstm" else states[0]
    torch.manual_seed(541)
    output, final = model(packed, initial)
    final = final if family == "lstm" else (final,)
    dense, restored = pad_packed_sequence(output, not batch_first, -0.5, 6)
    assert restored.tolist() == lengths
    loss = dense.square().mean()
    for state in final:
        loss = loss + state.square().mean()
    loss.backward()
    return dict(
        family=family, batch_first=batch_first, bidirectional=bidirectional,
        layers=layers, bias=bias, projection=projection, dropout=dropout,
        lengths=lengths, enforce_sorted=enforce_sorted, input=record(x),
        states=[record(t) for t in states], data=record(packed.data),
        batch_sizes=output.batch_sizes.tolist(),
        order=None if enforce_sorted else output.sorted_indices.tolist(),
        inverse=None if enforce_sorted else output.unsorted_indices.tolist(),
        output=record(output.data), dense=record(dense),
        final_states=[record(t) for t in final],
        input_grads=[record(t.grad) for t in (x, *states)],
        parameter_grads={name: record(p.grad) for name, p in model.named_parameters()},
    )


def sequence_lists():
    lengths = [2, 1, 4, 2]
    items = [values((n, 2), 0.1 * i) for i, n in enumerate(lengths)]
    left = pad_sequence(items, True, -0.5, "left")
    right = pad_sequence(items, False, 0.25, "right")
    # Python's time-first unpad may transpose its argument in place.
    prefixes = unpad_sequence(right.clone(), torch.tensor(lengths), False)
    packed = pack_sequence(items, False).to(device="cpu", dtype=torch.double)
    restored = unpack_sequence(packed)
    loss = left.square().sum() + right.square().sum()
    for prefix, sequence in zip(prefixes, restored, strict=True):
        loss = loss + prefix.square().sum() + sequence.square().sum()
    loss.backward()
    return dict(
        lengths=lengths, inputs=[record(x) for x in items],
        left=record(left), right=record(right),
        prefixes=[record(x) for x in prefixes],
        restored=[record(x) for x in restored],
        packed=record(packed.data), is_cuda=packed.is_cuda, is_pinned=packed.is_pinned(),
        inverse=invert_permutation(packed.sorted_indices).tolist(),
        grads=[record(x.grad) for x in items],
    )


def rejection_cases():
    x = torch.ones(2, 3, 2)
    batch = pack_padded_sequence(x, [1, 2], True, False)
    model = torch.nn.LSTM(2, 3)
    valid = torch.zeros(1, 2, 3)
    bad = torch.zeros(1, 2, 4)
    checks = {
        "length_count": lambda: pack_padded_sequence(x, [1], True),
        "zero_length": lambda: pack_padded_sequence(x, [2, 0], True),
        "unsorted": lambda: pack_padded_sequence(x, [1, 2], True),
        "total_length": lambda: pad_packed_sequence(batch, total_length=1),
        "hidden_width": lambda: model(batch, (bad, valid)),
        "cell_width": lambda: model(batch, (valid, bad)),
    }
    for name, check in checks.items():
        try:
            check()
        except (RuntimeError, ValueError):
            continue
        raise AssertionError(f"PyTorch accepted {name}")
    return list(checks)


if __name__ == "__main__":
    examples = [
        example("tanh", explicit=False, enforce_sorted=True),
        example("relu", batch_first=True, bias=False, bidirectional=True),
        example("gru", batch_first=True, explicit=False),
        example("gru", layers=2, bidirectional=True, dropout=0.3),
        example("lstm", layers=2, batch_first=True, bidirectional=True),
        example("lstm", projection=2, bias=False),
    ]
    write_json(Path(sys.argv[1]) / "packed_sequence.json",
               {"examples": examples, "rejections": rejection_cases(), "lists": sequence_lists()})
