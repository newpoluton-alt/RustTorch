"""Exercise torch.utils.data.DataLoader with two disjoint IterableDataset shards.

The reference is torch/utils/data/dataloader.py and torch/utils/data/_utils/fetch.py
at PyTorch v2.13.0, cf30153c4c131c8164ee7798e5022d810682e2cb. List collation
matches Rust VecCollate so the comparison isolates order and incomplete batches.
"""

import json

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info


class Shards(IterableDataset):
    def __iter__(self):
        worker = get_worker_info()
        assert worker is not None and worker.num_workers == 2
        return iter((range(3), range(3, 8))[worker.id])


if __name__ == "__main__":
    assert torch.__version__.split("+")[0] == "2.13.0"
    outputs = []
    for drop_last in (False, True):
        loader = DataLoader(
            Shards(), num_workers=2, batch_size=4, drop_last=drop_last,
            collate_fn=list, prefetch_factor=1, multiprocessing_context="spawn", timeout=60,
        )
        outputs.append(list(loader))
    print(json.dumps(outputs))
