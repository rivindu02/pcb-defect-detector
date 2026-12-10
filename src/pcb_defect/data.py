"""VisA dataset reader (official one-class split)."""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

PCBS = ["pcb1", "pcb2", "pcb3", "pcb4"]


@dataclass(frozen=True)
class Sample:
    path: Path
    defective: bool
    mask: Path | None


def load_visa(root, category):
    """Return (train, test). Train holds good boards only."""
    root = Path(root)
    split = {"train": [], "test": []}
    with (root / "split_csv" / "1cls.csv").open() as f:
        for row in csv.DictReader(f):
            if row["object"] == category:
                mask = root / row["mask"] if row["mask"] else None
                split[row["split"]].append(Sample(root / row["image"], row["label"] != "normal", mask))
    if not split["train"] or not split["test"]:
        raise ValueError(f"no samples for {category!r} in {root}")
    if any(s.defective for s in split["train"]):
        raise ValueError("defective board in the training split")
    return split["train"], split["test"]


def load_mask(sample, size):
    """Ground-truth defect mask as bool [size, size]. Good boards give all False."""
    if sample.mask is None:
        return np.zeros((size, size), bool)
    with Image.open(sample.mask) as im:
        full = np.array(im)
    # Block-wise max keeps thin scratches that nearest-neighbour resizing would drop.
    ys, xs = np.nonzero(full if full.ndim == 2 else full.any(axis=2))
    out = np.zeros((size, size), bool)
    out[ys * size // full.shape[0], xs * size // full.shape[1]] = True
    return out
