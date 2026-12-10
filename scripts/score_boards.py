"""Score every VisA PCB test board once (16 good boards, seed 0) and keep the raw data for the figures.

Writes results/scores_seed0.csv and runs/distances_seed0.npz. Takes about 15 minutes on a laptop CPU.
"""
import csv
import random
from pathlib import Path

import numpy as np

from pcb_defect.data import PCBS, load_visa
from pcb_defect.model import Extractor, fit, image_score, patch_distances

ROOT = Path(__file__).resolve().parents[1]
SHOTS, CALIBRATION = 16, 20

extractor = Extractor(ROOT / "models/dinov2_vits14_pretrain.pth")
rows, distances = [], {}
for category in PCBS:
    train, test = load_visa(ROOT / "data", category)
    # Same selection as evaluate.py with seed 0, so the numbers match results/visa_448.csv.
    order = [s.path for s in random.Random(0).sample(train, SHOTS + CALIBRATION)]
    state = fit(extractor, order[CALIBRATION:], order[:CALIBRATION])
    bank = state["bank"].float()
    for s in test:
        d = patch_distances(extractor(s.path), bank)
        name = str(s.path.relative_to(ROOT / "data"))
        distances[name] = d.numpy()
        rows.append({"category": category, "image": name,
                     "mask": str(s.mask.relative_to(ROOT / "data")) if s.mask else "",
                     "defective": int(s.defective), "score": round(image_score(d), 5),
                     "limit": round(state["threshold"], 5)})
    print(category, "done", flush=True)

with (ROOT / "results/scores_seed0.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows(rows)
(ROOT / "runs").mkdir(exist_ok=True)
np.savez_compressed(ROOT / "runs/distances_seed0.npz", **distances)
