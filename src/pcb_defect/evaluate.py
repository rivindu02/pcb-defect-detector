"""Benchmark on VisA PCBs: shots x seeds, with image and pixel metrics."""
import csv
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import load_mask, load_visa
from .model import heatmap, image_score, patch_distances

CALIBRATION = 20  # good boards held out of the bank to set the threshold
MAP = 112         # resolution for pixel metrics


def evaluate_category(extractor, root, category, shots, seeds):
    train, test = load_visa(root, category)
    labels = np.array([s.defective for s in test])
    masks = np.stack([load_mask(s, MAP) for s in test])

    # Test features do not depend on shots or seed, so compute them once.
    test_feats, times = [], []
    for s in test:
        t = time.perf_counter()
        test_feats.append(extractor(s.path))
        times.append(time.perf_counter() - t)

    rows = []
    for seed in seeds:
        order = random.Random(seed).sample(train, max(shots) + CALIBRATION)
        calib = [extractor(s.path) for s in order[:CALIBRATION]]
        pool = [extractor(s.path) for s in order[CALIBRATION:]]
        # Banks are nested, so each step only compares with the newly added boards.
        best, used = None, 0
        for n in sorted(shots):
            added = torch.cat(pool[used:n])
            new = [patch_distances(f, added) for f in calib + test_feats]
            best = new if best is None else [torch.minimum(a, b) for a, b in zip(best, new)]
            used = n
            threshold = np.quantile([image_score(d) for d in best[:CALIBRATION]], 0.95)
            dists = best[CALIBRATION:]
            bank = torch.cat(pool[:n])
            t = time.perf_counter()
            for f in test_feats[:10]:
                patch_distances(f, bank)
            match_ms = (time.perf_counter() - t) / 10 * 1000
            scores = np.array([image_score(d) for d in dists])
            maps = np.stack([heatmap(d, extractor.grid, MAP).numpy() for d in dists])
            flagged = scores > threshold
            rows.append({
                "category": category, "size": extractor.size, "shots": n, "seed": seed,
                "image_auroc": roc_auc_score(labels, scores),
                "pixel_auroc": roc_auc_score(masks.ravel(), maps.ravel()),
                "pixel_ap": average_precision_score(masks.ravel(), maps.ravel()),
                "recall": flagged[labels].mean(),             # defects caught
                "false_alarm": flagged[~labels].mean(),       # good boards rejected
                "extract_ms": statistics.median(times) * 1000,
                "match_ms": match_ms,
            })
            r = rows[-1]
            print(f"{category} size={extractor.size} shots={n:<3} seed={seed} "
                  f"image_auroc={r['image_auroc']:.3f} pixel_ap={r['pixel_ap']:.3f} "
                  f"recall={r['recall']:.2f} false_alarm={r['false_alarm']:.2f}", flush=True)
    return rows


def save(rows, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    keys = ["image_auroc", "pixel_auroc", "pixel_ap", "recall", "false_alarm", "extract_ms", "match_ms"]
    summary = {}
    for n in sorted({r["shots"] for r in rows}):
        sel = [r for r in rows if r["shots"] == n]
        summary[f"{n} shots"] = {k: round(float(np.mean([r[k] for r in sel])), 4) for k in keys}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
