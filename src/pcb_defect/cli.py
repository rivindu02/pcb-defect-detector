"""Commands: fit, predict, evaluate."""
import argparse
import random
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image

from .data import PCBS
from .evaluate import evaluate_category, save
from .model import Extractor, fit, heatmap, image_score, patch_distances

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
IMAGES = {".jpg", ".jpeg", ".png", ".bmp"}


def list_images(path):
    path = Path(path)
    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGES)
    if not files:
        raise SystemExit(f"no images in {path}")
    return files


def save_overlay(path, distances, grid, threshold, score, out):
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((900, 900))
        rgb = np.array(im)
    amap = heatmap(distances, grid, 448).numpy()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].imshow(rgb)
    ax[1].imshow(rgb)
    h, w = rgb.shape[:2]
    # Fixed colour scale: a good board must look cold, not be stretched to red.
    ax[1].imshow(amap, cmap="inferno", alpha=0.6, extent=(0, w, h, 0), vmin=0, vmax=2 * threshold)
    ax[0].set_title(path.name)
    ax[1].set_title(f"{'DEFECT' if score > threshold else 'OK'}  score {score:.3f} / limit {threshold:.3f}")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def cmd_fit(a):
    files = list_images(a.good)
    if len(files) < a.shots + a.calibration:
        raise SystemExit(f"need {a.shots + a.calibration} good images, found {len(files)}")
    files = random.Random(0).sample(files, a.shots + a.calibration)
    state = fit(Extractor(a.weights, a.size), files[:a.shots], files[a.shots:])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, a.out)
    print(f"saved {a.out}: {len(state['bank'])} patches, threshold {state['threshold']:.4f}")


def cmd_predict(a):
    state = torch.load(a.model, weights_only=True)
    extractor, bank = Extractor(a.weights, state["size"]), state["bank"].float()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in list_images(a.images):
        d = patch_distances(extractor(path), bank)
        score = image_score(d)
        print(f"{'DEFECT' if score > state['threshold'] else 'OK':6} {score:.4f} {path.name}")
        save_overlay(path, d, extractor.grid, state["threshold"], score, out / f"{path.stem}.png")


def cmd_evaluate(a):
    extractor = Extractor(a.weights, a.size)
    rows = []
    for category in a.categories:
        rows += evaluate_category(extractor, a.data, category, a.shots, range(a.seeds))
    save(rows, a.out)


def main():
    p = argparse.ArgumentParser(prog="pcb-defect", description=__doc__)
    p.add_argument("--weights", default=ROOT / "models/dinov2_vits14_pretrain.pth")
    sub = p.add_subparsers(required=True)

    f = sub.add_parser("fit", help="build a model from a folder of good boards")
    f.add_argument("good")
    f.add_argument("--out", default="runs/model.pt")
    f.add_argument("--shots", type=int, default=16)
    f.add_argument("--calibration", type=int, default=20)
    f.add_argument("--size", type=int, default=448)
    f.set_defaults(run=cmd_fit)

    r = sub.add_parser("predict", help="score an image or folder and write heatmaps")
    r.add_argument("images")
    r.add_argument("--model", default="runs/model.pt")
    r.add_argument("--out", default="runs/predictions")
    r.set_defaults(run=cmd_predict)

    e = sub.add_parser("evaluate", help="benchmark on VisA")
    e.add_argument("--data", default=ROOT / "data")
    e.add_argument("--categories", nargs="+", default=PCBS)
    e.add_argument("--shots", nargs="+", type=int, default=[1, 4, 16])
    e.add_argument("--seeds", type=int, default=3)
    e.add_argument("--size", type=int, default=448)
    e.add_argument("--out", default="results/visa_448.csv")
    e.set_defaults(run=cmd_evaluate)

    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
