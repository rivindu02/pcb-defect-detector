"""Build every README figure from saved results. Run scripts/score_boards.py first.

Example boards are chosen by rule, not by eye: for each board type, the defective board
with the median score among those caught (or missed).
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image

from pcb_defect.data import PCBS, Sample, load_mask
from pcb_defect.model import heatmap

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets"
INK, MUTED, GRID, GOOD, BAD = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})

scores = list(csv.DictReader((ROOT / "results/scores_seed0.csv").open()))
for r in scores:
    r["score"], r["limit"], r["defective"] = float(r["score"]), float(r["limit"]), r["defective"] == "1"
distances = np.load(ROOT / "runs/distances_seed0.npz")


def example(category, caught):
    pool = sorted((r for r in scores if r["category"] == category and r["defective"]
                   and (r["score"] > r["limit"]) == caught), key=lambda r: r["score"])
    return pool[len(pool) // 2]


def photo(row):
    with Image.open(ROOT / "data" / row["image"]) as im:
        return np.array(im.convert("RGB").resize((720, 540)))


def defect_mask(row):
    with Image.open(ROOT / "data" / row["mask"]) as im:
        m = np.array(im)
    m = (m if m.ndim == 2 else m.any(axis=2)) > 0
    return np.array(Image.fromarray((m * 255).astype(np.uint8)).resize((720, 540)))


def draw_heatmap(ax, row):
    amap = heatmap(torch.from_numpy(distances[row["image"]]), 32, 448).numpy()
    ax.imshow(photo(row))
    ax.imshow(amap, cmap="inferno", alpha=0.6, extent=(0, 720, 540, 0), vmin=0, vmax=2 * row["limit"])


def boards(rows, name, title):
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.3))
    for ax, row in zip(axes.T, rows):
        ax[0].imshow(photo(row))
        ax[0].contour(defect_mask(row), levels=[127], colors="#00e5ff", linewidths=1.5)
        draw_heatmap(ax[1], row)
        ax[0].set_title(f"{row['category']} / {Path(row['image']).stem}", fontsize=10)
        ax[1].set_title(f"score {row['score']:.3f}, limit {row['limit']:.3f}", fontsize=10)
        for a in ax:
            a.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=100)
    plt.close(fig)


def demo_gif(rows):
    frames = []
    for row in rows:
        for step in range(2):
            fig, ax = plt.subplots(figsize=(6.4, 5.2))
            if step:
                draw_heatmap(ax, row)
                ax.set_title(f"DEFECT   score {row['score']:.3f} / limit {row['limit']:.3f}", fontweight="bold")
            else:
                ax.imshow(photo(row))
                ax.set_title(f"{row['category']}: new board", fontweight="bold")
            ax.axis("off")
            fig.tight_layout()
            fig.canvas.draw()
            frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
            plt.close(fig)
    frames = [f.quantize(256, method=Image.Quantize.MAXCOVERAGE) for f in frames]
    frames[0].save(OUT / "demo.gif", save_all=True, append_images=frames[1:], duration=[1100, 2000] * len(rows), loop=0)


def score_chart():
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.9))
    rng = np.random.default_rng(0)
    for ax, c in zip(axes, PCBS):
        rows = [r for r in scores if r["category"] == c]
        for x, (bad, color) in enumerate(((False, GOOD), (True, BAD))):
            v = [r["score"] for r in rows if r["defective"] == bad]
            ax.scatter(x + rng.uniform(-0.28, 0.28, len(v)), v, s=26, color=color, edgecolor="white", linewidth=0.6)
        ax.axhline(rows[0]["limit"], color=INK, linewidth=1.2)
        ax.text(1.52, rows[0]["limit"], "limit", va="center", fontsize=9)
        ax.set(title=c, xlim=(-0.5, 1.5), xticks=[0, 1], xticklabels=["good", "defective"])
        ax.grid(axis="x", visible=False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("board score (higher = stranger)")
    fig.suptitle("Scores of 802 test boards. Above the line is flagged. (16 good boards, seed 0)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "scores.png", dpi=110)
    plt.close(fig)


def shots_chart():
    runs = defaultdict(list)
    for r in csv.DictReader((ROOT / "results/visa_448.csv").open()):
        runs[r["category"], int(r["shots"])].append(float(r["image_auroc"]))
    shots = sorted({s for _, s in runs})
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), sharey=True)
    for ax, c in zip(axes, PCBS):
        means = [np.mean(runs[c, s]) for s in shots]
        ax.plot(range(len(shots)), means, color=GOOD, linewidth=2)
        for x, s in enumerate(shots):
            ax.scatter([x] * len(runs[c, s]), runs[c, s], s=42, color=GOOD, edgecolor="white", linewidth=1.2, zorder=3)
        ax.annotate(f"{means[-1]:.2f}", (len(shots) - 1, means[-1]), xytext=(10, 0), textcoords="offset points",
                    va="center", fontweight="bold")
        ax.set(title=c, xticks=range(len(shots)), xticklabels=shots, xlim=(-0.3, len(shots) - 0.4), ylim=(0.4, 1))
        ax.grid(axis="x", visible=False)
        ax.tick_params(length=0)
        ax.set_xlabel("good boards in bank")
    axes[0].set_ylabel("image AUROC")
    fig.suptitle("Image AUROC by number of good boards. Dots: 3 random selections. Line: mean. (0.5 = guessing)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "shots.png", dpi=110)
    plt.close(fig)


OUT.mkdir(exist_ok=True)
caught, missed = [example(c, True) for c in PCBS], [example(c, False) for c in PCBS]
boards(caught, "caught.png", "Caught: true defect outlined (top), model heatmap (bottom)")
boards(missed, "missed.png", "Missed: true defect outlined (top), model heatmap (bottom)")
demo_gif(caught)
score_chart()
shots_chart()
def peak_on_defect(row):
    """Is the strangest patch on the true defect, or touching it (one patch of slack)?"""
    y, x = divmod(int(distances[row["image"]].argmax()), 32)
    mask = load_mask(Sample(None, True, ROOT / "data" / row["mask"]), 32)
    return mask[max(0, y - 1):y + 2, max(0, x - 1):x + 2].any()


for c in PCBS:
    rows = [r for r in scores if r["category"] == c]
    right_place = sum(peak_on_defect(r) for r in rows if r["defective"] and r["score"] > r["limit"])
    hit = [r["score"] > r["limit"] for r in rows if r["defective"]]
    false = [r["score"] > r["limit"] for r in rows if not r["defective"]]
    print(f"{c}: caught {sum(hit)}/{len(hit)}, false alarms {sum(false)}/{len(false)}, "
          f"caught with the peak on the defect {right_place}/{sum(hit)}")
