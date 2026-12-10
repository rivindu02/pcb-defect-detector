"""Patch-memory anomaly detector on frozen DINOv2 features.

Fit:   store the patch features of a few good boards.
Score: for every patch of a new board, distance to the nearest stored patch.
"""
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image

PATCH = 14
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class Extractor:
    """DINOv2 ViT-S/14: image path -> L2-normalised patch features [patches, 384]."""

    def __init__(self, weights, size=448):
        if size % PATCH:
            raise ValueError(f"size must be a multiple of {PATCH}, got {size}")
        if not Path(weights).is_file():
            raise FileNotFoundError(f"DINOv2 weights not found: {weights}")
        self.size, self.grid = size, size // PATCH
        # timm's own filter converts Meta's original checkpoint, including position embeddings.
        self.net = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=size,
            pretrained_cfg_overlay={"file": str(weights)},
        ).eval()

    def load(self, path):
        with Image.open(path) as im:
            im = im.convert("RGB").resize((self.size, self.size), Image.Resampling.BICUBIC)
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255
        return (x - MEAN) / STD

    @torch.inference_mode()
    def __call__(self, path):
        tokens = self.net.forward_features(self.load(path)[None])
        return F.normalize(tokens[0, self.net.num_prefix_tokens:], dim=-1)


def patch_distances(features, bank):
    """Cosine distance from each patch to its nearest neighbour in the bank."""
    return 1 - (features @ bank.T).amax(dim=1)


def image_score(distances, top=0.01):
    """Mean of the worst 1% of patches: less noisy than a single maximum."""
    k = max(1, round(len(distances) * top))
    return distances.topk(k).values.mean().item()


def heatmap(distances, grid, out_size):
    """Patch distances -> smooth [out_size, out_size] map."""
    m = distances.view(1, 1, grid, grid)
    return F.interpolate(m, size=(out_size, out_size), mode="bicubic", align_corners=False)[0, 0]


def fit(extractor, good_paths, calibration_paths, quantile=0.95):
    """Build the bank, then set the threshold on good boards that are NOT in the bank."""
    if set(good_paths) & set(calibration_paths):
        raise ValueError("calibration boards must not also be in the bank")
    if not good_paths or not calibration_paths:
        raise ValueError("need at least one bank board and one calibration board")
    bank = torch.cat([extractor(p) for p in good_paths])
    scores = [image_score(patch_distances(extractor(p), bank)) for p in calibration_paths]
    return {"bank": bank.half(), "threshold": float(np.quantile(scores, quantile)), "size": extractor.size}
