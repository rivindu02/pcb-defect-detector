import numpy as np
import pytest
import torch
from PIL import Image

from pcb_defect.data import Sample, load_mask
from pcb_defect.model import fit, heatmap, image_score, patch_distances


def unit(n, seed=0):
    x = torch.randn(n, 384, generator=torch.Generator().manual_seed(seed))
    return x / x.norm(dim=1, keepdim=True)


def test_known_patch_has_zero_distance_and_new_patch_does_not():
    bank = unit(50)
    d = patch_distances(torch.cat([bank[:3], -bank[:1]]), bank)
    assert torch.allclose(d[:3], torch.zeros(3), atol=1e-5)
    assert d[3] > 0.5


def test_small_defect_raises_image_score():
    good = torch.full((1024,), 0.1)
    bad = good.clone()
    bad[:10] = 0.9
    assert image_score(good) == pytest.approx(0.1)
    assert image_score(bad) == pytest.approx(0.9)


def test_heatmap_keeps_defect_position():
    d = torch.zeros(32 * 32)
    d[5 * 32 + 20] = 1  # row 5, column 20
    m = heatmap(d, 32, 320)
    y, x = divmod(int(m.argmax()), 320)
    assert y // 10 == 5 and x // 10 == 20


def test_thin_scratch_survives_mask_downscale(tmp_path):
    full = np.zeros((1000, 1500), np.uint8)
    full[501, 300:900] = 1
    Image.fromarray(full).save(tmp_path / "m.png")
    m = load_mask(Sample(tmp_path, True, tmp_path / "m.png"), 100)
    assert m[50, 20:60].all() and m.sum() == 40


def test_calibration_must_be_held_out():
    with pytest.raises(ValueError, match="calibration"):
        fit(None, ["a.jpg"], ["a.jpg"])
