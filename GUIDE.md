# PCB defect detector: guide and analysis

Written 2026-12-10. All results were measured on one laptop (i7-13700H, CPU only).

## 1. Summary

Defects are rare and varied, so collecting examples of each kind is hard. Good boards are easy to find. This project learns only what *good* looks like and flags anything different.

With 16 good boards, averaged over four board types and three random selections:

| Measure | Result | Meaning |
|---|---|---|
| Image AUROC | **0.90** | A random defective board scores higher than a random good one 90% of the time |
| Recall | **73%** | Defective boards caught at the automatic limit |
| False alarms | **12%** | Good boards wrongly flagged |
| Time per board | about **0.94 s** | On battery; 0.82 s of it is loading the image and running DINOv2 |

**Verdict:** a useful baseline, but not ready for real inspection. It misses about one defective board in four. Section 5 lists the most promising improvements.

## 2. How it works

```
FIT      16 good boards ──► DINOv2 ──► 16 × 1024 patch features ──► memory bank
         20 other good boards ──► score each ──► 95th percentile ──► limit

PREDICT  new board ──► DINOv2 ──► 1024 patches ──► distance to nearest stored patch
                                                        ├──► heatmap (where)
                                                        └──► mean of worst 1% ──► above limit? DEFECT
```

1. **Resize** the photo to 448 × 448. DINOv2 cuts it into 14 px patches: 32 × 32 = 1024 patches.
2. **Describe** each patch with 384 numbers. DINOv2 learned these from a huge set of ordinary images, and its weights are never changed here.
3. **Compare** each patch with every stored good patch, using cosine distance. A solder joint that looks like a stored solder joint gets a distance near 0. A scratch matches nothing, so its distance is high.
4. **Score** the board by averaging its worst 1% of patches (10 of 1024). A single worst patch would be too sensitive to noise, and an average over all patches would hide a small defect.
5. **Set the limit** from 20 good boards that are *not* in the bank. Boards in the bank would score near 0 and give a limit that is far too low. The code refuses to mix the two.

This follows the approach of two papers: **PatchCore** (a memory bank of patch features) and **AnomalyDINO** (DINOv2 features from few examples). Cite both in the write-up. This is a small, independent implementation, not the authors' code.

### Code map

| File | Contents |
|---|---|
| `src/pcb_defect/model.py` | DINOv2 features, distance, score, limit |
| `src/pcb_defect/data.py` | VisA reader and defect masks |
| `src/pcb_defect/evaluate.py` | Benchmark |
| `src/pcb_defect/cli.py` | Commands and heatmap pictures |
| `scripts/score_boards.py` | Scores every test board once, for the figures |
| `scripts/build_figures.py` | Builds every image in `assets/` and the check in section 3.5 |
| `results/*.csv` | Every run behind the tables below |

## 3. Results

Official VisA one-class split. Each board type has about 900 good training photos, and a test set of 100 defective and 100 or 101 good boards. Each setting was run three times with different random good boards.

### 3.1 How many good boards are needed?

| Good boards in bank | Image AUROC | Recall | False alarms | Pixel AP |
|---|---|---|---|---|
| 1 | 0.774 | 43% | 12% | 0.222 |
| 4 | 0.882 | 71% | 15% | 0.334 |
| **16** | **0.900** | **73%** | **12%** | **0.396** |

- **Going from 1 to 4 boards gives most of the gain.** Going to 16 adds a little.
- **One board is unreliable.** On pcb1, image AUROC ranged from 0.47 to 0.91 depending on which board was picked.
- The limit always uses 20 extra good boards, so "16" really means 36 good photos.

### 3.2 Which boards are hard? (16 boards in bank)

| Board | Image AUROC | Recall | False alarms | Pixel AUROC | Pixel AP |
|---|---|---|---|---|---|
| pcb1 | 0.903 | 72% | 12% | 0.984 | 0.742 |
| pcb2 | **0.833** | 67% | 17% | 0.940 | 0.261 |
| pcb3 | 0.917 | 70% | 8% | 0.954 | 0.350 |
| pcb4 | **0.944** | 81% | 11% | 0.944 | 0.232 |

**Pixel AUROC looks excellent but is misleading.** Almost every pixel is good, so a high value comes easily. Pixel AP is the honest measure of how exactly the heatmap marks the defect, and it varies a lot: 0.74 on pcb1 and 0.23 on pcb4. Report both.

### 3.3 Which defects are missed?

One run each, 16 boards in the bank. A board can have several defects, and it counts as caught if its overall score passes the limit. So these are not exact per-defect rates.

| pcb2 defect | Caught | | pcb4 defect | Caught |
|---|---|---|---|---|
| Bent | 13 of 15 | | Burnt | 8 of 8 |
| Scratch | 17 of 20 | | Dirt | 40 of 42 |
| Melt | **36 of 55** | | Extra part | 28 of 30 |
| Missing part | **11 of 19** | | Wrong place | 12 of 13 |
| | | | Damage | 19 of 21 |
| | | | Scratch | 15 of 17 |
| | | | Missing part | 29 of 33 |

**Melted and missing parts on pcb2 are the weak point.** Missing parts are hard for this method by design: the empty spot can look like normal bare board, and the method does not check whether a patch is in the *right place*.

### 3.4 Does image size matter?

| Input | Image AUROC | Recall | Pixel AP | DINOv2 time | Matching time |
|---|---|---|---|---|---|
| 224 px | 0.817 | 54% | 0.276 | 231 ms | 7 ms |
| **448 px** | **0.900** | **73%** | **0.396** | 815 ms | 122 ms |

Yes. At 224 px it is about four times faster but misses far more defects, because small ones shrink to less than a patch. A larger size than 448 was not tested and may help further.

Times were taken on battery in power-saving mode. Expect better with the charger connected.

### 3.5 Is it right for the right reason?

Not always. For each caught board (seed 0), this checks whether the hottest patch is on the true defect or touching it:

| pcb1 | pcb2 | pcb3 | pcb4 | All |
|---|---|---|---|---|
| 67 of 73 | 57 of 72 | 53 of 66 | **47 of 94** | 224 of 305 (73%) |

**pcb4 has the best AUROC and the least trustworthy detections.** On half of its caught boards, the hottest patch is somewhere else. In the example in `assets/caught.png` it is on the cloth. This fits its low pixel AP (0.23). Image-level scores alone would have hidden this.

The check looks at one patch only. The score averages the worst 10, so the defect may still have contributed on some of those boards.

### 3.6 Why good boards get flagged

- **The background is noisy.** In the heatmaps, the cloth behind the boards shows warm spots. The cloth is in the score but has nothing to do with the board.
- **The limit comes from only 20 boards.** The 95th percentile should give about 5% false alarms, but the measured value was 12%. Twenty boards are too few to place that limit accurately.

## 4. Limits of these results

- VisA photos share one camera setup per board type. New lighting or a new camera means running `fit` again, and results may drop.
- The photo is squeezed to a square. That is the same for good and defective boards, but thin details lose sharpness.
- No comparison with another method was run, so these numbers do not show that DINOv2 beats the alternatives.
- The test set was used to compare 224 px and 448 px. The choice was clear-cut, but tune anything finer on separate data.

## 5. Roadmap

Change one thing at a time, and rerun `pcb-defect evaluate` after each.

| # | Step | Why | Effort |
|---|---|---|---|
| 1 | **Remove the background.** Score only patches on the board. | Targets false alarms and the wrong-place detections in section 3.5. Recall may drop at first, because some lucky catches will disappear. | 1 day |
| 2 | **Use 100 calibration boards** (`CALIBRATION` in `evaluate.py`, `--calibration` in `fit`) | Should bring false alarms closer to 5% | 1 hour |
| 3 | **Try 672 px** (`--size 672`) | Going from 224 to 448 helped a lot | Expect several hours of running |
| 4 | **Check position.** Align boards, then compare each patch only with nearby stored patches. | Targets missing and misplaced parts | 2 to 3 days |
| 5 | **Add a baseline:** the same pipeline with MobileNetV3 features | Shows whether DINOv2 is worth its cost | 1 day |
| 6 | **Speed up with OpenVINO** on the Intel GPU | DINOv2 takes most of the time | 1 to 2 days |
| 7 | **Test your own boards** | Shows whether it works outside the benchmark | 1 weekend |

Steps 1, 2, 5 and 7 come first. The target is 85% recall at 5% false alarms. That is a goal, not a prediction.

### Your own boards (step 7)

1. Choose one board type you have many of, such as ESP32 or Arduino boards.
2. Fix the phone or camera in place. Use the same light and a **plain, matte background**.
3. Photograph at least 40 good boards. With fewer boards, take several shots of each, but never put the same board in both the bank and the test set.
4. Make safe defects: a missing part, a bent pin, a solder bridge, flux residue, a scratch on a scrap board.
5. Keep at least 20 good and 20 defective photos for testing only.

```bash
pcb-defect fit my_boards/good --out runs/esp32.pt
pcb-defect predict my_boards/test --model runs/esp32.pt --out runs/esp32_check
```

## 6. Licences

| Part | Licence |
|---|---|
| DINOv2 code and weights | Apache-2.0 |
| VisA data | CC BY 4.0: credit the authors. A copy is in `data/LICENSE-DATASET`. |
| timm | Apache-2.0 |

The code in this repo is MIT. Data and weights are not included.

## 7. Problems and fixes

| Problem | Fix |
|---|---|
| `DINOv2 weights not found` | Download them (README), or pass `pcb-defect --weights PATH fit ...` |
| `need 36 good images` | Add photos, or lower `--shots` and `--calibration` |
| Almost everything is flagged | Lighting or camera changed: run `fit` again with new photos |
| Background lights up | Use a plain background, or do roadmap step 1 |
| Slow | Plug in the charger. `--size 224` is faster but misses more. |
