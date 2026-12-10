# PCB defect detector

[![tests](https://github.com/rivindu02/pcb-defect-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/rivindu02/pcb-defect-detector/actions/workflows/tests.yml)

Finds defects on circuit boards after seeing only a few good ones. It needs no defect examples, no neural network training and no GPU.

![Four new boards, each followed by its defect heatmap](assets/demo.gif)

It stores [DINOv2](https://github.com/facebookresearch/dinov2) features of good boards, then flags areas of a new board that look unlike anything stored.

## Results

Four board types from the [VisA](https://github.com/amazon-science/spot-diff) dataset, 16 good boards in memory, mean of 3 random selections:

| Board | Image AUROC | Defective boards caught | Good boards wrongly flagged |
|---|---|---|---|
| pcb1 | 0.903 | 72% | 12% |
| pcb2 | 0.833 | 67% | 17% |
| pcb3 | 0.917 | 70% | 8% |
| pcb4 | 0.944 | 81% | 11% |
| **Mean** | **0.900** | **73%** | **12%** |

Checking one board takes about 0.94 s on a laptop CPU (i7-13700H, on battery).

**This is a research baseline, not a production inspector.** It misses about one defective board in four. It can also be right for the wrong reason: see [Where it fails](#where-it-fails).

## How it works

```mermaid
flowchart TB
    subgraph FIT["Fit: good boards only"]
        direction LR
        G["16 good boards"] --> D1["DINOv2 ViT-S/14<br/>frozen"] --> B[("Memory bank<br/>16 × 1024 patches")]
        C["20 other<br/>good boards"] --> S1["Score against<br/>the bank"] --> L["Limit<br/>95th percentile"]
    end
    subgraph PREDICT["Predict: new board"]
        direction LR
        N["New board<br/>448 × 448"] --> D2["DINOv2 ViT-S/14<br/>frozen"] --> P["1024 patches<br/>384 numbers each"] --> K["Distance to nearest<br/>stored patch"]
        K --> H["Heatmap:<br/>where"]
        K --> M["Mean of<br/>worst 1%"] --> Q{"Above<br/>limit?"}
        Q -- yes --> X["DEFECT"]
        Q -- no --> O["OK"]
    end
    FIT -- "bank + limit" --> PREDICT
```

A normal solder joint sits close to a stored solder joint, so its distance is small. A scratch matches nothing in the bank, so its distance is large.

The limit is set on good boards that are **not** in the bank. Stored boards would match themselves and give a limit that is far too low.

The method follows [PatchCore](https://arxiv.org/abs/2106.08265) and [AnomalyDINO](https://arxiv.org/abs/2405.14529). This is a small independent implementation.

## How many good boards are needed?

![Image AUROC for 1, 4 and 16 good boards on each board type](assets/shots.png)

Four boards give most of the benefit. One is unreliable: on pcb1 the result ranged from 0.47 to 0.91 depending on which board was picked.

## Where it fails

![Scores of good and defective boards against the limit](assets/scores.png)

Defective boards below the line are missed. Good boards above it are false alarms.

**Missed boards.** Small bends, small melted spots and missing parts score too low:

![Missed defects with heatmaps](assets/missed.png)

**Right answer, wrong place.** The cloth behind the boards also produces hot spots. I checked whether the hottest patch touches the true defect on the boards that were caught (seed 0):

| | pcb1 | pcb2 | pcb3 | pcb4 | All |
|---|---|---|---|---|---|
| Hottest patch on the defect | 67 of 73 | 57 of 72 | 53 of 66 | **47 of 94** | 224 of 305 |

So pcb4 has the best score, but on half of its caught boards the hottest patch is somewhere else. The pcb4 example below is one of them:

![Caught defects with heatmaps](assets/caught.png)

In both galleries, each example is the median-scoring board of its group, not a hand-picked one.

## Setup

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/rivindu02/pcb-defect-detector
cd pcb-defect-detector
uv venv --python 3.12
uv pip install -e ".[dev]"
source .venv/bin/activate

# DINOv2 weights (88 MB)
curl -L --create-dirs -o models/dinov2_vits14_pretrain.pth \
  https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth

# PCB part of VisA (downloads 1.9 GB, keeps under 1 GB)
mkdir -p data && curl -L https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar \
  | tar -x -C data --wildcards 'pcb[1-4]/*' 'split_csv/*'
```

## Use

```bash
# Learn from a folder of good boards (36 images by default: 16 to store, 20 to set the limit)
pcb-defect fit data/pcb1/Data/Images/Normal --out runs/pcb1.pt

# Check new boards. Prints OK or DEFECT and saves heatmaps.
pcb-defect predict data/pcb1/Data/Images/Anomaly --model runs/pcb1.pt --out runs/pcb1_check
```

```
OK     0.1516 067.JPG
DEFECT 0.2240 068.JPG
DEFECT 0.2542 069.JPG
```

Both folders can be your own photos. Keep the camera, light and background the same for good and new boards.

### Reproduce the results

```bash
pcb-defect evaluate                                          # results/visa_448.csv
pcb-defect evaluate --size 224 --out results/visa_224.csv    # smaller input
python scripts/score_boards.py                               # results/scores_seed0.csv
python scripts/build_figures.py                              # assets/
pytest
```

## Next steps

- [ ] Ignore the background, so only the board is scored
- [ ] Set the limit from 100 good boards instead of 20
- [ ] Compare each patch only with patches from the same position, to find missing parts
- [ ] Compare DINOv2 with a MobileNetV3 baseline
- [ ] Test on my own boards

[GUIDE.md](GUIDE.md) has the full analysis, limits and plan for each step.

## Licence and credits

Code: [MIT](LICENSE). DINOv2: Apache-2.0.

Board photos in `assets/` come from [VisA](https://github.com/amazon-science/spot-diff) (Zou et al., *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation*, ECCV 2022), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They were resized, and outlines or heatmaps were added.
