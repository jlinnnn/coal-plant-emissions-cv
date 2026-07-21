# Estimating Coal Power Plant Operation from Satellite Imagery

> A hands-on study of computer-vision models for **emissions Monitoring, Reporting & Verification (MRV)**, extending the Climate Change AI (CCAI) Summer School tutorial with a comparison of pretrained backbones.

## About this repository

This is my worked-through and **extended** version of the CCAI Summer School tutorial
*"Estimating Coal Power Plant Operation From Satellite Images with Computer Vision."*
I completed it as a learning project to get hands-on with applying computer vision to
climate / emissions-monitoring problems.

**Attribution — this is not original work.** The tutorial framework, dataset, and helper
library (`coal_emissions_monitoring`) were created by the original authors:

- **André Ferreira** — TransitionZero (original author)
- **Isabelle Tingzon** — Climate Change AI (updated version)
- Original repository: https://github.com/AndreCNF/ccai-ss23-ai-monitoring-tutorial
- License: MIT (retained — see [`LICENSE`](./LICENSE))

**What I contributed** is the experimentation on top of the baseline: running the full
pipeline, then benchmarking several model architectures against each other — a
from-scratch CNN, an ImageNet-pretrained ResNet50, and two *satellite-pretrained*
ResNet50 backbones — and analysing why they perform the way they do. See
[Results](#results) below.

## The problem

Coal power plants are a major source of CO₂, but self-reported emissions data is patchy,
delayed, or missing entirely for many facilities. Freely available satellite imagery
offers an independent signal. The task here is a **binary classification** problem:

> Given a Sentinel-2 satellite image patch of a known coal plant, predict whether the
> plant is **operating** (emitting) at the time the image was captured.

Because most images show plants that are on, the classes are imbalanced, so
**balanced accuracy** is the headline metric rather than raw accuracy.

## Data

- **Source:** Sentinel-2 RGB imagery (via the tutorial's public dataset), paired with
  operation/emissions labels for a set of coal facilities.
- **Input:** 64×64 (or cropped) RGB image patches centred on each plant.
- **Label:** operating vs. not operating (binary).
- Dataset link and preparation code are documented in the
  [original repository](https://github.com/AndreCNF/ccai-ss23-ai-monitoring-tutorial).

## Results

All numbers are on the held-out **test set**. Balanced accuracy is the primary metric
given class imbalance.

| Experiment | Backbone / Setup | Balanced Acc | Accuracy | Precision | Recall | Test Loss |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **Baseline** | SmallCNN from scratch, full data | **0.869** | 0.836 | 0.976 | 0.817 | 0.112 |
| Smaller crop (32 px) | SmallCNN | 0.680 | 0.615 | 0.915 | 0.576 | 0.234 |
| Strict cloud filter | SmallCNN | 0.802 | 0.699 | 0.987 | 0.638 | 0.142 |
| ImageNet transfer | timm ResNet50 (ImageNet weights) | 0.860 | **0.846** | 0.968 | 0.839 | 0.121 |
| Sentinel-2 transfer | TorchGeo ResNet50 (`SENTINEL2_RGB_MOCO`) | 0.858 | 0.814 | 0.977 | 0.788 | **0.109** |
| Sentinel-2 transfer | SatlasPretrain ResNet50 (`Sentinel2_Resnet50_SI_RGB`) | 0.500 | 0.816 | 0.816 | 1.000 | 0.290 |

### What I took away

- **The from-scratch SmallCNN is a strong baseline.** With the full dataset it reaches
  0.869 balanced accuracy — competitive with, or better than, the larger pretrained
  backbones on this task. On small, domain-specific imagery a big model is not
  automatically better.
- **ImageNet transfer helps recall.** The ImageNet ResNet50 got the best raw accuracy
  (0.846) and the highest recall among the strong models (0.839) — useful if the goal is
  to *catch* operating plants and false negatives are costly.
- **Satellite pretraining didn't clearly beat ImageNet here.** The TorchGeo MoCo weights
  matched ImageNet on balanced accuracy and had the lowest test loss (0.109), but the
  edge was marginal. The RGB-only setting likely limits the benefit of weights designed
  for multispectral input.
- **SatlasPretrain failed to converge in this run** (balanced accuracy 0.50 — it
  collapsed to predicting "operating" for everything, stopping at epoch 0). This is an
  honest negative result: the pretrained head/FPN wiring needed more tuning (learning
  rate, unfreezing schedule) than a drop-in swap. A good reminder that "load a bigger
  pretrained model" is not free.
- **Preprocessing matters as much as architecture.** Shrinking the crop to 32 px dropped
  balanced accuracy by ~19 points (0.869 → 0.680) — a larger effect than any backbone
  change.

## Repository contents

- [`CCAI_Summer_School_Tutorial___MRV.ipynb`](./CCAI_Summer_School_Tutorial___MRV.ipynb)
  — the full notebook, with all experiments and rendered outputs.
- [`LICENSE`](./LICENSE) — MIT (original authors retained).

## Running it

The notebook is designed for **Google Colab with a GPU** (it installs its dependencies in
the first cells and pulls the dataset from Google Drive):

1. Open the notebook in Colab.
2. Set the runtime to GPU.
3. Run the cells top to bottom.

## Tech

PyTorch · PyTorch Lightning · timm · TorchGeo · SatlasPretrain · Aim (experiment
tracking) · Sentinel-2 imagery.

## Acknowledgements

Full credit to **André Ferreira**, **Isabelle Tingzon**, **TransitionZero**, and
**Climate Change AI** for the original tutorial, dataset, and codebase. This repository
exists for learning and to document my own experiments on top of their work.
