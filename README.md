<div align="center">

# TIR-JDE

### Degradation-Adaptive Small Target Detection and Joint Identity Embedding for Multi-Object Tracking in Thermal Infrared UAV Imagery

**P2 small-object detection · FiLM-conditioned identity embeddings · Selective motion–appearance association**

[![tests](https://github.com/silaylc/TIR-JDE/actions/workflows/tests.yml/badge.svg)](https://github.com/silaylc/TIR-JDE/actions/workflows/tests.yml)

Capstone research project

[Overview](#overview) · [Results](#results) · [Video demos](#qualitative-results) · [Setup](#setup) · [Documentation](#documentation) · [Limitations](#limitations)

![L_00 tracking comparison](docs/media/l00-preview.gif)

**L_00 — Strong Baseline vs. ViA-P2 + V4 vs. TIR-JDE**
[Watch the full comparison (MP4)](docs/media/l00-comparison.mp4)

</div>

## Overview

### Problem

Tracking a UAV in thermal infrared imagery is difficult because the targets are very small. For targets only a few pixels wide, appearance cues are weak. As the camera moves, targets can be confused with one another, and the tracker may assign a new identity to the same object. These identity switches (ID switches) substantially reduce tracking quality.

### Approach

TIR-JDE addresses this problem in three steps:

1. **Better detection:** a stride-4 (P2) prediction branch is added to the YOLOv12n detector, so very small targets are also captured on a finer feature map.
2. **Motion-based tracking:** the main association relies on target motion. A Kalman filter predicts the target position, sparse optical flow compensates for camera motion, and Normalized Wasserstein Distance (NWD) measures box similarity.
3. **Selective appearance cues:** identity (appearance) features are not used for every match. They are used only in ambiguous cases, where several candidates lie close together. Degradation cues (low contrast, small area) determine how reliable these features are.

### Result

On the BSB test sequences (98 sequences), compared with ViA + Strong Baseline, this approach improves HOTA by 2.33 points and reduces ID switches by 71.2%. These are the results of a single run with a configuration frozen beforehand. See [Evaluation protocol](#evaluation-protocol) and [Limitations](#limitations).

### Highlights

| HOTA ↑ | IDF1 ↑ | ID switches ↓ |
|:---:|:---:|:---:|
| **65.08** | **81.38** | **907** |
| +2.33 points | +4.28 points | −71.2% |

*Exploratory local evaluation on 98 sequences, relative to ViA + Strong Baseline. See [Evaluation protocol](#evaluation-protocol).*

### Method names used in this repository

| Name | Meaning |
|---|---|
| ViA (YOLOv12n) | Published single-class YOLOv12n detector weights, the starting point of the detector |
| Strong Baseline (SB) | YOLOv12 detector + BoT-SORT + FastReID, upstream code |
| Dist-Tracker | Motion-only tracker with NWD/SSQ box loss |
| ViA-P2 + V4 | ViA detector with the stride-4 P2 branch, tracked with the V4 motion tracker |
| Stage 2 | Earlier large-model research configuration (YOLOv12l-P2, 960 px input) |
| TIR-JDE | Final system: YOLOv12n-P2 detector + selective FiLM identity association |

## Qualitative results

The examples below are selected for visible improvements, not a representative sample of all test sequences. The same thermal footage is shown with method-specific track IDs. The HOTA and IDSW labels describe the entire sequence, not the displayed frame or clip.

### L_00 — identity stability

![L_00 three-way comparison and enlarged target](docs/media/l00-comparison.jpg)

| ViA + Strong Baseline | ViA-P2 + V4 | Final TIR-JDE |
|:---:|:---:|:---:|
| HOTA 56.42 · IDSW 105 | HOTA 65.75 · IDSW 57 | **HOTA 67.47 · IDSW 55** |

[Watch the L_00 comparison video](docs/media/l00-comparison.mp4)

### B_01 — crowded, ambiguous targets

![B_01 tracking comparison with enlarged targets](docs/media/b01-comparison.jpg)

| ViA + Strong Baseline | ViA-P2 + V4 | Final TIR-JDE |
|:---:|:---:|:---:|
| HOTA 75.89 · IDSW 7 | HOTA 75.01 · IDSW 7 | **HOTA 77.69 · IDSW 5** |

The final selective FiLM/JDE configuration improves HOTA by 2.68 points over the motion-only V4 configuration on this sequence.

[Watch the B_01 comparison video](docs/media/b01-comparison.mp4)

### TF_06 — very small, distant targets

![TF_06 tracking comparison with enlarged targets](docs/media/tf06-comparison.jpg)

| ViA + Strong Baseline | ViA-P2 + V4 | Final TIR-JDE |
|:---:|:---:|:---:|
| HOTA 60.47 · IDSW 28 | HOTA 83.93 · IDSW 1 | HOTA 83.93 · IDSW 1 |

On this sequence, ViA-P2 + V4 and the final TIR-JDE obtain identical scores.

[Watch the TF_06 comparison video](docs/media/tf06-comparison.mp4)

The MP4 files keep the full 360-frame comparison excerpts at the original frame rate, re-encoded at 1920 pixels wide. The animated preview is a shorter, lower-resolution excerpt. Source: BSB test imagery ([Chen, Yu-Hsi, 2025](https://doi.org/10.5281/zenodo.16299533)). The visualizations add tracking annotations, method labels and crops. See [media notes](docs/media/README.md).

<a name="final-architecture"></a>

[![TIR-JDE architecture showing multiscale detection and the FiLM-conditioned identity branch for selective association](docs/media/tir-jde-architecture.png)](docs/media/tir-jde-architecture.png)

## Results

### Validation (16 BSB training-split sequences)

| Method | HOTA ↑ | DetA ↑ | AssA ↑ | IDF1 ↑ | IDSW ↓ |
|---|---:|---:|---:|---:|---:|
| ViA + V4 | 83.80 | 86.26 | 81.51 | 92.93 | 167 |
| ViA-P2 + V4 | 84.51 | 87.10 | 82.07 | 93.25 | 156 |
| ViA-P2 + V4 + selective FiLM/JDE | **84.75** | **87.11** | **82.53** | **93.60** | **153** |

### Evaluation (98 sequences)

| Method | HOTA ↑ | MOTA ↑ | IDF1 ↑ | AssA ↑ | IDSW ↓ |
|---|---:|---:|---:|---:|---:|
| ViA (YOLOv12n) + Strong Baseline | 62.75 | 70.67 | 77.10 | 64.48 | 3149 |
| Stage 2 (YOLOv12l-P2) + V4 | 64.50 | **72.71** | 80.94 | 67.62 | 1094 |
| ViA-P2 (YOLOv12n) + V4 | 65.01 | 72.65 | 81.30 | 68.31 | 943 |
| TIR-JDE (YOLOv12n-P2) + selective FiLM | **65.08** | 72.66 | **81.38** | **68.46** | **907** |

Stage 2 is the earlier large-model research configuration. The final nano-based detector (1600 px input) with selective FiLM improves HOTA by 0.58 points and reduces ID switches by 17.1% compared with Stage 2 + V4. Stage 2 keeps the highest MOTA. These are end-to-end system results, not an isolated comparison of detector architectures or computational efficiency.

Compared with ViA + Strong Baseline, TIR-JDE improves HOTA by 2.33 points and reduces ID switches by 71.2%.

### Evaluation protocol

The 98-sequence table reports the BSB test set. These results were produced in a single run with the configuration frozen beforehand; no settings were changed after test results were observed. The refactored command-line tracker ([final system notes](docs/final_system.md)) has not yet been rerun over the full dataset. The reported numbers come from the original notebook pipeline.

## Data

The study uses the Beyond Strong Baseline (BSB) sequence-wise split of the 4th Anti-UAV Challenge Track 3 data. BSB contains 102 training and 98 test sequences. A fixed 16-sequence validation subset is taken from the training sequences. The corrected BB2P_02 test archive has 1,240 frames. The full corrected test set comprises 74,537 frames.

Download the data from the [BSB project](https://github.com/wish44165/YOLOv12-BoT-SORT-ReID). Except for the annotated demonstration excerpts above, raw imagery, non-public labels, model weights and generated result archives are not included in this repository.

Two training sequences are excluded because their labels are wrong or incomplete in the BSB release (T_13: wrong label; BB2P_01: missing label). See [`data/splits`](data/splits/README.md) for details.

## Repository structure

| Path | Purpose |
|---|---|
| `tir_jde/` | Research implementation: dataset preparation, adapters, evaluation, trackers |
| `configs/` | Model, data, experiment and tracking configurations ([guide](configs/README.md)) |
| `data/splits/` | Sequence split definitions ([guide](data/splits/README.md)) |
| `baselines/` | Baseline notes and pinned upstream commits ([guide](baselines/README.md)) |
| `scripts/final/` | Final GPU training and inference scripts |
| `docker/` | Container definition |
| `docs/` | Method, pipeline, experiment history and reproducibility notes |
| `notebooks/` | Experiment notebooks (to be cleaned and added) |
| `tests/` | Unit and smoke tests ([guide](tests/README.md)) |

## Setup

```bash
make create_environment
conda activate tir-jde
make requirements
make test
```

The final detector requires the compatible ViA YOLOv12 fork and its checkpoints. The final tracker requires its BoT-SORT implementation and cached detector/identity outputs. See the [final system notes](docs/final_system.md) for prerequisites and release status.

The command-line pipeline described in [docs/pipeline.md](docs/pipeline.md) is the documented entry point for the baseline comparison. It is not a one-command reproduction of the final TIR-JDE results.

## Documentation

| Document | Contents |
|---|---|
| [Final system](docs/final_system.md) | Final detector, identity path, association, reproduction status |
| [Experiments](docs/experiments.md) | Experiment log: pre-registration, statistics, decisions |
| [Model comparison pipeline](docs/pipeline.md) | Preprocessing, training, evaluation and MLflow logging |
| [Common detector](docs/pilot.md) | Shared detector used by all compared trackers |

## Limitations

- The final command-line tracker has not been rerun over the full dataset (see [Evaluation protocol](#evaluation-protocol)).
- Fragmentation did not improve over Strong Baseline (17,651 / 18,248 / 18,223 for ViA + SB, ViA-P2 + V4 and TIR-JDE). Identity switches improved substantially.
- The tracker operates on cached detections and runs with offline refinement, so it should not be described as a strictly online tracker.
- Experiments use one seed; effects of individual settings were not measured separately.

## References and acknowledgements

These references cover the final system and alternative approaches reviewed during development. The [final system notes](docs/final_system.md) describe which components the selected model uses.

| Topic | Papers and resources |
|---|---|
| Thermal UAV tracking | [Strong Baseline](https://arxiv.org/abs/2503.17237) · [Dist-Tracker](https://openaccess.thecvf.com/content/CVPR2025W/Anti-UAV/html/Wang_Dist-Tracker_A_Small_Object-aware_Detector_and_Tracker_for_UAV_Tracking_CVPRW_2025_paper.html) · [PPTracker](https://mlanthology.org/cvprw/2025/qin2025cvprw-pptracker/) · [Edge-Aware](https://arxiv.org/abs/2607.12544) · [SiamSTA](https://openaccess.thecvf.com/content/ICCV2021W/AntiUAV/html/Huang_SiamSTA_Spatio-Temporal_Attention_Based_Siamese_Tracker_for_Tracking_UAVs_ICCVW_2021_paper.html) |
| Identity embeddings and ReID | [JDE](https://arxiv.org/abs/1909.12605) · [FairMOT](https://arxiv.org/abs/2004.01888) · [YOLO11-JDE](https://arxiv.org/abs/2501.13710) · [MOTIP](https://arxiv.org/abs/2403.16848) · [Motion-Guided Multi-Offset ReID Readout](https://doi.org/10.3390/rs18183238) · [Context-Aware Identity Prediction](https://doi.org/10.3390/rs18132084) |
| Degradation and feature conditioning | [FiLM](https://arxiv.org/abs/1709.07871) · [DASR](https://arxiv.org/abs/2104.00416) · [AirNet](https://openaccess.thecvf.com/content/CVPR2022/html/Li_All-in-One_Image_Restoration_for_Unknown_Corruption_CVPR_2022_paper.html) · [DTRDNet](https://doi.org/10.3390/s24196330) · [DAISOD](https://arxiv.org/abs/2608.09311) |
| Motion, association and tracklets | [ByteTrack](https://arxiv.org/abs/2110.06864) · [BoT-SORT](https://arxiv.org/abs/2206.14651) · [OC-SORT](https://arxiv.org/abs/2203.14360) · [Normalized Wasserstein Distance (NWD)](https://arxiv.org/abs/2110.13389) · [Offline track relinking](https://arxiv.org/abs/2606.01694) |
| Tracking evaluation | [HOTA](https://doi.org/10.1007/s11263-020-01375-2) · [TrackEval](https://github.com/JonathonLuiten/TrackEval) |
| Code and data | [Strong Baseline / ViA implementation](https://github.com/wish44165/YOLOv12-BoT-SORT-ReID) · [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) · [RDMNet](https://github.com/xfwang23/RDMNet) · [Anti-UAV Challenge](https://anti-uav.github.io/) |

Third-party code and datasets retain their respective licenses.
