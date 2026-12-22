<div align="center">

# TIR-JDE

### Degradation-Adaptive Small Target Detection and Joint Identity Embedding for Multi-Object Tracking in Thermal Infrared UAV Imagery

**P2 small-object detection · FiLM-conditioned identity embeddings · Selective motion–appearance association**

Capstone research project

[Architecture](#final-architecture) · [Video demos](#qualitative-results) · [Benchmark](#results) · [Setup](#setup)

![L_00 tracking comparison](docs/media/l00-preview.gif)

**L_00 — Strong Baseline vs. ViA-P2 + V4 vs. TIR-JDE**  
[Watch the full comparison (MP4)](docs/media/l00-comparison.mp4)

</div>

## Research highlights

| HOTA ↑ | IDF1 ↑ | ID switches ↓ |
|:---:|:---:|:---:|
| **65.08** | **81.38** | **907** |
| +2.33 points | +4.28 points | −71.2% |

*Exploratory local evaluation on 98 sequences, relative to ViA + Strong Baseline. See [evaluation scope](#results).*

Tracking tiny thermal targets is challenging because low spatial resolution, ambiguous appearance, and camera motion can make identity assignment unreliable. TIR-JDE extends the ViA YOLOv12n detector with a stride-4 P2 prediction branch and combines motion-based tracking with degradation-conditioned identity features only when candidate matches are ambiguous.

## Qualitative results

The examples below are selected for visible improvements, not a representative sample of every test sequence. The same thermal footage is shown with method-specific track IDs; the HOTA and IDSW labels describe the entire sequence, not the displayed frame or clip. 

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

The final selective FiLM/JDE configuration improves HOTA by 2.68 points over the motion-only V4 configuration in this sequence.

[Watch the B_01 comparison video](docs/media/b01-comparison.mp4)

### TF_06 — very small distant targets

![TF_06 tracking comparison with enlarged targets](docs/media/tf06-comparison.jpg)

| ViA + Strong Baseline | ViA-P2 + V4 | Final TIR-JDE |
|:---:|:---:|:---:|
| HOTA 60.47 · IDSW 28 | HOTA 83.93 · IDSW 1 | **HOTA 83.93 · IDSW 1** |

[Watch the TF_06 comparison video](docs/media/tf06-comparison.mp4)

The MP4 files retain the full 360-frame comparison excerpts and original frame rate, re-encoded for repository distribution at 1920 pixels wide. The animated preview is a shorter, lower-resolution excerpt. Source: BSB test imagery ([Chen, Yu-Hsi, 2025](https://doi.org/10.5281/zenodo.16299533)); visualizations add tracking annotations, method labels and crops. See [media notes](docs/media/README.md).

## Final architecture

[![TIR-JDE architecture showing multiscale detection and the FiLM-conditioned identity branch for selective association](docs/media/tir-jde-architecture.png)](docs/media/tir-jde-architecture.png)

- **Small-object detection:** P2/P3/P4/P5 prediction, initialized from ViA and progressively fine-tuned.
- **Identity representation:** ROI Align on P2 and P3, 512-dimensional concatenated features, 128-dimensional normalized embedding. The exposed final identity head is trained after detector selection on frozen features; it is not claimed to have been optimized jointly with detector losses end to end.
- **Degradation conditioning:** target-level SNR, contrast and log-area descriptors condition the identity representation through FiLM.
- **Association:** normalized Wasserstein distance (NWD), adaptive Kalman measurement noise, observation-centric re-update (ORU), reliable camera-motion compensation and selective identity-cost correction.
- **Final association:** appearance is applied only to competing geometrical candidates (strength 0.45, margin 0.20). Continuous reliability weighting (`r`) remains an ablation, rather than an active component of the selected model.
- **Offline refinement:** first-frame size calibration, motion-based tracklet linking, interpolation and smoothing. The complete pipeline is not strictly online.

## Results

### Validation (16 BSB training-split sequences)

| Method | HOTA ↑ | DetA ↑ | AssA ↑ | IDF1 ↑ | IDSW ↓ |
|---|---:|---:|---:|---:|---:|
| ViA + V4 | 83.80 | 86.26 | 81.51 | 92.93 | 167 |
| ViA-P2 + V4 | 84.51 | 87.10 | 82.07 | 93.25 | 156 |
| ViA-P2 + V4 + selective FiLM/JDE | **84.75** | **87.11** | **82.53** | **93.60** | **153** |

### Local Evaluation (98 Sequences)

These exploratory results come from a non-blind local evaluation using TrackEval S0. See [evaluation protocol and limitations](docs/final_system.md#evaluation-and-limitations).

| Method | HOTA ↑ | MOTA ↑ | IDF1 ↑ | AssA ↑ | IDSW ↓ |
|---|---:|---:|---:|---:|---:|
| ViA (YOLOv12n) + Strong Baseline | 62.75 | 70.67 | 77.10 | 64.48 | 3149 |
| Stage 2 (YOLOv12l-P2) + V4 | 64.50 | **72.71** | 80.94 | 67.62 | 1094 |
| ViA-P2 (YOLOv12n) + V4 | 65.01 | 72.65 | 81.30 | 68.31 | 943 |
| TIR-JDE (YOLOv12n-P2) + selective FiLM | **65.08** | 72.66 | **81.38** | **68.46** | **907** |

Stage 2 is the earlier large-model research configuration (YOLOv12l-P2, 960 px input). The final nano-based detector (1600 px input) with selective FiLM improves HOTA by 0.58 points and reduces ID switches by 17.1% compared with Stage 2 + V4; Stage 2 retains the highest MOTA. These are end-to-end system results, not an isolated comparison of detector architectures or computational efficiency.

Against ViA + Strong Baseline, TIR-JDE improved HOTA by 2.33 points and reduced ID switches by 71.2%.

See [final experiment notes](docs/final_system.md) for the evaluation scope, limitations, and selected settings. Existing historical experiments remain in [docs/experiments.md](docs/experiments.md).

## Data

The study uses the Beyond Strong Baseline (BSB) sequence-wise split of the 4th Anti-UAV Challenge Track-3 data. BSB contains 102 training and 98 test sequences; a fixed 16-sequence validation subset is used. The corrected BB2P_02 test archive has 1,240 frames. The full corrected test set comprises 74,537 frames.

Download the data from the [BSB project](https://github.com/wish44165/YOLOv12-BoT-SORT-ReID). Except for the annotated demonstration excerpts above, raw imagery, non-public labels, model weights and generated result archives are not included in this repository.

## Repository structure

| Path | Purpose |
|---|---|
| `tir_jde/` | Research implementation |
| `configs/` | Model, experiment and tracking configurations |
| `data/splits/` | Sequence split definitions |
| `docs/` | Method, experiment history and reproducibility notes |
| `tests/` | Unit and smoke tests |
| `notebooks/` | Research notebooks, when packaged for release |

## Setup

The original package and baseline pipeline are retained.

```bash
make create_environment
conda activate tir-jde
make requirements
```

The final detector requires the compatible ViA YOLOv12 fork and its checkpoints; the final tracker requires its BoT-SORT implementation and cached detector/identity outputs. See the [final system notes](docs/final_system.md) for prerequisites and release status. The earlier CLI remains documented in [docs/pipeline.md](docs/pipeline.md); it is not a one-command reproduction of the final results.

## References and acknowledgements

These references cover the final system and alternative approaches reviewed during development. The [implementation notes](docs/final_system.md) describe which components the selected model uses.

| Topic | Papers and resources |
|---|---|
| Thermal UAV tracking | [Strong Baseline](https://arxiv.org/abs/2503.17237) · [Dist-Tracker](https://openaccess.thecvf.com/content/CVPR2025W/Anti-UAV/html/Wang_Dist-Tracker_A_Small_Object-aware_Detector_and_Tracker_for_UAV_Tracking_CVPRW_2025_paper.html) · [PPTracker](https://mlanthology.org/cvprw/2025/qin2025cvprw-pptracker/) · [Edge-Aware](https://arxiv.org/abs/2607.12544) · [SiamSTA](https://openaccess.thecvf.com/content/ICCV2021W/AntiUAV/html/Huang_SiamSTA_Spatio-Temporal_Attention_Based_Siamese_Tracker_for_Tracking_UAVs_ICCVW_2021_paper.html) |
| Identity embeddings and ReID | [JDE](https://arxiv.org/abs/1909.12605) · [FairMOT](https://arxiv.org/abs/2004.01888) · [YOLO11-JDE](https://arxiv.org/abs/2501.13710) · [MOTIP](https://arxiv.org/abs/2403.16848) · [Motion-Guided Multi-Offset ReID Readout](https://doi.org/10.3390/rs18183238) · [Context-Aware Identity Prediction](https://doi.org/10.3390/rs18132084) |
| Degradation and feature conditioning | [FiLM](https://arxiv.org/abs/1709.07871) · [DASR](https://arxiv.org/abs/2104.00416) · [AirNet](https://openaccess.thecvf.com/content/CVPR2022/html/Li_All-in-One_Image_Restoration_for_Unknown_Corruption_CVPR_2022_paper.html) · [DTRDNet](https://doi.org/10.3390/s24196330) · [DAISOD](https://arxiv.org/abs/2608.09311) |
| Motion, association and tracklets | [ByteTrack](https://arxiv.org/abs/2110.06864) · [BoT-SORT](https://arxiv.org/abs/2206.14651) · [OC-SORT](https://arxiv.org/abs/2203.14360) · [Normalized Wasserstein Distance (NWD)](https://arxiv.org/abs/2110.13389) · [Offline track relinking](https://arxiv.org/abs/2606.01694) |
| Tracking evaluation | [HOTA](https://doi.org/10.1007/s11263-020-01375-2) · [TrackEval](https://github.com/JonathonLuiten/TrackEval) |
| Code and data | [Strong Baseline / ViA implementation](https://github.com/wish44165/YOLOv12-BoT-SORT-ReID) · [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) · [RDMNet](https://github.com/xfwang23/RDMNet) · [Anti-UAV Challenge](https://anti-uav.github.io/) |

Third-party code and datasets retain their respective licenses.
