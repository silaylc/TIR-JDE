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

```mermaid
flowchart TD
    A[Thermal frame] --> B[ViA YOLOv12n backbone and neck]
    B --> C[P2 / P3 / P4 / P5 detection head]
    B --> D[P2 and P3 ROI Align]
    C --> E[Boxes and confidence scores]
    E --> D
    E --> F[V4 motion tracker]
    D --> G[Box-level FiLM + 128D identity head]
    G --> H[Selective appearance association]
    F --> H
    H --> I[Calibration, motion stitching and interpolation]
    I --> J[MOT tracks]
```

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

### Exploratory local comparison (98 sequences)

| Method | HOTA ↑ | MOTA ↑ | IDF1 ↑ | AssA ↑ | IDSW ↓ |
|---|---:|---:|---:|---:|---:|
| ViA (YOLOv12n) + Strong Baseline | 62.75 | 70.67 | 77.10 | 64.48 | 3149 |
| Stage 2 (YOLOv12l-P2) + V4 | 64.50 | **72.71** | 80.94 | 67.62 | 1094 |
| ViA-P2 (YOLOv12n) + V4 | 65.01 | 72.65 | 81.30 | 68.31 | 943 |
| TIR-JDE (YOLOv12n-P2) + selective FiLM | **65.08** | 72.66 | **81.38** | **68.46** | **907** |

Stage 2 is the earlier large-model research configuration (YOLOv12l-P2, 960 px input). The final nano-based detector (1600 px input) with selective FiLM improves HOTA by 0.58 points and reduces ID switches by 17.1% compared with Stage 2 + V4; Stage 2 retains the highest MOTA. These are end-to-end system results, not an isolated comparison of detector architectures or computational efficiency.

Scores are shown on a 0–100 scale. The 98-sequence comparison is a local, Track-3-derived evaluation; earlier development included test-label-informed experiments, so these numbers are exploratory and not an independent blind test or official leaderboard scores. The selected final prediction pipeline uses only the publicly provided first-frame initialization and image-derived predictions. The observed HOTA increase over ViA + Strong Baseline is 2.33 points, while ID switches decrease by 71.2%.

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

- [Strong Baseline / ViA — YOLOv12 + BoT-SORT + ReID](https://github.com/wish44165/YOLOv12-BoT-SORT-ReID)
- [JDE](https://arxiv.org/abs/1909.12605)
- [FiLM](https://arxiv.org/abs/1709.07871)
- [BoT-SORT](https://arxiv.org/abs/2206.14651)
- [Normalized Wasserstein Distance](https://arxiv.org/abs/2110.13389)
- [OC-SORT](https://arxiv.org/abs/2203.14360)
- [TrackEval](https://github.com/JonathonLuiten/TrackEval) and [HOTA](https://doi.org/10.1007/s11263-020-01375-2)

The project builds on these works and their released implementations. Third-party code and datasets retain their respective licenses.
