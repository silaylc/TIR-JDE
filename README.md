# TIR-JDE

**Degradation-Adaptive Small Target Detection and Joint Identity Embedding for Multi-Object Tracking in Thermal Infrared UAV Imagery**

A capstone research project on small-target detection, identity representation and multi-object tracking in thermal infrared UAV imagery.

The final system extends the ViA YOLOv12n detector with a stride-4 P2 branch, trains a compact identity head on shared P2/P3 detector features, and uses box-level FiLM conditioning to support selective appearance association in ambiguous motion matches.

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
| ViA + Strong Baseline | 62.75 | 70.67 | 77.10 | 64.48 | 3149 |
| ViA-P2 + V4 | 65.01 | 72.65 | 81.30 | 68.31 | 943 |
| TIR-JDE selective FiLM | **65.08** | **72.66** | **81.38** | **68.46** | **907** |

Scores are shown on a 0–100 scale. The 98-sequence comparison is a local, Track-3-derived evaluation; earlier development included test-label-informed experiments, so these numbers are exploratory and not an independent blind test or official leaderboard scores. The selected final prediction pipeline uses only the publicly provided first-frame initialization and image-derived predictions. The observed HOTA increase over ViA + Strong Baseline is 2.33 points, while ID switches decrease by 71.2%.

See [final experiment notes](docs/final_system.md) for the evaluation scope, limitations, and selected settings. Existing historical experiments remain in [docs/experiments.md](docs/experiments.md).

## Data

The study uses the Beyond Strong Baseline (BSB) sequence-wise split of the 4th Anti-UAV Challenge Track-3 data. BSB contains 102 training and 98 test sequences; a fixed 16-sequence validation subset is used. The corrected BB2P_02 test archive has 1,240 frames. The full corrected test set comprises 74,537 frames.

Download the data from the [BSB project](https://github.com/wish44165/YOLOv12-BoT-SORT-ReID). Raw imagery, non-public labels, model weights and generated result archives are not included in this repository.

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
