# TIR-JDE: Project Overview

**Degradation-Adaptive Small Target Detection and Joint Identity Embedding for Multi-Object Tracking in Thermal Infrared UAV Imagery**

**Keywords:** P2 small-object detection · degradation-adaptive identity embedding · selective motion–appearance association

Undergraduate capstone research project.
Author: [@silaylc](https://github.com/silaylc)

---

## Overview

Tracking multiple UAVs in thermal infrared imagery is difficult. Targets often cover fewer than eight pixels, carry little visual structure, and become hard to tell apart under low contrast, thermal degradation, camera motion and close-range interactions.

Under these conditions, standard detection architectures may not provide enough spatial resolution, and appearance-based association can add unreliable identity information.

TIR-JDE investigates three complementary research questions:

- How can detection coverage be improved for very small thermal targets?
- Can identity representations stay discriminative under varying levels of thermal degradation?
- When should a tracker trust appearance information during data association?

The proposed framework extends a ViA-initialized YOLOv12n detector with a high-resolution P2 prediction branch and a degradation-conditioned identity embedding head. A motion-first tracking strategy uses appearance information selectively, only when geometric association becomes ambiguous.

---

## Research Highlights

| HOTA ↑ | IDF1 ↑ | MOTA ↑ | ID switches ↓ |
|:---:|:---:|:---:|:---:|
| **65.08** | **81.38** | **72.66** | **907** |
| +2.33 pts | +4.28 pts* | +1.99 pts | −71.2% |

\* Single-run evaluation on the 98 BSB test sequences, relative to ViA + Strong Baseline. Differences are computed from the displayed scores. See the evaluation protocol below.

---

## Key Contributions

### 1. High-Resolution Small-Target Detection

A stride-4 P2 prediction branch is added to the ViA-initialized YOLOv12n architecture to improve spatial sampling and detection coverage for very small thermal targets.

The detector keeps the existing P3–P5 detection paths and is fine-tuned progressively as an extended multi-scale architecture.

### 2. Degradation-Adaptive Identity Embedding

A lightweight identity branch extracts complementary spatial information from shared P2 and P3 detector features using ROI Align.

Target-level degradation descriptors (signal-to-noise ratio, local contrast and logarithmic bounding-box area) condition the identity representation through Feature-wise Linear Modulation (FiLM).

The resulting 128-dimensional normalized embeddings provide appearance information for identity association.

### 3. Selective Motion–Appearance Association

A motion-first association strategy combines Normalized Wasserstein Distance (NWD), an adaptive Kalman filter, observation-centric re-update and reliability-gated camera motion compensation.

Appearance information is introduced only when several geometrically plausible candidates compete for the same assignment.

This limits the influence of unreliable appearance features while keeping their discriminative contribution in ambiguous tracking situations.

---

## Key Findings and Design Decisions

The final architecture was developed through controlled experiments on detection coverage, identity discriminability and association reliability.

### Why a P2 Detection Head?

In the initial detector analysis, the spatial resolution of the prediction grid was the main limitation for very small targets.

For bounding boxes smaller than eight pixels, a considerable share of ground-truth objects had no candidate anchor center at stride 8.

| Metric | P3-based control | P2-enabled detector |
|---|---:|---:|
| Finest detection stride | 8 | **4** |
| Targets below 8 px with no candidate anchor ↓ | 38.0% | **0.8%** |
| Recall below 8 px ↑ | 77.9% | **92.8%** |
| DetA ↑ | 59.4 | **69.3** |
| HOTA ↑ | 62.1 | **66.0** |
| Detection latency ↓ | **7.4 ms** | 8.6 ms |

*Initial YOLOv12-L detector experiment on the development split.*

The P2 branch reduced the share of uncovered small targets by about **97.9%** and increased small-target recall by **14.9 percentage points**. The cost is about 1.2 ms more detection latency per frame.

### Why Normalized Wasserstein Distance?

When tracking tiny objects, Intersection over Union (IoU) is very sensitive to small localization errors.

NWD gives a continuous geometric similarity that stays informative even when boxes overlap little or not at all.

| Tracker configuration | HOTA ↑ | IDSW ↓ |
|---|---:|---:|
| IoU baseline | 51.1 | 2,379 |
| + NWD | 57.1 | 495 |
| + Coasting (K = 5) | 61.5 | 469 |
| + Sparse optical flow CMC, K = 10 | **61.8** | **461** |

*Early tracker development experiments with a common detector on 16 validation sequences.*

In the initial tracker experiment, replacing IoU with NWD reduced identity switches by about **79.2%**.

Later experiments showed that camera motion compensation is especially important for keeping tracks alive through missing detections.

### Why Selective Appearance Association?

Identity discrimination experiments revealed an important limitation of appearance-based tracking in thermal imagery.

| Identity matching strategy | Accuracy ↑ |
|---|---:|
| Random selection | 5% |
| Appearance only | 78% |
| Position only | **86%** |

Appearance features carry meaningful identity information, but position-based matching remained more reliable overall.

However, appearance identified the correct target in **53%** of the cases where position-based matching failed.

Further error analysis showed that:

- **40%** of identity switches occurred between closely spaced targets.
- Close-range interactions were over-represented by a factor of 2.66.
- Only **16%** of identity switches followed gaps longer than ten frames.

These observations led to a selective association strategy that activates identity information only when motion-based matching becomes ambiguous.

### Why Degradation-Adaptive FiLM?

Thermal image quality can vary substantially between targets within the same frame, so TIR-JDE applies degradation conditioning at the bounding-box level.

The identity head receives three quality descriptors:

- Signal-to-noise ratio (SNR)
- Local contrast
- Logarithmic target area

Feature-wise modulation is defined as:

\[
F'=(1+\Delta\gamma(q))\odot F+\beta(q)
\]

where \(F\) denotes the extracted ROI features and \(q\) the target-level quality descriptors.

| Identity head | Top-1 @ 10 frames ↑ | Top-1 @ 30 frames ↑ |
|---|---:|---:|
| JDE | 77.70% | 48.35% |
| **JDE + FiLM** | **79.91%** | **50.93%** |
| Improvement | +2.21 pts | +2.58 pts |

*Controlled identity retrieval experiment at 3,000 training iterations. Improvements are computed before rounding.*

FiLM improved identity retrieval at both temporal gaps. The gain was larger at the longer gap, which supports degradation-conditioned appearance representations.

The final identity head was subsequently trained for 25,000 iterations.

---

## System Architecture

*Architecture figure to be added.*

The final system has five connected components:

| Component | Implementation |
|---|---|
| Detector | ViA-initialized YOLOv12n |
| Detection scales | P2, P3, P4, P5 |
| Input resolution | 1600 × 1280 |
| Feature extraction | Dual-scale 2 × 2 ROI Align |
| Identity representation | 512-D input → 128-D normalized embedding |
| Degradation conditioning | Box-level FiLM |
| Motion association | Size-adaptive NWD |
| Motion estimation | Adaptive Kalman filter |
| Camera motion compensation | Reliability-gated sparse optical flow |
| Appearance association | Selective FiLM-conditioned embedding |
| Track refinement | Calibration, stitching, interpolation and smoothing |

The detector and identity head share feature representations. Identity training is performed separately, using frozen detector features.

The full tracking pipeline includes offline refinement.

---

## Experimental Results

### Progressive System Development

The table summarizes the contribution of the high-resolution detector and selective identity association within the final YOLOv12n-based framework.

| Configuration | HOTA ↑ | Δ HOTA | DetA ↑ | AssA ↑ | IDF1 ↑ | IDSW ↓ |
|---|---:|---:|---:|---:|---:|---:|
| ViA + V4 | 83.80 | — | 86.26 | 81.51 | 92.93 | 167 |
| + P2 joint fine-tuning | 84.51 | +0.71 | 87.10 | 82.07 | 93.25 | 156 |
| **+ Selective JDE-FiLM** | **84.75** | **+0.24** | **87.11** | **82.53** | **93.60** | **153** |

*Validation on 16 BSB training-split sequences. Δ HOTA is relative to the preceding configuration.*

The P2-enhanced detector gave the largest gain in detection accuracy. Selective identity association then improved association accuracy and identity consistency.

Relative to the original ViA + V4 configuration, the complete framework achieved:

- **+0.95 HOTA**
- **+0.85 DetA**
- **+1.02 AssA**
- **+0.67 IDF1**
- **8.4% fewer identity switches**

### Identity Association Ablation

| Association strategy | HOTA ↑ | IDF1 ↑ | IDSW ↓ |
|---|---:|---:|---:|
| Motion-only V4 | 84.511 | 93.250 | 156 |
| JDE, fixed weight 0.05 | 84.406 | 93.050 | 166 |
| JDE, fixed weight 0.10 | 84.249 | 92.708 | 164 |
| JDE, fixed weight 0.20 | 84.390 | 92.947 | 167 |
| JDE + adaptive r (0.10) | 84.505 | 93.194 | 156 |
| FiLM, fixed weight 0.05 | 84.384 | 93.021 | 165 |
| FiLM + adaptive r (0.10) | 84.506 | 93.196 | 157 |
| Selective FiLM (0.30) | 84.673 | 93.440 | 154 |
| **Selective FiLM (0.45)** | **84.753** | **93.596** | **153** |

In the evaluated configurations, fixed-weight appearance fusion consistently reduced tracking performance.

Continuous reliability weighting recovered much of the loss, and selective appearance association achieved the highest overall HOTA and IDF1.

### Local Evaluation on 98 BSB Test Sequences

| Method | HOTA ↑ | MOTA ↑ | IDF1 ↑ | AssA ↑ | IDSW ↓ |
|---|---:|---:|---:|---:|---:|
| ViA YOLOv12n + Strong Baseline | 62.75 | 70.67 | 77.10 | 64.48 | 3,149 |
| YOLOv12l-P2 (Stage 2) + V4 | 64.50 | **72.71** | 80.94 | 67.62 | 1,094 |
| YOLOv12n-P2 + V4 | 65.01 | 72.65 | 81.30 | 68.31 | 943 |
| **TIR-JDE (Final)** | **65.08** | 72.66 | **81.38** | **68.46** | **907** |

Among the evaluated configurations, the final system achieves the highest HOTA, IDF1 and association accuracy.

The earlier YOLOv12-L configuration keeps the highest MOTA, while the final YOLOv12n-based architecture gives the strongest overall identity preservation.

The detector variants were evaluated at different input resolutions, so these results represent complete system configurations.

### Computational Cost

The table compares the TIR-JDE identity step with a separately trained ReID embedding network on the same detections. Both use the same tracker code.

| Measurement | TIR-JDE | ReID (separate network) | Ratio |
|---|---:|---:|---:|
| Extra identity cost per frame | **0.78 ms** | 40.47 ms | ~52× |
| Shared detector time | 37.70 ms | 37.70 ms | same |
| Total per-frame time (detector + identity) | ~38.5 ms | ~78.2 ms | **~2×** |
| Tracker FPS (update only, GMC included)\* | 130.0 | 113.4 | ~1.15× |

\* Embeddings were precomputed and read from disk for the tracker FPS measurement, so embedding generation is not included in that column.

Per-frame identity computation took 0.78 ms for TIR-JDE and 40.47 ms for the separately trained ReID embedding network. Because the detector time (about 37.7 ms per frame) is shared by both, the end-to-end per-frame time is about 2× lower. This measurement is a single GPU run.

### Evaluation Protocol and Limitations

Tracking performance is measured with TrackEval, using the combined-sequence S0 aggregation protocol.

The local benchmark comprises 98 sequences and 74,537 frames. The final inference pipeline uses the provided first-frame initialization and image-derived predictions.

Development used the 16-sequence validation split held out from the BSB training set. The test annotations were used only once, for the final evaluation, with a frozen configuration. These are single-run results and have not been independently reproduced.

Although TIR-JDE substantially reduces identity switches, track fragmentation remains an open problem. The final system produces 18,223 fragmentations compared with 17,651 for the Strong Baseline.

---

## Investigated Alternatives

Several alternative configurations were investigated during development.

| Method | Experimental observation | Decision |
|---|---|---|
| SAHI input tiling | Increased recall without a demonstrated DetA improvement | Rejected |
| NWD bounding-box loss | No measurable improvement over the control | Rejected |
| P2 detection branch | Improved small-target coverage and recall | Adopted |
| NWD association | Improved geometric matching and identity consistency | Adopted |
| Fixed appearance fusion | Increased identity switches | Rejected |
| Continuous reliability weighting (r) | Recovered most of the appearance-related loss | Ablation only |
| Box-level FiLM | Improved identity retrieval | Adopted |
| Selective appearance association | Improved HOTA, AssA and IDF1 | Adopted |

Detailed experimental records are in the [Experiment Log](experiments.md).
