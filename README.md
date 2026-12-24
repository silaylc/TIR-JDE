<div align="center">

# TIR-JDE

### Degradation-Adaptive Small Target Detection and Joint Identity Embedding for Multi-Object Tracking in Thermal Infrared UAV Imagery

**P2 small-object detection · FiLM-conditioned identity embeddings · Selective motion–appearance association**

Capstone research project

[Architecture](#final-architecture) · [Video demos](#qualitative-results) · [Benchmark](#results) · [Weights & tracker](#weights-and-tracker) · [Setup](#setup)

![TIR-JDE tracking output on T_12](docs/media/tir-jde-preview.gif)

**TIR-JDE tracking output (T_12) — no identity switch in this excerpt**  
[See the comparisons with the Strong Baseline](#qualitative-results)

</div>

## Research highlights

| HOTA ↑ | IDF1 ↑ | ID switches ↓ |
|:---:|:---:|:---:|
| **65.08** | **81.38** | **907** |
| +2.33 points | +4.28 points | −71.2% |

*Measured on the complete BSB test set (98 sequences, 74,537 frames), relative to ViA + Strong Baseline. See [results](#results).*

Tracking tiny thermal targets is challenging because low spatial resolution, ambiguous appearance, and camera motion can make identity assignment unreliable. TIR-JDE extends the ViA YOLOv12n detector with a stride-4 P2 prediction branch. It uses degradation-conditioned identity features only when motion cues leave candidate matches ambiguous.

## Beyond the Strong Baseline

The **Beyond Strong Baseline** competition is built on the 200 publicly available training videos of **4th Anti-UAV Challenge Track 3**: the same thermal footage and the same difficulties, with tiny UAVs, multiple targets, camera motion and easily confused identities. The organizers re-split these videos into 102 training and 98 test sequences.

**My goal was to surpass the Strong Baseline, and I achieved it in a short time.** TIR-JDE ranks above it on the [competition's own evaluation](https://www.codabench.org/competitions/17900/#/results-tab).

| Official score | Strong Baseline | **TIR-JDE** | Gain |
|---|---:|---:|---:|
| HOTA ↑ | 63.13 | **65.39** | +2.26 |
| IDF1 ↑ | 77.62 | **81.77** | +4.15 |
| MOTA ↑ | 71.19 | **73.20** | +2.00 |
| ID switches ↓ | 3,375 | **906** | −73.2% |

<sub>Submitted as `silayolcu`.</sub>

## Qualitative results

The videos illustrate selected tracking scenarios. Aggregate performance is evaluated on the complete test set, not just these examples. The same thermal footage is shown with method-specific track IDs; the HOTA and IDSW labels describe the entire sequence, not the displayed frame or clip. These examples are selected for visible improvements and are not a representative sample of all sequences.

### C_07 — abrupt camera motion

![C_07 comparison of Strong Baseline and TIR-JDE](docs/media/c07-comparison.jpg)

| ViA + Strong Baseline | TIR-JDE |
|:---:|:---:|
| HOTA 50.70 · IDSW 281 | **HOTA 69.55 · IDSW 16** |

When the camera moves abruptly, the targets jump by more than their own size (about 6 px) between two frames. 269 of the 281 Strong Baseline switches happen in such frames, while TIR-JDE keeps most identities. The video covers frames 196–555; a red box marks each identity switch for one second.

[Watch the C_07 comparison video](docs/media/c07-comparison.mp4)

### T_04 — 30 targets, zero identity switches

![T_04 comparison of Strong Baseline and TIR-JDE](docs/media/t04-comparison.jpg)

| ViA + Strong Baseline | TIR-JDE |
|:---:|:---:|
| HOTA 44.62 · IDSW 30 | **HOTA 51.66 · IDSW 0** |

Thirty UAVs move in front of open sky and dense forest. TIR-JDE produces exactly 30 track IDs and no identity switch over all 750 frames, while the Strong Baseline produces 67 track IDs.

[Watch the T_04 comparison video](docs/media/t04-comparison.mp4)

### Landing_00 — cluttered street scene

![Landing_00 comparison of Strong Baseline and TIR-JDE](docs/media/landing00-comparison.jpg)

| ViA + Strong Baseline | TIR-JDE |
|:---:|:---:|
| HOTA 24.92 · IDSW 204 | **HOTA 33.73 · IDSW 20** |

Small targets descend in front of windows, tree trunks and a hedge. This is a hard sequence: both systems find only about half of the target boxes, so HOTA stays low, but TIR-JDE makes about ten times fewer identity switches. The video covers frames 285–644.

[Watch the Landing_00 comparison video](docs/media/landing00-comparison.mp4)

### BB1_00 — zero identity switches

![BB1_00 comparison of Strong Baseline and TIR-JDE with enlarged targets](docs/media/bb1-00-comparison.jpg)

The Strong Baseline switches identities 17 times in this sequence, while TIR-JDE never does (**IDSW 17 → 0**). TIR-JDE also achieves a higher HOTA. The video covers all 750 frames and marks every identity switch.

[Watch the BB1_00 comparison video](docs/media/bb1-00-comparison.mp4)

C_07 and Landing_00 are 360-frame excerpts; T_04 and BB1_00 cover all 750 frames. The videos are re-encoded for repository distribution, and the animated preview at the top shows frames 460–555 of T_12 at reduced resolution. Source: BSB test imagery ([Chen, Yu-Hsi, 2025](https://doi.org/10.5281/zenodo.16299533)); visualizations add tracking annotations, method labels and crops.

<a name="final-architecture"></a>

[![TIR-JDE architecture showing multiscale detection and the FiLM-conditioned identity branch for selective association](docs/media/tir-jde-architecture.png)](docs/media/tir-jde-architecture.png)

### Why these components?

| Component | Why we used it | Experimental result |
|---|---|---|
| **P2 branch** | Targets below 8 px can be missed on the stride-8 grid | Small targets with no candidate anchor: 38.0% → 0.8% ¹ |
| **NWD** | For tiny boxes, a 1–2 px shift can drop IoU to zero | HOTA 51.1 → 57.1, ID switches 2,379 → 495 ² |
| **Camera motion compensation** (sparse optical flow) | Tracks break when the camera moves | Off: HOTA 51.9, 1,874 ID switches. On: 61.8 and 461 ² |
| **FiLM** | Thermal image quality varies from target to target | Identity matching after 30 frames: 48.35% → 50.93% ³ |
| **Selective association** | Position is usually more reliable than appearance, but not always enough | Appearance 78% and position 86% correct; appearance solves 53% of the cases where position fails ³ |

¹ Initial YOLOv12-L detector experiment. ² Early tracker development experiments on 16 validation sequences. ³ Identity matching experiments.

Details are in the [project overview](docs/project-overview.md).

## Results

### Validation (16 BSB training-split sequences)

| Method | HOTA ↑ | DetA ↑ | AssA ↑ | IDF1 ↑ | IDSW ↓ |
|---|---:|---:|---:|---:|---:|
| ViA + V4 | 83.80 | 86.26 | 81.51 | 92.93 | 167 |
| ViA-P2 + V4 | 84.51 | 87.10 | 82.07 | 93.25 | 156 |
| ViA-P2 + V4 + selective FiLM/JDE | **84.75** | **87.11** | **82.53** | **93.60** | **153** |

**Detector adaptation.** With V4 fixed, adapting the pretrained ViA detector raised validation HOTA from 83.80 to 84.51 (+0.71 points) and reduced ID switches from 167 to 156. We ran **19 additional epochs** at 1600 × 1280. The first four trained the P2 branch with ViA frozen. Joint fine-tuning stopped after 15 epochs, with epoch 10 selected by the validation proxy. This count excludes ViA pretraining and separate identity-head training.

### Full test-set evaluation (98 BSB sequences)

The results below are measured tracking results from the completed evaluation on **all 98 BSB test sequences, comprising 74,537 frames**. The final checkpoint and tracker configuration were selected using the separate 16-sequence validation split. Test scoring uses TrackEval with combined-sequence HOTA (S0). The tables below are project-reported test-set results, and the official Codabench score is given above.

| Method | Source | HOTA ↑ | MOTA ↑ | IDF1 ↑ | AssA ↑ | IDSW ↓ |
|---|---|---:|---:|---:|---:|---:|
| ViA (YOLOv12n) + Strong Baseline | Reference | 62.75 | 70.67 | 77.10 | 64.48 | 3149 |
| Stage 2 (YOLOv12l-P2) + V4 | **Ours** | 64.50 | **72.71** | 80.94 | 67.62 | 1094 |
| ViA-P2 (YOLOv12n) + V4 | **Ours** | 65.01 | 72.65 | 81.30 | 68.31 | 943 |
| TIR-JDE (YOLOv12n-P2) + selective FiLM | **Ours** | **65.08** | 72.66 | **81.38** | **68.46** | **907** |

**Why JDE?** A separate ReID model adds a considerable computational load to tracking. In our measurement, identity extraction took 40.47 ms per frame with a separate ReID model and 0.78 ms with the JDE head (measured with an early JDE head).

**Our contributions:**
- **Stage 2** detector (YOLOv12l-P2)
- **ViA-P2:** a P2 branch added to the ViA detector
- **V4:** our custom tracker
- **JDE identity head:** a lightweight alternative to a separate ReID model. It produces 128-D identity embeddings directly from detector features (plain JDE for the ablation, FiLM-conditioned in the final model).
- **r (continuous reliability weighting):** a component we designed and tested. It is disabled in the final TIR-JDE.
- **Selective FiLM** association (TIR-JDE)

The ViA detector and the Strong Baseline belong to the reference work.

**Lower-resolution inference.** Stage 2 (YOLOv12l-P2) + V4 ran at 960 px and scored 64.50 HOTA, **1.75 points above** ViA + Strong Baseline at 1600 px. Both the detector and tracker changed, so this comparison measures the complete systems. It does not establish a lower training cost. The final 1600 px TIR-JDE system gained a further 0.58 HOTA over Stage 2, which retained the highest MOTA.

Against ViA + Strong Baseline, TIR-JDE improved HOTA by 2.33 points and reduced ID switches by 71.2%.

## Data

The study uses the Beyond Strong Baseline (BSB) sequence-wise split of the 4th Anti-UAV Challenge Track-3 data: 102 training-split sequences (including a fixed 16-sequence validation subset) and 98 separate test sequences. The corrected BB2P_02 test archive has 1,240 frames. The full corrected test set comprises 74,537 frames.

**Evaluation protocol.** For the reported final system, checkpoint and tracker-setting selection are based on validation data, not test scores. At test-time inference, only the protocol-provided first-frame initialization annotations are supplied to the tracker; annotations from subsequent frames are used to evaluate predictions, not as tracker inputs. The final system includes offline trajectory refinement.

Download the data from the [BSB project](https://github.com/wish44165/YOLOv12-BoT-SORT-ReID). Except for the annotated demonstration excerpts above, raw imagery, non-public labels and generated result archives are not included in this repository.

Exploratory data analysis of the BSB training split: [EDA report](docs/eda/bsb_eda.html) (download the file and open it in a browser).

## Repository structure

| Path | Purpose |
|---|---|
| `tir_jde/` | Research implementation |
| `configs/` | Model, experiment and tracking configurations |
| `data/splits/` | Sequence split definitions |
| `docs/` | Method, experiment history and reproducibility notes |
| `tests/` | Unit and smoke tests |
| `notebooks/` | Research notebooks, when packaged for release |

## Weights and tracker

| Checkpoint | Role |
|---|---|
| [best_joint.pt](weights/best_joint.pt) | Final ViA-P2 detector, joint epoch 10 |
| [YOLOv12l-P2 Stage 2](weights/stage2/) | Earlier 960 px detector, epoch 10 (`last.pt`), 64.50 test-set HOTA with V4 |
| [best_branch.pt](weights/best_branch.pt) | P2 initializer required by the detector script |
| [joint_jde_film_best.pt](weights/joint_jde_film_best.pt) | Final FiLM-conditioned identity head, 25,000 steps |
| [joint_jde_best.pt](weights/joint_jde_best.pt) | Plain JDE identity head for the ablation, 25,000 steps |

[Verify the weights](weights/SHA256SUMS) with `(cd weights && sha256sum -c SHA256SUMS)`. The [detector script](scripts/final/official_joint_infer.py) also requires the original ViA checkpoint and compatible YOLOv12 source. The final ViA-P2 and identity checkpoints contain state dictionaries. Use the [loading notes](docs/final_system.md#reproduction-status) before running inference.

**Stage 2 benchmark.** After cloning the repository, run the following command from its root. It combines six parts and checks the SHA-256 digest before writing `weights/yolov12l_p2_stage2.pt`. No GPU or PyTorch installation is required for this step.

```bash
python scripts/final/restore_stage2.py
```

This is the original YOLOv12l-P2 `last.pt` from a 10-epoch Stage 2 run at 960 px. Use the compatible [YOLOv12 fork](https://github.com/wish44165/YOLOv12-BoT-SORT-ReID/tree/a97bba3252814543a48286b74ef182e731f38221/BoT-SORT/yolov12) for this model. Keep it separate from the final ViA-P2 nano detector.

**Tracker source** · [V4 + selective association and postprocessing](tir_jde/trackers/final_selective.py) · [Base tracker modules](tir_jde/trackers/sb/) · [Final settings](configs/tracker/tir_jde_final.json)

The tracker reads cached detections and 128-D identity embeddings. The final configuration uses FiLM for ambiguous matches. Continuous reliability weighting (`r`) is disabled and has no separate learned checkpoint.

After setup, inspect the exact generated tracker code or view the tracking arguments with

```bash
python scripts/final/export_tracker.py ./build/v4_selective
python -m tir_jde.trackers.final_selective --help
```

## Setup

The original package and baseline pipeline are retained.

```bash
make create_environment
conda activate tir-jde
make requirements
```

The reported full-test-set evaluation was completed using the research pipeline. The repository provides the detector scripts, model checkpoints and tracker implementation for reproducing that workflow. The final detector requires the compatible ViA YOLOv12 fork and its checkpoints; the final tracker requires its BoT-SORT implementation and cached detector/identity outputs. See the [final system notes](docs/final_system.md) for prerequisites and release-specific reproduction details. The earlier CLI documented in [docs/pipeline.md](docs/pipeline.md) is distinct from the final research workflow.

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
