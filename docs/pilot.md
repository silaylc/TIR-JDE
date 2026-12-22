# Common detector

Because the contribution lies in the tracker, the three compared methods (Strong Baseline, Dist-Tracker, TIR-JDE) use the **same detector** output. The methods differ only in the tracker.

- Starting point: the SOT weight of Strong Baseline (YOLOv12-L, 640 px).
- Training settings and box loss: **those of Dist-Tracker** (Dist's `train.py` plus its fork's `default.yaml`; NWD + SSQ loss).
- Single run, 10 epochs, all training frames: `python -m tir_jde.pipeline train-detector common_detector_bsb seed=0`.
- Settings are in `configs/setting/common_detector.yaml`. For a shorter trial, use `common_detector_bsb_pilot` (same settings, every 2nd frame).

## Trained model

GitHub release [`detector-v1`](https://github.com/silaylc/TIR-JDE/releases/tag/detector-v1): `best.pt` (SHA-256 `9d6a270b5342d6038bafa8abc1fe6ff760cbd2cedf4736049ea5e72f216534a1`), validation examples and a detection video.
Validation (16 sequences, 11,868 frames): mAP50 0.896, mAP50-95 0.526, recall 0.813, precision 0.873.
The pipeline downloads it with `model.detector.init=detector_v1` and verifies the SHA-256.

## Code version

The detector runs in the YOLOv12 code of the Strong Baseline author (an Ultralytics 8.3.63 fork) at commit **a97bba3** (2 July 2025) (`configs/model/common_detector.yaml`). On 3 July 2025 (commit 255f987) the upstream author moved the code to YOLOv12-turbo: the attention block changed from `qkv` + a 7×7 positional layer to `qk` + `v` + 5×5, and the MLP ratio for L/X changed from 1.2 to 1.5. The published `SOT_yolov12l.pt` and `MOT_yolov12n.pt` were saved with the old code. With the new code, evaluation crashes, and during training Ultralytics loads only the tensors that match, so the attention layers start **silently at random**. For this reason the runner compares every `.pt` starting checkpoint with a model rebuilt from the code; if a single tensor does not match, training does not start. Strong Baseline's tracker and ReID stay in their own pinned copy (`configs/model/strong_baseline.yaml`).

## Starting weights

**Strong Baseline's SOT weight** (`SOT_yolov12l.pt`): YOLOv12-L, 640 px, trained on Track 1/2 SOT data, AP50-95 of 0.672 on the SOT validation set. It is downloaded from the upstream repository (commit a97bba3) and its SHA-256 is verified (`model.detector.pretrained.sot`).

- The starting checkpoint recorded in the training log is `yolov12l.pt` (COCO). The paper describes stage 1 as training "from scratch". Reports use the name "Strong Baseline SOT weight" and do not distinguish COCO from scratch.
- `MOT_yolov12n.pt` and the ReID checkpoint `model_0016.pth` are not used. They were trained on the full Track 3 training data with a frame-level split. They have seen all frames of the 16 BSB validation sequences, and also the twins of the test sequences.
- Open check: scene overlap between the SOT data and BSB validation/test (frame fingerprinting).

## Training settings (compared with Dist-Tracker)

| Setting | Dist-Tracker | Common detector | Note |
|---|---|---|---|
| Model, starting point | YOLO12-s, from scratch | YOLOv12-L, SOT weight | common detector decision |
| Box loss | NWD + SSQ | NWD + SSQ (3 fixes, below) | |
| imgsz | 640 | 640 | |
| epochs | 50 | **10** | single, short fine-tuning run |
| batch | 16 | **32** | 64 was faster, but with `multi_scale` (up to 960) it does not fit in 80 GiB; `nbs` 64 keeps the effective batch size |
| optimizer | auto | **SGD** | Dist's long run selects SGD automatically; in 10 epochs `auto` would switch to AdamW |
| lr0, lrf, momentum, weight_decay | 0.01, 0.01, 0.937, 0.0005 | same | Strong Baseline's own MOT fine-tuning also uses 0.01 |
| warmup_epochs | 3 (of 50 epochs) | **0.6** | same ratio (3/50) |
| close_mosaic | 10 (of 50 epochs) | **2** | same ratio; with 10, mosaic would never be on in 10 epochs |
| warmup_bias_lr, copy_paste, multi_scale | 0.1, 0.0, True | same | Strong Baseline fork defaults differ (0.0, 0.1, False); stated explicitly |
| mosaic, scale, translate, flip, hsv, mixup | Ultralytics defaults | same | |
| box, cls, dfl, nbs, amp | 7.5, 0.5, 1.5, 64, True | same | |
| workers | 8 | 8 | on a 12-core A100 machine: 8 data workers, the rest for the main process, validation and logging |
| Validation | Ultralytics default | every 10th frame at epoch ends, full validation set at the end, `conf` 0.01 | does not affect training |

## Box loss: Dist-Tracker SSQ with three fixes

`tir_jde/modeling/adapters/_dist_ssq_loss.py` adapts Dist's `BboxLoss` (Shape-NWD + dynamic WIoU, DFL). At run time it replaces the `BboxLoss` of the Strong Baseline fork; the fork's files are not modified. Three errors in the published Dist code are corrected to match the behaviour described in the paper:

1. The Wasserstein term was not normalised (raw squared pixel distance). It overflows in mixed precision; the NaN box loss in the smoke test came from this. Fix: `1 − exp(−√W₂ / C)` with `C = 5 × mean target size` (the normalisation of the unused `NWDLoss` in the Dist repository).
2. Training progress never reached the loss (`batch['epoch']` does not exist in Ultralytics), so the NWD → WIoU switch never happened. Fix: an `on_train_epoch_start` callback passes `epoch / epochs` to the loss.
3. For WIoU, IoU was computed on `xyxy` boxes with the default `xywh=True`. Fix: `xywh=False`.

## Limitations

- Single run, single seed: the effect of each setting was not measured separately. Settings were taken from Dist-Tracker.
- The common detector is trained in the Strong Baseline's YOLOv12 code. Dist-Tracker's own detector (YOLO12-s) is not part of the main comparison.
- The starting point of the SOT weight (COCO or from scratch) is described inconsistently in the upstream sources.
