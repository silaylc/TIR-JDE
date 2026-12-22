# Dist-Tracker

Winner of Track 3 of the 4th Anti-UAV Challenge. It uses motion information only; it has no appearance embedding.
Code: [silaylc/YOLOv12-Dist-Tracker](https://github.com/silaylc/YOLOv12-Dist-Tracker) (a copy without weights).
Adapter: `tir_jde/modeling/adapters/dist_tracker.py`.

- Environment: Python 3.8, torch 2.4.1, the upstream Ultralytics fork. The pip `ultralytics` package must not be installed. If it is, the fork is replaced and the NWD/SSQ loss is silently disabled. The adapter detects this and stops the run.
- Training: `yolo12-UAV.yaml`, 50 epochs, 640 px. Tracking: `botsort.yaml`, 1280 px, conf 0.
- The upstream authors report only MOTA. This repository also reports IDF1, IDSW, HOTA and FPS.

```bash
python -m tir_jde.pipeline run dist_tracker_bsb seed=0
```
