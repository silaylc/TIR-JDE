# Strong Baseline tracker (patched)

The BoT-SORT tracker of the Strong Baseline ([wish44165/YOLOv12-BoT-SORT-ReID](https://github.com/wish44165/YOLOv12-BoT-SORT-ReID), commit `a97bba3`), run on saved detections. The source code is not modified. Changes ("patches") are applied at run time in `runner.py`, and each run prints counters (`PATCH_STATS`) that show which patches were actually active.

| File | Purpose |
|---|---|
| `track.py` | New tracker per sequence; frame 1 uses ground truth (Track 3 protocol), then detections with score > 0.09 |
| `runner.py` | Installs the patches, then runs `track.py` |
| `costs.py` | NWD cost (numpy; tested) |
| `api.py` | Single Python call: `run_tracker(...)`; raises an error if a requested patch did not run |

## Patches and experiment results

| Patch | How to enable | Status |
|---|---|---|
| NWD cost | `cost_mode="nwd"` | **Enabled** (E1: HOTA +0.067) |
| Coasting | `coast_k=K` | **Enabled, K = 10** (E1c) |
| Camera motion compensation (CMC) | `cmc="sparseOptFlow"` | **Enabled** (E2) |
| Kalman Q/R scaling | `--kf_q`, `--kf_r` | Disabled (Experiment 4b: no gain) |
| Mahalanobis gate, confidence decay | `patches="gate"` / `"gate,conf"` | Disabled (E5a: with NWD it only tightens) |
| Appearance, weighted fusion | `emb_dir=..., fuse_w=w` | Disabled (E7a: HOTA did not improve with head-only embeddings) |

Frozen configuration: `api.FROZEN` and [`configs/tracker/frozen.yaml`](../../../configs/tracker/frozen.yaml).

## Usage

```python
from tir_jde.trackers.sb import FROZEN, run_tracker

stats = run_tracker(
    dets_dir="dets/", gt_dir="gt/", images="frames/", seqs=["BB1_00", "C_04"], out_dir="out/",
    sb_botsort="YOLOv12-BoT-SORT-ReID/BoT-SORT", **FROZEN,
)
```

Detection file: `frame, x1, y1, x2, y2, score`. Output: `frame, id, x, y, w, h, score, -1, -1, -1` (MOTChallenge).
