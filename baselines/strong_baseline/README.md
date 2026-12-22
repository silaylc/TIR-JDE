# Strong Baseline

YOLOv12 + BoT-SORT + FastReID (SBS-S50). Code: [silaylc/Yolov12_BoT-SORT_Re-ID](https://github.com/silaylc/Yolov12_BoT-SORT_Re-ID)
(a copy without weights of the upstream author's repository). Adapter: `tir_jde/modeling/adapters/strong_baseline.py`.

- Environment: Python 3.11, torch 2.2.2 (CUDA 11.8), flash-attn 2.7.3. Requires an Ampere GPU (A100).
- Detector: `BoT-SORT/yolov12`, the upstream `YOLO(...).train(...)` call in `train.py` + seed.
- ReID: the upstream `fast_reid/tools/train_net.py`, using the `reid/MOT20` crops produced by preprocessing.
- Tracking: `tools/predict_track3.py`, 1600 px, `--with-reid`.

```bash
python -m tir_jde.pipeline run strong_baseline_bsb seed=0
```

## Differences from the upstream code (commits in this copy)

| Commit | Change | Reason |
|---|---|---|
| `f74b91d` | restored `assets/existing_methods_overview.png` | The upstream AMP check (`ultralytics/utils/checks.py`) uses this image; it was missing from the copy |
| `4ecdd24` | `fast_reid/fastreid/engine/train_loop.py`: `zero_grad()` → `zero_grad(set_to_none=False)` | FastReID's `ContiguousParams` optimisation requires the gradient buffers not to be cleared. Since PyTorch ≥ 2.0 the default is `set_to_none=True`, which stopped ReID training at the first step. This matches PyTorch 1.x behaviour; training results do not change. |

ReID starts from an ImageNet-pretrained backbone, as in the upstream config (`MODEL.WEIGHTS: ''`). The trained `model_0016.pth` that the upstream `train_net.py` downloads is not used for training.
