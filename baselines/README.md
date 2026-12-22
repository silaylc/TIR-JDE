# Baselines

Baseline code is not copied into this repository. Each baseline runs in its own repository, at a pinned commit, and in its own Python environment. The TIR-JDE pipeline calls them through the adapters in `tir_jde/modeling/adapters/`.

| Model | Repository used (untrained, upstream code) | Commit | Config |
|---|---|---|---|
| Strong Baseline | [silaylc/Yolov12_BoT-SORT_Re-ID](https://github.com/silaylc/Yolov12_BoT-SORT_Re-ID) | `4ecdd24` | `configs/model/strong_baseline.yaml` |
| Dist-Tracker | [silaylc/YOLOv12-Dist-Tracker](https://github.com/silaylc/YOLOv12-Dist-Tracker) | `52b1729` | `configs/model/dist_tracker.yaml` |

Rules:

- The published weights of the upstream authors are not used. Both baselines are trained from scratch on the BSB training sequences. (If the Strong Baseline ReID weight is wanted, it can be passed with `model.reid.weights=<path>`.)
- The code is not modified. The adapter only passes the data path, the seed and the config parameters.
- If the repository has local changes, the run is refused.
- Outputs are written in MOTChallenge format and scored with the same TrackEval code in `tir_jde/eval/`.

Details: [`docs/pipeline.md`](../docs/pipeline.md).

Note: the common detector used in the main comparison is different from these baselines. It starts from the Strong Baseline SOT weight. See [`docs/pilot.md`](../docs/pilot.md).
