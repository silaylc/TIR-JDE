# Model comparison pipeline

Every compared model (Strong Baseline, Dist-Tracker, and TIR-JDE in the future) is trained and tested **on the same data, with the same validation group and the same evaluation code**. Each run's dataset, model type, parameters, training curves, test metrics and outputs are logged to MLflow (DagsHub).

```
            configs/experiment/<experiment>.yaml  (+ changes such as seed=…, model.detector.epochs=…)
                                   │
 ┌─────────────┐   ┌─────────────────────────────┐   ┌──────────────────┐   ┌─────────────┐
 │ preprocess  │ → │ train (adapter)             │ → │ evaluate         │ → │ visualize   │
 │ tir_jde/    │   │ tir_jde/modeling/adapters/  │   │ tir_jde/eval/    │   │ tir_jde/    │
 │ dataset.py  │   │ upstream code, own env      │   │ TrackEval (shared)│  │ plots.py    │
 └─────────────┘   └─────────────────────────────┘   └──────────────────┘   └─────────────┘
        └──────────────────────── all stages write to the same MLflow run ────────────────┘
```

## Commands

```bash
python -m tir_jde.pipeline make-val   strong_baseline_bsb --fraction 0.15  # once: data/splits/val.txt
python -m tir_jde.pipeline preprocess strong_baseline_bsb
python -m tir_jde.pipeline run        dist_tracker_bsb seed=0               # train + evaluate + visualize
python -m tir_jde.pipeline run        strong_baseline_bsb seed=0 tag=smoke model.detector.epochs=1
python -m tir_jde.pipeline compare    strong_baseline_bsb dist_tracker_bsb --seeds 0 1 2
python -m tir_jde.pipeline eval-detector  common_detector_bsb tag=zeroshot          # starting weight, no training
python -m tir_jde.pipeline train-detector common_detector_bsb_pilot seed=0 tag=R0a  # detector only
python -m tir_jde.pipeline pilot-report   common_detector_bsb_pilot
```

For the common detector, its pilot and its decision rule, see [`pilot.md`](pilot.md).

## Stages

**Preprocess** (`tir_jde/dataset.py`): converts the raw BSB data (video or frames + MOTChallenge labels).

| Output | Used by |
|---|---|
| `yolo/{train,val}/{images,labels}` + `dataset.yaml` | both detectors; file names keep the sequence (`C_01_00001.jpg`) |
| `reid/MOT20/bounding_box_{train,test}` | Strong Baseline ReID; train = training sequences, test = validation sequences |
| `track/val/Test_imgs` + `TestLabels_FirstFrameOnly` | tracker input (Track 3 layout) |
| `gt/val/<seq>.txt` | shared evaluation |

Outputs are named with a **split hash** (`bsb-<hash>`). If the sequence lists or the conversion settings change, a new folder is created, so an old one cannot be used by mistake. The hash is written to MLflow as the `data.split_hash` tag.

**Train** (`tir_jde/modeling/adapters/`): each model runs in its own repository, in its own Python environment, **with its code unchanged**. The adapter only passes the data path, the seed and the parameters from the config.

| Model | Environment | Notes |
|---|---|---|
| Strong Baseline | Python 3.11, torch 2.2.2 + flash-attn | the upstream `YOLO(...).train(...)` call in `train.py` + seed; ReID via the upstream `train_net.py` |
| Dist-Tracker | Python 3.8, torch 2.4.1 | upstream Ultralytics fork; if the pip `ultralytics` package is installed, the run stops (otherwise NWD/SSQ loss would be silently disabled) |

The repository is pinned to the commit in the config. If the repository has local changes, the run is refused.

**Evaluate** (`tir_jde/eval/trackeval_runner.py`): every model's MOTChallenge output is scored with the same TrackEval code: HOTA, DetA, AssA, LocA, IDF1, IDP, IDR, MOTA, MOTP, IDSW, FP, FN, Frag, and end-to-end FPS (wall-clock time including model loading). Per-sequence results are saved as `per_sequence.csv`.

**Visualize** (`tir_jde/plots.py`): a per-sequence HOTA chart and tracking videos for selected sequences (coloured boxes = prediction + ID, grey = ground truth).

**Compare**: a mean ± std table over the seeds of each experiment (`comparison.csv`) and a chart.

## Evaluation protocol (BSB)

The three methods (Strong Baseline, Dist-Tracker, TIR-JDE) run under the same protocol, which matches the BSB protocol.

| Rule | Content |
|---|---|
| Input | all frames of the sequence + `TestLabels_FirstFrameOnly` (the boxes given for frame 1) |
| Frame 1 | the tracker is initialised with the given boxes (confidence 1.0); no detector is used on frame 1 |
| Frame 2 onwards | detector + tracker |
| Empty frame 1 | no tracks on frame 1 (e.g. MultiUAV-068) |
| Output | `frame,id,x,y,w,h,score,-1,-1,-1`; frames start at 1; coordinates in the original 640×512 |
| Evaluation | TrackEval over all frames (including frame 1); HOTA is the main metric, with IDF1, MOTA and IDSW alongside |

How each method complies:

- **Strong Baseline:** the upstream `tools/predict_track3.py` uses the given boxes on frame 1 instead of detector output. No change.
- **Dist-Tracker:** the paper defines the problem as "tracking initialised with known detections in the first frame". However, the FLIT algorithm has no step specific to the first frame. The `track.py` in the repository calls `model.track`, does not read the frame-1 ground truth, and runs Ultralytics BoT-SORT (`botsort.yaml`) instead of FLIT. **First-frame initialisation is not part of the paper or the upstream code. It is a protocol adaptation added to follow the BSB protocol.** The TIR-JDE runner (`_ultralytics_runner.py`) registers an `on_predict_postprocess_end` callback, without changing the upstream code. The callback replaces the frame-1 detections with the given boxes. It is registered before the tracker callback and identifies frame 1 from the file name. Later frames are identical to `model.track`. Config: `model.tracker.first_frame_gt` (default `false` until `protocol.first_frame_match = 1.0` is confirmed with the real Ultralytics).
- **TIR-JDE:** the tracker is written to follow this protocol.

**Known behaviour (empty frame 1):** the Ultralytics tracker is not called on frames without detections (`if len(det) == 0: continue`). The internal frame counter therefore does not advance, and the first frame with a detection becomes the tracker's "frame 1". Tracks are activated there immediately. This is existing behaviour of the upstream code (the Strong Baseline has a similar case). It only affects sequences whose frame 1 is empty.

**Automatic check:** on each evaluation, the first frame of the output is compared with the given boxes (IoU ≥ 0.99). MLflow receives `protocol.first_frame_match` (should be 1.0) and `protocol.first_frame_extra` (should be 0). A warning is printed on mismatch.

## What is logged to MLflow

| | |
|---|---|
| Parameters | the full merged config (`model.detector.epochs`, `data.reid.first_fraction`, `seed`, …), dataset counts |
| Tags | `model`, `dataset`, `seed`, `data.split_hash`, `baseline.commit`, `tir_jde.commit`, `config.hash` |
| Metrics | `train.*` (loss and mAP per epoch), `val.*` (HOTA, IDF1, MOTA, …), `val.FPS_end_to_end` |
| Artifacts | `config/config.yaml`, `pip freeze` output of each environment, training logs, `best.pt`, predictions, charts, videos |

Tracking server: `MLFLOW_TRACKING_URI`; if unset, `DAGSHUB_TOKEN` with `https://dagshub.com/slaaylc/TIR-JDE.mlflow`; if neither is set, `<work_dir>/mlflow.db` (local SQLite; open with `mlflow ui --backend-store-uri sqlite:///<work_dir>/mlflow.db`).

One experiment + seed (+ `tag`) is **one MLflow run**. Train, evaluate and visualize all write to that run. If the same run name is used with different settings (e.g. a different number of epochs), the pipeline stops. For new settings, use a new `seed` or `tag=...`.

### Safety net: journal and backup MLflow

The MLflow server never stops a training run:

1. Every logging call is first written to the `mlflow_journal.jsonl` file in the run folder, and then sent to the server.
2. If the server is unreachable when a stage starts, the pipeline retries 3 times (20 seconds apart). If it still fails, the stage runs without MLflow and the logs accumulate in the journal. A failed send during a stage only prints a warning.
3. At the end of each stage, the journal is copied to a second, local MLflow: `<work_dir>/mlflow_backup.db` (files in `<work_dir>/mlartifacts_backup`). Open it with `mlflow ui --backend-store-uri sqlite:///<work_dir>/mlflow_backup.db`. To disable it, set `TIRJDE_MLFLOW_BACKUP=off`.
4. Logs that did not reach the server are sent later with `python -m tir_jde.pipeline mlflow-sync <experiment> seed=<s> [tag=<t>]`. Status is stored in `mlflow_sync.json`.

## Adding a new model

1. `configs/model/<model>.yaml` and `configs/experiment/<model>_bsb.yaml`
2. `tir_jde/modeling/adapters/<model>.py`: a class that inherits from `Adapter`, with `train()` and `track()`
3. Register it in the `ADAPTERS` dictionary

`track()` must only write one MOTChallenge file per sequence. Evaluation and logging are shared.
