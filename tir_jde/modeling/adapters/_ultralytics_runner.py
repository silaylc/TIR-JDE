"""Runs inside a baseline's own Python environment (not the pipeline's).

Called as ``<baseline python> _ultralytics_runner.py <job.json>``. The job names
the folder that contains the baseline's own ``ultralytics`` package
(``lib_root``); it is put first on ``sys.path`` and the import is checked, so a
pip-installed ``ultralytics`` can never silently replace the authors' fork.

Modes:
- ``train``: ``YOLO(model).train(**train_args)``; prints the save directory.
- ``val``: ``YOLO(weights).val(...)``; returns the detection metrics.
- ``track``: ``YOLO(weights).track(...)`` on every sequence folder, writes one
  MOTChallenge file per sequence and the end-to-end frames-per-second.
  With ``first_frame_dir`` (BSB protocol), the detections of each sequence's
  first frame are replaced by the given first-frame boxes before the tracker
  sees them; every later frame runs exactly as ``model.track`` does.

Only the standard library is imported at module level so the file works on
the Python versions the baselines pin (3.8+).
"""

import glob
import json
import os
import sys
import time
from pathlib import Path


def _import_fork(lib_root: str):
    lib_root = str(Path(lib_root).resolve())
    sys.path.insert(0, lib_root)
    for mod in [m for m in sys.modules if m == "ultralytics" or m.startswith("ultralytics.")]:
        del sys.modules[mod]
    import ultralytics  # noqa: E402
    from ultralytics import YOLO  # noqa: E402

    loaded = str(Path(ultralytics.__file__).resolve())
    if not loaded.startswith(lib_root):
        raise RuntimeError(
            f"Wrong ultralytics package imported: {loaded} (expected the fork under {lib_root}). "
            "Uninstall the pip package in this environment: pip uninstall -y ultralytics"
        )
    print(f"[runner] ultralytics from {loaded}", flush=True)
    return YOLO


def _check_weights_match_code(model) -> None:
    """A checkpoint must fit the fork's code exactly before it is trained or evaluated.

    Ultralytics rebuilds the model from the checkpoint's yaml with the *installed* code and
    copies only the tensors whose names and shapes match; anything else silently starts from
    random values (e.g. YOLOv12 v1 attention ``qkv``/7x7 vs turbo ``qk``+``v``/5x5). Here the
    model is rebuilt the same way and every tensor must match in both directions."""
    from ultralytics.nn.tasks import DetectionModel

    loaded = model.model.float().state_dict()
    fresh = DetectionModel(cfg=model.model.yaml, nc=model.model.yaml.get("nc"), verbose=False).state_dict()
    mismatch = [k for k, v in loaded.items() if k not in fresh or tuple(fresh[k].shape) != tuple(v.shape)]
    missing = [k for k in fresh if k not in loaded]
    if mismatch or missing:
        raise RuntimeError(
            f"Checkpoint bu kodla uyumsuz: {len(mismatch)} tensör uymuyor, {len(missing)} tensör eksik "
            f"(ör. {(mismatch + missing)[:4]}). Ağırlığı kaydeden kod sürümünü kullanın."
        )
    print(f"[runner] ağırlık-kod uyumu tamam: {len(loaded)} tensör", flush=True)


GUARD_EXIT = {"time": 42, "oom": 43, "nan": 44, "preflight": 45}


class GuardStop(RuntimeError):
    """Raised by a guard; the runner writes the guard report and exits with the matching code."""

    def __init__(self, kind: str, info: dict):
        super().__init__(f"{kind}: {info}")
        self.kind, self.info = kind, info


def _load_p2_module(path: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location("tir_p2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_p2(job: dict) -> dict:
    """SOT (or any detector) weights -> P2 checkpoint; P3/P4/P5 outputs are checked to be unchanged."""
    _import_fork(job["lib_root"])
    p2 = _load_p2_module(job["p2_module"])
    v1, model = p2.build_p2(job["weights"], seed=job.get("seed", 0), imgsz=job.get("imgsz", 960), check=True)
    out = p2.save_checkpoint(model, job["out"])
    return {"p2_checkpoint": out}


def _install_guards(model, job: dict) -> None:
    """Fail-fast checks inside the training run (no separate smoke run):

    - every batch: loss finite, otherwise abort (the last finished epoch's last.pt stays intact);
    - first optimizer steps: P2 parameters changed; physical batch, accumulation, EMA, gradient clipping logged;
    - iterations 30..check_iter: projected epoch time; above ``max_epoch_hours`` the run stops early so the
      caller can restart with the fallback settings (epochs / frame_step)."""
    import math as _m
    import inspect

    g = job.get("guards") or {}
    report = Path(g["report"]) if g.get("report") else None
    state = {"t30": None, "snap": None, "checked": False, "prefixes": ()}

    def write(name: str, data: dict) -> None:
        if report is not None:
            report.parent.mkdir(parents=True, exist_ok=True)
            (report.parent / name).write_text(json.dumps(data, indent=2))

    def on_train_start(trainer):
        m = trainer.model
        yaml_cfg = m.yaml
        p2 = _load_p2_module(job["p2_module"]) if job.get("p2_module") else None
        if p2 is not None and g.get("expect_p2", True):
            state["prefixes"] = p2.p2_parameter_prefixes(yaml_cfg)
            state["snap"] = {n: p.detach().clone() for n, p in m.named_parameters() if n.startswith(state["prefixes"])}
            if not state["snap"]:
                raise GuardStop("preflight", {"error": "P2 parametreleri bulunamadı", "prefixes": state["prefixes"]})
        src = inspect.getsource(trainer.optimizer_step)
        write("preflight.json", {
            "batch_physical": trainer.batch_size, "accumulate": trainer.accumulate, "nbs": trainer.args.nbs,
            "effective_batch": trainer.batch_size * trainer.accumulate,
            "ema_enabled": trainer.ema is not None, "amp": bool(trainer.amp),
            "grad_clip_in_source": "clip_grad_norm_" in src, "grad_clip_max_norm_10": "max_norm=10" in src,
            "optimizer": type(trainer.optimizer).__name__,
            "param_groups_lr": [pg["lr"] for pg in trainer.optimizer.param_groups],
            "iterations_per_epoch": len(trainer.train_loader), "p2_params_tracked": len(state["snap"] or {}),
        })

    def on_train_batch_end(trainer):
        it = state.setdefault("it", 0) + 1
        state["it"] = it
        li = trainer.loss_items
        if li is not None and not all(_m.isfinite(float(v)) for v in li):
            raise GuardStop("nan", {"iteration": it, "loss_items": [float(v) for v in li]})
        if it == 30:
            import time as _t

            state["t30"] = _t.perf_counter()
        check_iter = int(g.get("check_iter", 150))
        if it == check_iter and state["t30"] is not None:
            import time as _t

            ips = (check_iter - 30) / (_t.perf_counter() - state["t30"])
            hours = len(trainer.train_loader) / ips / 3600
            data = {"iterations_per_s": ips, "iterations_per_epoch": len(trainer.train_loader),
                    "projected_epoch_hours": hours, "max_epoch_hours": g.get("max_epoch_hours")}
            write("time_check.json", data)
            if g.get("max_epoch_hours") and hours > g["max_epoch_hours"]:
                raise GuardStop("time", data)
        # Not before iteration 100: in the first iterations the AMP GradScaler skips optimizer steps (its initial
        # scale overflows) and the warmup learning rate of the weight groups is ~0, so nothing moves yet.
        if not state["checked"] and state["snap"] is not None and it >= int(g.get("p2_check_iter", 100)):
            moved = sum(1 for n, p in trainer.model.named_parameters()
                        if n in state["snap"] and not bool((p.detach() == state["snap"][n]).all()))
            write("p2_update_check.json", {"tracked": len(state["snap"]), "changed": moved, "iteration": it,
                                           "accumulate": int(trainer.accumulate),
                                           "lr": [float(pg["lr"]) for pg in trainer.optimizer.param_groups]})
            if moved == 0:
                raise GuardStop("preflight", {"error": "P2 parametreleri optimizer adımından sonra değişmedi"})
            state["checked"] = True

    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_train_batch_end", on_train_batch_end)


def _train(job: dict) -> dict:
    YOLO = _import_fork(job["lib_root"])
    model = YOLO(job["model"])
    if str(job["model"]).endswith(".pt"):
        _check_weights_match_code(model)
    if job.get("box_loss") == "dist_ssq":  # Dist-Tracker's box loss, swapped in at run time
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import _dist_ssq_loss

        _dist_ssq_loss.patch()
        model.add_callback("on_train_epoch_start", _dist_ssq_loss.epoch_callback)
        model.add_callback("on_val_end", _dist_ssq_loss.strip_criterion)  # keeps checkpoints standard
    if job.get("guards"):
        _install_guards(model, job)
    model.train(**job["train_args"])
    save_dir = Path(model.trainer.save_dir)
    return {"save_dir": str(save_dir), "best": str(save_dir / "weights" / "best.pt")}


def _read_first_frame(path: Path) -> list:
    """``TestLabels_FirstFrameOnly`` file (``frame,id,x,y,w,h,...``) -> rows ``[x1, y1, x2, y2, 1.0, 0.0]``."""
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            v = line.strip().split(",")
            if len(v) >= 6:
                x, y, w, h = (float(t) for t in v[2:6])
                rows.append([x, y, x + w, y + h, 1.0, 0.0])
    return rows


def _first_frame_callback(first_image: str, gt_rows: list):
    """``on_predict_postprocess_end`` callback that must run before the tracker's.

    On the sequence's first image (recognised by file name, the same order the
    loader reads: sorted glob) the detections are replaced by the given boxes
    with confidence 1. An empty file gives no boxes, so no track starts there.
    """
    import torch

    gt = torch.tensor(gt_rows, dtype=torch.float32).reshape(-1, 6)

    def callback(predictor) -> None:
        for result in predictor.results:
            if Path(result.path).name == first_image:
                result.update(boxes=gt.clone())

    return callback


def _track(job: dict) -> dict:
    YOLO = _import_fork(job["lib_root"])
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    n_frames, seconds = 0, 0.0
    for seq_dir in sorted(Path(job["frames_root"]).iterdir()):
        if not seq_dir.is_dir():
            continue
        model = YOLO(job["weights"])  # fresh tracker state (and callbacks) per sequence
        if job.get("first_frame_dir"):
            images = sorted(glob.glob(os.path.join(str(seq_dir), "*.*")))  # the loader's own order
            if images:
                gt_rows = _read_first_frame(Path(job["first_frame_dir"]) / f"{seq_dir.name}.txt")
                # registered before model.track() adds the tracker's callback -> runs first
                model.add_callback("on_predict_postprocess_end",
                                   _first_frame_callback(Path(images[0]).name, gt_rows))
        rows = []
        t0 = time.perf_counter()
        for frame_idx, result in enumerate(
            model.track(source=str(seq_dir), stream=True, verbose=False, **job["track_args"]), start=1
        ):
            boxes = result.boxes
            if boxes is None or boxes.id is None:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            ids = boxes.id.cpu().numpy().astype(int)
            conf = boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), tid, s in zip(xyxy, ids, conf):
                rows.append(
                    f"{frame_idx},{tid},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{s:.4f},-1,-1,-1"
                )
        seconds += time.perf_counter() - t0
        n_frames += len(list(seq_dir.glob("*.*")))
        (out_dir / f"{seq_dir.name}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
        print(f"[runner] {seq_dir.name}: {len(rows)} boxes", flush=True)
    return {"pred_dir": str(out_dir), "frames": n_frames, "seconds": seconds,
            "fps": n_frames / seconds if seconds else 0.0}


def _val(job: dict) -> dict:
    """``YOLO(weights).val(**val_args)``: precision, recall, mAP50, mAP50-95 on every val frame."""
    YOLO = _import_fork(job["lib_root"])
    model = YOLO(job["weights"])
    if job.get("check_weights", True):
        _check_weights_match_code(model)
    metrics = model.val(**job["val_args"])
    return {"metrics": {k: float(v) for k, v in metrics.results_dict.items()},
            "speed_ms": {k: float(v) for k, v in getattr(metrics, "speed", {}).items()}}


def _oom_text(err: BaseException) -> str:
    """Message of a CUDA out-of-memory error anywhere in the exception chain, else ''.

    The fork's TaskAlignedAssigner catches ``torch.OutOfMemoryError``, which torch 2.2.2 does not have:
    evaluating that ``except`` raises AttributeError while the real OOM error is still the ``__context__``."""
    seen: set[int] = set()
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        if "out of memory" in str(err).lower():
            return str(err)
        err = err.__cause__ or err.__context__
    return ""


def main() -> None:
    job = json.loads(Path(sys.argv[1]).read_text())
    os.chdir(job.get("cwd", os.getcwd()))
    modes = {"train": _train, "track": _track, "val": _val, "build_p2": _build_p2}
    guard_report = (job.get("guards") or {}).get("report")
    try:
        result = modes[job["mode"]](job)
    except GuardStop as stop:
        if guard_report:
            Path(guard_report).write_text(json.dumps({"reason": stop.kind, "info": stop.info}, indent=2))
        print(f"[runner] GUARD {stop.kind}: {stop.info}", flush=True)
        sys.exit(GUARD_EXIT[stop.kind])
    except Exception as err:  # CUDA out of memory (possibly hidden behind a later error, see _oom_text)
        text = _oom_text(err)
        if text:
            if guard_report:
                Path(guard_report).parent.mkdir(parents=True, exist_ok=True)
                Path(guard_report).write_text(json.dumps({"reason": "oom", "info": text[:300]}, indent=2))
            print("[runner] GUARD oom", flush=True)
            sys.exit(GUARD_EXIT["oom"])
        raise
    Path(job["result_file"]).write_text(json.dumps(result))


if __name__ == "__main__":
    main()
