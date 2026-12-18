"""Optional tracker parts for Strong Baseline's BoT-SORT, installed by ``runner.py``. All off by default.

Turned on with the environment variable ``EXTRAS`` (comma separated):

- ``cmcgate``: sparse optical flow camera compensation is skipped for a frame (identity) when the RANSAC
  inlier ratio is below ``CMC_MIN_INLIER`` (default 0.35) or no transform was found.
- ``akf``: NSA Kalman (StrongSORT): the measurement noise of an update is scaled by ``(1 - c)``, with the
  detection score ``c`` clipped to ``[0, AKF_CMAX]`` (default 0.9), so confident detections pull harder.
  The noise is never made larger than BoT-SORT's own.
- ``oru``: observation-centric re-update (OC-SORT). When a lost track is found again after a gap of g > 1
  tracker steps, its Kalman state is restored to the last observation and re-run through g steps of
  virtual observations interpolated linearly between the last and the new observation. The stored
  state is moved by the camera compensation like the live state.
- ``r``: reliability-weighted fusion ``(1 - r) * position + r * appearance`` per detection, replacing
  BoT-SORT's ``min``. ``r = min(R_MAX, sqrt(q_area * q_score))``,
  ``q_area = min(1, log(1 + A) / log(1 + R_A90))``,
  ``q_score = clip((s - P10) / (P90 - P10 + 1e-6), 0, 1)`` where P10 / P90 are taken online over the
  high-score detection scores of the sequence seen *before* this frame (frame 1, the GT prior, is not
  counted); with fewer than ``R_WARMUP`` (default 50) scores seen, ``q_score = 0.5``.
  Needs ``--emb_dir``; ``R_A90`` is required; ``R_MAX`` defaults to 0.7. Not with ``FUSE_W``.
- ``rmem``: the appearance memory moves by ``(1 - alpha) * r / R_MAX`` instead of ``(1 - alpha)``, so a
  low-reliability detection changes the track's vector less. Needs ``r``.

Every part counts its calls in ``STATS`` so a run shows which parts actually ran.
"""
from __future__ import annotations

import inspect
import os
import textwrap

import numpy as np


def _flags() -> set[str]:
    return {x for x in os.environ.get("EXTRAS", "").split(",") if x}


def install(MB, KFM, GMCM, STATS: dict, update_fn):
    """Installs the requested parts. Returns the (possibly rewritten) ``BoTSORT.update`` function."""
    on = _flags()
    unknown = on - {"cmcgate", "akf", "oru", "r", "rmem"}
    if unknown:
        raise ValueError(f"unknown EXTRAS: {sorted(unknown)}")
    for k in ("cmcgate_calls", "cmcgate_skipped", "akf_updates", "oru_reupdates", "r_calls", "rmem_updates"):
        STATS.setdefault(k, 0)
    if not on:
        return update_fn
    STrack = MB.STrack

    # ---------------------------------------------------------------- CMC gate
    if "cmcgate" in on:
        cmin = float(os.environ.get("CMC_MIN_INLIER", "0.35"))

        def _cmc_gate(H, inliers):
            STATS["cmcgate_calls"] += 1
            if H is None or inliers is None or len(inliers) == 0 or float(np.mean(inliers)) < cmin:
                STATS["cmcgate_skipped"] += 1
                return np.eye(2, 3)
            return H

        GMCM._cmc_gate = _cmc_gate
        src = textwrap.dedent(inspect.getsource(GMCM.GMC.applySparseOptFlow))
        line = "H, inliesrs = cv2.estimateAffinePartial2D(prevPoints, currPoints, cv2.RANSAC)"
        if src.count(line) != 1:
            raise RuntimeError("cmcgate: estimate line not found in applySparseOptFlow")
        indent = src.split(line)[0].rsplit("\n", 1)[1]
        src = src.replace(line, line + "\n" + indent + "H = _cmc_gate(H, inliesrs)")
        ns = {}
        exec(compile(src, GMCM.__file__, "exec"), GMCM.__dict__, ns)
        GMCM.GMC.applySparseOptFlow = ns["applySparseOptFlow"]

    # ---------------------------------------------------------------- shared: current detection
    CUR = {"conf": None, "r": None}
    _upd0, _react0 = STrack.update, STrack.re_activate

    # ---------------------------------------------------------------- AKF (NSA Kalman)
    if "akf" in on:
        cmax = float(os.environ.get("AKF_CMAX", "0.9"))
        _kf_update0 = KFM.KalmanFilter.update

        def _kf_update(self, mean, covariance, measurement):
            c = CUR["conf"]
            if c is None:
                return _kf_update0(self, mean, covariance, measurement)
            STATS["akf_updates"] += 1
            base = KFM.KF_SCALE["R"]
            KFM.KF_SCALE["R"] = base * float(np.sqrt(1.0 - min(max(float(c), 0.0), cmax)))
            try:
                return _kf_update0(self, mean, covariance, measurement)
            finally:
                KFM.KF_SCALE["R"] = base

        KFM.KalmanFilter.update = _kf_update

    # ---------------------------------------------------------------- ORU (OC-SORT)
    oru = "oru" in on

    def _save(track):
        track._oru_mean = track.mean.copy()
        track._oru_cov = track.covariance.copy()
        track._oru_obs = track.tlwh_to_xywh(track._last_tlwh).astype(float)
        track._oru_step = track.frame_id

    if oru:
        _act0 = STrack.activate

        def _activate(self, kalman_filter, frame_id):
            _act0(self, kalman_filter, frame_id)
            self._last_tlwh = self._tlwh.copy()
            _save(self)

        STrack.activate = _activate

        _gmc0 = STrack.multi_gmc

        def _multi_gmc(stracks, H=np.eye(2, 3)):
            _gmc0(stracks, H)
            R, t = H[:2, :2], H[:2, 2]
            R8 = np.kron(np.eye(4), R)
            R4 = np.kron(np.eye(2), R)
            for st in stracks:
                if getattr(st, "_oru_mean", None) is None:
                    continue
                st._oru_mean = R8 @ st._oru_mean
                st._oru_mean[:2] += t
                st._oru_cov = R8 @ st._oru_cov @ R8.T
                st._oru_obs = R4 @ st._oru_obs
                st._oru_obs[:2] += t

        STrack.multi_gmc = staticmethod(_multi_gmc)

    # ---------------------------------------------------------------- update / re_activate wrappers
    def _update(self, new_track, frame_id):
        CUR["conf"], CUR["r"] = new_track.score, getattr(new_track, "_r", None)
        try:
            _upd0(self, new_track, frame_id)
        finally:
            CUR["conf"] = CUR["r"] = None
        if oru:
            self._last_tlwh = np.asarray(new_track.tlwh, float).copy()
            _save(self)

    def _re_activate(self, new_track, frame_id, new_id=False):
        CUR["conf"], CUR["r"] = new_track.score, getattr(new_track, "_r", None)
        try:
            g = frame_id - getattr(self, "_oru_step", frame_id)
            if oru and g > 1 and getattr(self, "_oru_mean", None) is not None:
                STATS["oru_reupdates"] += 1
                z1 = self.tlwh_to_xywh(new_track.tlwh).astype(float)
                z0 = self._oru_obs
                mean, cov = self._oru_mean.copy(), self._oru_cov.copy()
                for k in range(1, g):
                    mean, cov = self.kalman_filter.predict(mean, cov)
                    mean, cov = self.kalman_filter.update(mean, cov, z0 + (z1 - z0) * k / g)
                mean, cov = self.kalman_filter.predict(mean, cov)
                # the original re_activate then runs its own update with the new observation on this state
                self.mean, self.covariance = mean, cov
            _react0(self, new_track, frame_id, new_id)
        finally:
            CUR["conf"] = CUR["r"] = None
        if oru:
            self._last_tlwh = np.asarray(new_track.tlwh, float).copy()
            _save(self)

    STrack.update = _update
    STrack.re_activate = _re_activate

    # ---------------------------------------------------------------- appearance memory weighted by r
    if "rmem" in on:
        if "r" not in on:
            raise ValueError("rmem needs r")
        _feat0 = STrack.update_features

        def _update_features(self, feat):
            r = CUR["r"]
            if r is None or self.smooth_feat is None:
                return _feat0(self, feat)
            STATS["rmem_updates"] += 1
            w = (1.0 - self.alpha) * float(r) / _RMAX[0]
            feat = feat / np.linalg.norm(feat)
            self.curr_feat = feat
            self.smooth_feat = (1.0 - w) * self.smooth_feat + w * feat
            self.features.append(feat)
            self.smooth_feat /= np.linalg.norm(self.smooth_feat)

        STrack.update_features = _update_features

    # ---------------------------------------------------------------- r fusion
    _RMAX = [float(os.environ.get("R_MAX", "0.7"))]
    if "r" in on:
        if os.environ.get("FUSE_W"):
            raise ValueError("r and FUSE_W cannot be used together")
        if not os.environ.get("R_A90"):
            raise ValueError("r needs R_A90 (90th percentile of training box areas)")
        a90 = float(os.environ["R_A90"])
        warm = int(os.environ.get("R_WARMUP", "50"))
        rmax = _RMAX[0]

        def _fuse_r(tracker, pos, emb, detections):
            STATS["r_calls"] += 1
            hist = tracker.__dict__.setdefault("_r_hist", [])
            s = np.array([d.score for d in detections], float)
            if len(detections):
                area = np.array([max(d.tlwh[2] * d.tlwh[3], 0.0) for d in detections], float)
                q_area = np.minimum(1.0, np.log1p(area) / np.log1p(a90))
                if len(hist) >= warm:
                    p10, p90 = np.percentile(hist, [10, 90])
                    q_score = np.clip((s - p10) / (p90 - p10 + 1e-6), 0.0, 1.0)
                else:
                    q_score = np.full(len(s), 0.5)
                r = np.minimum(rmax, np.sqrt(q_area * q_score))
                for d, ri in zip(detections, r):
                    d._r = float(ri)
            else:
                r = np.zeros(0)
            if tracker.frame_id > 1:
                hist.extend(s.tolist())
            if pos.size == 0:
                return pos
            return (1.0 - r[None, :]) * pos + r[None, :] * emb

        MB._fuse_r = _fuse_r
        src = textwrap.dedent(inspect.getsource(update_fn))
        line = "dists = np.minimum(ious_dists, emb_dists)"
        if src.count(line) != 1:
            raise RuntimeError("r: fusion line not found in BoTSORT.update")
        ns = {}
        exec(compile(src.replace(line, "dists = _fuse_r(self, ious_dists, emb_dists, detections)"),
                     MB.__file__, "exec"), MB.__dict__, ns)
        update_fn = ns["update"]
    return update_fn
