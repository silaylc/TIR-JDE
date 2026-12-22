"""Smoke checks for the frozen final tracker compatibility path."""
from pathlib import Path
import numpy as np
import pytest
from tir_jde.trackers import final_selective as final


def test_exact_selective_patch(tmp_path):
    source = Path(final.__file__).resolve().parent / "sb"
    _, patched = final.build_runner(source, tmp_path)
    assert final.sha(patched / "extras.py") == final.PATCH_SHA


def test_first_frame_id_alignment():
    tracks = np.array([
        [1, 1, 10, 10, 4, 4, 1, -1, -1, -1],
        [1, 2, 20, 20, 4, 4, 1, -1, -1, -1],
        [2, 3, 30, 30, 4, 4, 1, -1, -1, -1],
    ], dtype=float)
    seeds = tracks[:2, :6].copy()
    seeds[:, 1] = [3, 1]
    out = final.align_ids(tracks, seeds)
    assert set(out[:, 1]) == {1, 3, 4}
    final.verify(out, "demo", {"demo": 2}, {"demo": seeds})


def test_empty_initialization():
    out = final.align_ids(np.empty((0, 10)), np.empty((0, 6)))
    assert out.shape == (0, 10)


def test_refuse_later_frame_labels(tmp_path):
    path = tmp_path / "seed.txt"
    path.write_text("2,1,10,10,4,4\n")
    with pytest.raises(AssertionError, match="Only first-frame"):
        final.seeds(path)
