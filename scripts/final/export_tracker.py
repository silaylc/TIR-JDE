"""Export the V4 tracker source used at runtime for inspection."""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tir_jde.trackers.final_selective import PATCH_SHA, build_runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the generated tracker")
    dest = parser.parse_args().output.resolve()
    if dest.exists():
        parser.error(f"Choose a new directory: {dest}")
    with TemporaryDirectory() as tmp:
        _, tracker = build_runner(ROOT / "tir_jde/trackers/sb", Path(tmp))
        digest = hashlib.sha256((tracker / "extras.py").read_bytes()).hexdigest()
        if digest != PATCH_SHA:
            raise RuntimeError("Selective association implementation changed")
        for path in tracker.glob("*.py"):
            compile(path.read_bytes(), str(path), "exec")
        shutil.copytree(tracker, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    print(f"V4 selective tracker exported to {dest}")


if __name__ == "__main__":
    main()
