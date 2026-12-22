"""Restore the exact YOLOv12l-P2 Stage 2 benchmark checkpoint, without PyTorch."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

WEIGHTS = Path(__file__).resolve().parents[2] / "weights"
DEST = WEIGHTS / "yolov12l_p2_stage2.pt"
DIGEST = "3847e2d7ff1cc8fab582e20c2cd8bdf55079c467416fbaef6cc70623060c5d2f"


def restore():
    if DEST.exists():
        if sha256(DEST.read_bytes()).hexdigest() != DIGEST:
            raise FileExistsError(f"Different file already exists at {DEST}")
        return DEST
    digest = sha256()
    tmp = None
    try:
        with NamedTemporaryFile(dir=WEIGHTS, delete=False) as stream:
            tmp = Path(stream.name)
            for i in range(1, 7):
                part = WEIGHTS / "stage2" / f"{DEST.name}.part{i:02d}"
                data = part.read_bytes()
                digest.update(data)
                stream.write(data)
        if digest.hexdigest() != DIGEST:
            raise ValueError("Checkpoint checksum mismatch. Download all six parts again.")
        tmp.replace(DEST)
        return DEST
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    print(restore())
