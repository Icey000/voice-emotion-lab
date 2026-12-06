import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np


LABELS = ["Happy", "Neutral", "Sad", "Disgust", "Anger"]
SHAPE = (1, 64, 298)
DEFAULT_ZIP = Path.home() / "Downloads" / "cache_five_class_v2_balanced_epochs.zip"


class Cache:
    """Read the delivered ZIP in place, keeping at most one feature batch in memory."""

    def __init__(self, path=DEFAULT_ZIP):
        self.path = Path(path)

    def __enter__(self):
        self.zip = zipfile.ZipFile(self.path)
        try:
            (stats_path,) = [p for p in self.zip.namelist() if p.endswith("/stats.json")]
            self.root = stats_path.rsplit("/", 1)[0]
            raw = self.zip.read(stats_path)
            self.stats = json.loads(raw)
            self.stats_sha = hashlib.sha256(raw).hexdigest()
            if self.stats["labels"] != LABELS or tuple(self.stats["config"]["input_shape"]) != SHAPE:
                raise ValueError("Unexpected class order or feature dimensions")
        except Exception:
            self.zip.close()
            raise
        return self

    def __exit__(self, *exc):
        self.zip.close()

    def read(self, split, name):
        return self.zip.read(f"{self.root}/{split}/{name}")

    def array(self, split, name):
        return np.load(io.BytesIO(self.read(split, name)), allow_pickle=False)

    def index(self, split):
        return list(csv.DictReader(io.StringIO(self.read(split, "index.csv").decode("utf-8-sig"))))

    def batches(self, split, size=32, limit=None):
        with self.zip.open(f"{self.root}/{split}/X.npy") as f:
            if np.lib.format.read_magic(f) != (1, 0):
                raise ValueError("Unexpected NPY format")
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(f)
            if fortran_order or shape[1:] != SHAPE or dtype != np.dtype("<f4"):
                raise ValueError("Unexpected feature array layout")
            rows = shape[0] if limit is None else min(limit, shape[0])
            stride = int(np.prod(SHAPE)) * dtype.itemsize
            for start in range(0, rows, size):
                count = min(size, rows - start)
                block = f.read(count * stride)
                if len(block) != count * stride:
                    raise ValueError("Truncated feature array")
                yield start, np.frombuffer(block, dtype=dtype).reshape(count, *SHAPE).copy()

    def sha256(self, split, name):
        h = hashlib.sha256()
        with self.zip.open(f"{self.root}/{split}/{name}") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()


def write_json(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + ".part")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(p)
