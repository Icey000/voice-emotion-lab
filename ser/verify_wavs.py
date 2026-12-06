"""Compare original WAVs with clean training or validation features in the delivered ZIP."""

import argparse
import hashlib
import wave
from pathlib import Path

import numpy as np

from .audio import LogMel, read_pcm16_wav
from .cache import DEFAULT_ZIP, Cache, write_json


def verify(cache, directory):
    paths = {p.name: p for p in directory.glob("*.wav")}
    if not paths:
        raise ValueError(f"No WAV files in {directory}")
    processor = LogMel(cache.stats)
    receipts = []
    for split in ("val", "train/epoch_01"):
        targets = {int(r["row"]): r for r in cache.index(split) if r["filename"] in paths
                   and not int(r.get("freq_width", 0)) and not int(r.get("time_width", 0))}
        if not targets:
            continue
        for start, batch in cache.batches(split):
            for idx in range(start, start + len(batch)):
                if idx not in targets:
                    continue
                r = targets[idx]
                src = paths[r["filename"]]
                if any(entry["filename"] == src.name for entry in receipts):
                    continue
                with wave.open(str(src), "rb") as stream:
                    pcm_sha = hashlib.sha256(stream.readframes(stream.getnframes())).hexdigest()
                if pcm_sha != r["sha256_pcm"]:
                    raise ValueError("PCM identity mismatch: " + src.name)
                audio, rate = read_pcm16_wav(src)
                features, db = processor(audio, rate)
                error = float(np.abs(features - batch[idx - start]).max())
                if error > 1e-5 or db.shape[1] != int(r["valid_frames"]):
                    raise ValueError(f"Feature mismatch for {src.name}: {error}")
                receipts.append({"filename": src.name, "split": split, "row": idx, "pcm_sha256": pcm_sha,
                                 "max_abs_error": error, "valid_frames": db.shape[1],
                                 "crop_start_samples": int(r["crop_start_samples"])})
    missing = set(paths) - {r["filename"] for r in receipts}
    if missing:
        raise ValueError(f"No matching clean validation/epoch_01 row for {sorted(missing)}")
    return {"stats_sha256": cache.stats_sha, "sample_count": len(receipts),
            "max_abs_error": max(r["max_abs_error"] for r in receipts), "samples": receipts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav_dir", type=Path)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--out", type=Path, default=Path("results/wav_parity.json"))
    args = parser.parse_args()
    with Cache(args.zip) as cache:
        write_json(args.out, verify(cache, args.wav_dir))
