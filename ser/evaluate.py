"""Evaluate one pair of offline weights on the same full cache split."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .cache import DEFAULT_ZIP, Cache, write_json
from .metrics import summarize
from .models import forward
from .predictor import EmotionPredictor


@torch.inference_mode()
def evaluate(cache, bundle, split):
    predictor = EmotionPredictor(bundle)
    if hashlib.sha256((bundle / "stats.json").read_bytes()).hexdigest() != cache.stats_sha:
        raise ValueError("Evaluation cache differs from checkpoint cache")
    if split == "test" and "local_cpu_preview" in predictor.purposes.values():
        raise ValueError("Use the full validation split to evaluate the preview weights; reserve test for the frozen final models")
    truth = cache.array(split, "y.npy")
    predictions = {name: [] for name in predictor.models}
    first = None
    for start, array in cache.batches(split, size=16):
        x = torch.from_numpy(array)
        if start == 0:
            first = x[:1].clone()
        for name, model in predictor.models.items():
            predictions[name].extend(forward(model, name, x).argmax(1).tolist())
    results = {}
    for name, model in predictor.models.items():
        for _ in range(5):
            forward(model, name, first)
        elapsed = []
        for _ in range(30):
            tick = time.perf_counter()
            forward(model, name, first)
            elapsed.append(1000 * (time.perf_counter() - tick))
        results[name] = {**summarize(truth, predictions[name]), "purpose": predictor.purposes[name],
                         "cpu_forward_median_ms": statistics.median(elapsed),
                         "cpu_forward_p95_ms": float(np.percentile(elapsed, 95))}
    return {"split": split, "stats_sha256": cache.stats_sha, "protocol": cache.stats["evaluation_protocol"],
            "actual_voice_verified": cache.stats["actual_voice_verified"], "cpu_threads": torch.get_num_threads(),
            "timing": "1 cached spectrogram; 5 warmup and 30 timed forwards, excludes audio/HTTP",
            "models": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--bundle", type=Path, default=Path("handoff/preview"))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with Cache(args.zip) as cache:
        result = evaluate(cache, args.bundle, args.split)
        write_json(args.out, result)
        print(json.dumps({k: {m: v[m] for m in ("uar", "accuracy", "macro_f1")} for k,v in result["models"].items()}))
