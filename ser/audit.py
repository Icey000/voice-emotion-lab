"""Verify the supplied arrays, hashes, indices and split evidence locally."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from .cache import DEFAULT_ZIP, LABELS, Cache, write_json


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def audit(cache):
    stats = cache.stats
    require(stats["fit_split"] == "train", "Unexpected normalization fit split")
    schedule = stats["training_schedule"]
    checksums = {e["directory"]: e["files_sha256"] for e in schedule["epoch_details"]}
    for split in ("val", "test"):
        checksums[split] = {key.split("/")[1]: digest for key, digest in
                            schedule["source_files_sha256"].items() if key.startswith(split + "/")}
    sets = {s: {k: set() for k in ("filename", "sha256_pcm", "show")} for s in ("train", "val", "test")}
    summary = {}
    for split, digests in checksums.items():
        require(set(digests) == {"X.npy", "y.npy", "valid_mask.npy", "index.csv"}, split)
        for name, digest in digests.items():
            require(cache.sha256(split, name) == digest, f"Bad SHA256: {split}/{name}")
        rows = cache.index(split)
        labels = cache.array(split, "y.npy")
        masks = cache.array(split, "valid_mask.npy")
        count = len(rows)
        require(labels.shape == (count,) and labels.dtype.kind in "iu", split + " labels")
        require(masks.shape == (count, 298) and masks.dtype == bool, split + " masks")
        group = split.split("/")[0]
        for i, row in enumerate(rows):
            require(int(row["row"]) == i and int(row["label_id"]) == labels[i]
                    and 0 <= labels[i] < 5 and row["emotion"] == LABELS[labels[i]], split + " label/index")
            n = int(row["valid_frames"])
            require(0 < n <= 298 and masks[i, :n].all() and not masks[i, n:].any(), split + " padding mask")
            for k in ("filename", "sha256_pcm"):
                sets[group][k].add(row[k])
            sets[group]["show"].add(row["filename"].split("_", 1)[1].rsplit("_", 2)[0])
        seen = 0
        for start, batch in cache.batches(split):
            require(np.isfinite(batch).all(), split + " nonfinite features")
            padded = ~masks[start:start+len(batch), None, None, :]
            require(not np.any((batch != 0) & padded), split + " nonzero padded frames")
            seen += len(batch)
        require(seen == count, split + " row count")
        counts = np.bincount(labels, minlength=5).tolist()
        if group == "train":
            require(max(counts) - min(counts) <= 1, split + " unbalanced")
        summary[split] = {"rows": count, "class_counts": counts}
        print(f"{split}: {count} rows verified", flush=True)
    overlaps = {f"{a}/{b}": {k: len(v & sets[b][k]) for k, v in sets[a].items()}
                for a, b in combinations(sets, 2)}
    require(not any(n for pair in overlaps.values() for n in pair.values()), "Cross-split overlap")
    return {"stats_sha256": cache.stats_sha, "label_order": LABELS, "splits": summary,
            "unique_per_split": {s: {k: len(v) for k,v in data.items()} for s,data in sets.items()},
            "pairwise_overlaps": overlaps, "matched_file_hashes": sum(map(len, checksums.values())),
            "features_checked": ["finite float32", "zero padding", "valid prefix mask", "row labels"],
            "fit_split_declared": stats["fit_split"], "evaluation_protocol": stats["evaluation_protocol"],
            "actual_voice_verified": stats["actual_voice_verified"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--out", type=Path, default=Path("results/cache_audit.json"))
    args = parser.parse_args()
    with Cache(args.zip) as cache:
        write_json(args.out, audit(cache))
