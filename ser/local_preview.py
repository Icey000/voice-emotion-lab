"""Reproduce the two small CPU integration checkpoints locally, using only training and validation rows."""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .cache import Cache, DEFAULT_ZIP, LABELS, write_json
from .metrics import summarize
from .models import build_model, forward, load_model


PRETRAINED_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
PREVIEW = "local_cpu_preview"
ROWS_PER_EPOCH = 64


def validation_subset(cache):
    y = cache.array("val", "y.npy")
    rng = np.random.default_rng(20261205)
    selected = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == k), 20, replace=False) for k in range(5)]))
    blocks = []
    for start, batch in cache.batches("val"):
        ids = selected[(selected >= start) & (selected < start + len(batch))]
        if len(ids):
            blocks.append(torch.from_numpy(batch[ids - start]))
    return torch.cat(blocks), y[selected], selected


def run_preview(cache, name, pretrained, output, validation):
    torch.manual_seed(42)
    model = build_model(name)
    if name == "resnet18":
        raw = pretrained.read_bytes()
        if hashlib.sha256(raw).hexdigest() != PRETRAINED_SHA:
            raise ValueError("Unexpected ImageNet weight digest")
        weights = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        weights.pop("fc.weight")
        weights.pop("fc.bias")
        missing, extra = model.load_state_dict(weights, strict=False)
        if set(missing) != {"fc.weight", "fc.bias"} or extra:
            raise ValueError("Unexpected pretrained backbone")
        model.requires_grad_(False)
        model.fc.requires_grad_(True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=0.001 if name == "resnet18" else 0.0003)
    val_x, val_y, val_ids = validation
    history = []
    best = -1
    output.mkdir(parents=True, exist_ok=True)
    dest = output / f"{name}.pt"
    for epoch in range(1, 9):
        split = f"train/epoch_{epoch:02d}"
        labels = torch.from_numpy(cache.array(split, "y.npy")).long()
        if name == "resnet18":
            model.eval()
            model.fc.train()
        else:
            model.train()
        for start, batch in cache.batches(split, size=16, limit=ROWS_PER_EPOCH):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(forward(model, name, torch.from_numpy(batch)),
                                               labels[start:start + len(batch)])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            preds = torch.cat([forward(model, name, x).argmax(1) for x in val_x.split(16)]).numpy()
        result = summarize(val_y, preds)
        history.append({"epoch": epoch, **result})
        if result["uar"] > best:
            best = result["uar"]
            state = {"model": name, "weights": model.state_dict(), "labels": LABELS,
                     "stats_sha256": cache.stats_sha, "epoch": epoch, "validation_uar": best,
                     "purpose": PREVIEW, "seed": 42}
            temp = dest.with_suffix(".pt.part")
            torch.save(state, temp)
            temp.replace(dest)
        print(f"{name} epoch {epoch}/8, preview validation UAR {result['uar']:.3f}", flush=True)
    loaded_name, loaded, _ = load_model(dest, cache.stats_sha)
    with torch.inference_mode():
        restored = torch.cat([forward(loaded, loaded_name, x).argmax(1) for x in val_x.split(16)]).numpy()
    if summarize(val_y, restored)["uar"] != best:
        raise ValueError("Best checkpoint did not reproduce its validation result")
    write_json(output / f"{name}.json", {"purpose": PREVIEW, "seed": 42, "rows_per_epoch": ROWS_PER_EPOCH,
               "validation_rows": val_ids.tolist(), "history": history, "device": "cpu",
               "torch": str(torch.__version__), "best_validation_uar": best})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--pretrained", type=Path, default=Path(".local-cache/resnet18-f37072fd.pth"))
    parser.add_argument("--out", type=Path, default=Path("handoff/preview"))
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with Cache(args.zip) as cache:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "stats.json").write_bytes(cache.zip.read(cache.root + "/stats.json"))
        validation = validation_subset(cache)
        for name in ("scratch", "resnet18"):
            run_preview(cache, name, args.pretrained, args.out, validation)
