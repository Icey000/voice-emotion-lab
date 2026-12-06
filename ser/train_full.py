"""Train one seed using the eight cached training splits, with epoch-boundary resume."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .cache import LABELS, SHAPE, write_json
from .experiments import CONFIGS
from .metrics import summarize
from .models import STRIDES, build_model, classification_head, forward, load_backbone, load_model


CACHE_EPOCHS = 8
DEFAULT_PURPOSE = "albator_full_train"
PRETRAINED = {
    "resnet18": ("resnet18-f37072fd.pth", "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"),
    # Zenodo record 3987831, verified against its published MD5 362fc5ff18f1d6ad2f6d464b45893f2c.
    "cnn14": ("Cnn14_16k_mAP=0.438.pth", "e2ee543a27919542c2ea03eabaa70b24dcd4e6c8e05621de6b67a94e4c5058e6"),
}


def epoch_split(epoch):
    return f"train/epoch_{(epoch - 1) % CACHE_EPOCHS + 1:02d}"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def atomic_torch_save(obj, dest):
    temp = dest.with_suffix(dest.suffix + ".part")
    torch.save(obj, temp)
    temp.replace(dest)


def load_stats(data_dir):
    raw = (data_dir / "stats.json").read_bytes()
    stats = json.loads(raw)
    if stats.get("labels") != LABELS or tuple(stats.get("config", {}).get("input_shape", ())) != SHAPE:
        raise ValueError("Unexpected class order or feature dimensions in stats.json")
    return stats, hashlib.sha256(raw).hexdigest(), raw


def load_split_tensors(data_dir, split, limit=None, with_mask=False):
    directory = data_dir / split
    features = np.load(directory / "X.npy", mmap_mode="c", allow_pickle=False)
    labels = np.load(directory / "y.npy", allow_pickle=False)
    if features.ndim != 4 or features.shape[1:] != SHAPE:
        raise ValueError(f"Unexpected X shape in {split}: {features.shape}, expected (*, {SHAPE})")
    if labels.shape != (len(features),) or labels.dtype.kind not in "iu" or not len(labels):
        raise ValueError(f"Invalid labels in {split}/y.npy")
    if (labels < 0).any() or (labels >= len(LABELS)).any():
        raise ValueError(f"Labels out of range in {split}/y.npy")
    x = torch.from_numpy(np.asarray(features[:limit], dtype=np.float32))
    y = torch.from_numpy(np.asarray(labels[:limit], dtype=np.int64))
    if not with_mask:
        return x, y, y.numpy()
    mask = np.load(directory / "valid_mask.npy", allow_pickle=False)
    if mask.dtype != np.bool_ or mask.shape != (len(features), SHAPE[-1]):
        raise ValueError(f"Invalid valid_mask.npy in {split}: {mask.shape}, {mask.dtype}")
    mask = mask[:limit]
    if not mask.any(axis=1).all():
        raise ValueError(f"An example in {split} has no valid frames")
    return x, y, y.numpy(), torch.from_numpy(mask)


def make_loader(data_dir, split, batch_size, workers, device, masked, *, limit=None, generator=None):
    x, y, _, *mask = load_split_tensors(data_dir, split, limit, with_mask=masked)
    return DataLoader(TensorDataset(x, y, *mask), batch_size=batch_size,
                      shuffle=generator is not None, generator=generator, num_workers=workers,
                      pin_memory=device.type == "cuda")


def batch_logits(model, name, batch, device):
    x, y, *mask = (tensor.to(device, non_blocking=True) for tensor in batch)
    return forward(model, name, x, *mask), y


@torch.inference_mode()
def evaluate_loader(model, name, loader, device):
    model.eval()
    preds, labels = [], []
    loss_sum = torch.zeros((), device=device)
    for batch in loader:
        logits, y = batch_logits(model, name, batch, device)
        loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum")
        preds.append(logits.argmax(1).cpu())
        labels.append(batch[1])
    loss = loss_sum.item() / len(loader.dataset)
    if not math.isfinite(loss):
        raise ValueError("Non-finite evaluation loss")
    return {"loss": loss, **summarize(torch.cat(labels).numpy(), torch.cat(preds).numpy())}


def verify_pretrained(name, path=None):
    filename, expected = PRETRAINED[name]
    path = path if path is not None else Path(".local-cache") / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing pretrained weights: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Unexpected SHA-256 for pretrained weights: {path}")
    return path


def init_model(name, pool, finetune, device, pretrained_path, *, initialize_backbone=True):
    model = build_model(name, pool)
    if name in PRETRAINED and initialize_backbone:
        path = verify_pretrained(name, pretrained_path)
        if name == "cnn14":
            # The official checkpoint also contains a NumPy sampler state.
            numpy_core = getattr(np, "_core", None) or np.core
            reconstruct = (numpy_core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct")
            dtypes = [type(np.dtype(kind)) for kind in ("float32", "float64", "int32", "int64", "uint32", "bool")]
            with torch.serialization.safe_globals([reconstruct, np.ndarray, np.dtype, *dtypes]):
                weights = torch.load(path, map_location="cpu", weights_only=True)["model"]
        else:
            weights = torch.load(path, map_location="cpu", weights_only=True)
        load_backbone(model, name, weights)
    if finetune == "head":
        model.requires_grad_(False)
        classification_head(model, name).requires_grad_(True)
    return model.to(device)


def build_optimizer(model, name, finetune, lr, weight_decay):
    head = list(classification_head(model, name).parameters())
    if name not in PRETRAINED:
        params = [p for p in model.parameters() if p.requires_grad]
    elif finetune == "head":
        params = head
    else:
        head_ids = {id(p) for p in head}
        backbone = [p for p in model.parameters() if id(p) not in head_ids]
        params = [{"params": head}, {"params": backbone, "lr": lr * 0.1}]
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def build_scheduler(optimizer, steps, epochs):
    def multiplier(update):
        if update < steps:
            return (update + 1) / steps
        cosine_steps = max(1, steps * (epochs - 1) - 1)
        progress = min(1.0, (update - steps) / cosine_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def rng_state(device, generator):
    kind, keys, position, has_gaussian, gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (kind, keys.tolist(), position, has_gaussian, gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "generator": generator.get_state(),
    }


def restore_rng(state, device, generator):
    random.setstate(state["python"])
    kind, keys, position, has_gaussian, gaussian = state["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), position, has_gaussian, gaussian))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    generator.set_state(state["generator"])


def train_epoch(model, name, finetune, loader, device, optimizer, scheduler, use_bf16):
    model.train(finetune == "full")
    classification_head(model, name).train()
    loss_sum = torch.zeros((), device=device)
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, y = batch_logits(model, name, batch, device)
            loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        scheduler.step()
        loss_sum += loss.detach() * len(y)
    loss = loss_sum.item() / len(loader.dataset)
    if not math.isfinite(loss):
        raise ValueError("Non-finite training loss")
    return loss


def train_full(
    *, name, seed, data_dir, out_dir, pretrained_path=None, batch_size=None, lr=None,
    num_workers=0, purpose=DEFAULT_PURPOSE, resume=True, device_arg="auto", epochs=40,
    patience=10, weight_decay=1e-4, pool="mean", finetune=None, smoke=False, config=None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_arg == "auto" else torch.device(device_arg)
    finetune = finetune or ("head" if name == "resnet18" else "full")
    if config is not None and CONFIGS[config] != (name, pool, finetune):
        raise ValueError(f"Parameters do not match {config}")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    batch_size = batch_size if batch_size is not None else (16 if name == "cnn14" else 32)
    lr = lr if lr is not None else 0.001
    if min(batch_size, epochs, patience, lr) <= 0 or weight_decay < 0 or num_workers < 0:
        raise ValueError("Batch size, epochs, patience and LR must be positive; weight decay and workers must be nonnegative")
    epochs = 1 if smoke else epochs
    limit = 128 if smoke else None
    _, stats_sha, stats_raw = load_stats(data_dir)
    masked = pool == "masked"
    # The cache contains balanced epochs of equal length. Verify every split before training.
    required = ("X.npy", "y.npy", "valid_mask.npy") if masked else ("X.npy", "y.npy")
    expected_rows = None
    for epoch in range(1, min(epochs, CACHE_EPOCHS) + 1):
        directory = data_dir / epoch_split(epoch)
        for filename in required:
            if not (directory / filename).is_file():
                raise FileNotFoundError(directory / filename)
        rows = len(np.load(directory / "y.npy", mmap_mode="r", allow_pickle=False)[:limit])
        if not rows or (expected_rows is not None and rows != expected_rows):
            raise ValueError("Training epochs must be nonempty and contain the same number of rows")
        expected_rows = rows

    identity = {
        "schema": 2, "model": name, "arch": name, "config": config, "seed": seed,
        "pool": pool, "finetune": finetune, "epochs_total": epochs, "patience": patience,
        "lr": lr, "weight_decay": weight_decay, "batch_size": batch_size, "smoke": smoke,
        "num_workers": num_workers, "purpose": purpose, "stats_sha256": stats_sha,
        "device": device.type, "train_rows": expected_rows, "bf16": use_bf16,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_dest = out_dir / "stats.json"
    best_path = out_dir / f"{name}.pt"
    ckpt_path = out_dir / "checkpoint_last.pt"
    metrics_path = out_dir / "metrics.json"
    state = None
    if ckpt_path.is_file():
        if not resume or smoke:
            raise ValueError(f"Output directory already contains a training checkpoint: {out_dir}")
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if state.get("identity") != identity:
            raise ValueError(f"Resume checkpoint does not match this run: {ckpt_path}")
    elif best_path.is_file() or metrics_path.is_file():
        if smoke and resume and metrics_path.is_file() and best_path.is_file():
            saved = json.loads(metrics_path.read_text(encoding="utf-8"))
            if saved.get("completed") and all(saved.get(key) == value for key, value in identity.items()):
                return best_path
        raise ValueError(f"Output directory already contains results without a matching checkpoint: {out_dir}")
    temp_stats = stats_dest.with_suffix(".json.part")
    temp_stats.write_bytes(stats_raw)
    temp_stats.replace(stats_dest)

    history = [] if state is None else state["history"]
    best_epoch = 0 if state is None else state["best_epoch"]
    best_uar = -1.0 if state is None else state["best_validation_uar"]
    if state is not None:
        pending = out_dir / f".best_epoch_{best_epoch:02d}.pt"
        if pending.is_file():
            pending.replace(best_path)
        if len(history) == epochs or len(history) - best_epoch >= patience:
            if metrics_path.is_file() and best_path.is_file():
                saved = json.loads(metrics_path.read_text(encoding="utf-8"))
                if saved.get("completed"):
                    return best_path

    set_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = init_model(name, pool, finetune, device, pretrained_path, initialize_backbone=state is None)
    optimizer = build_optimizer(model, name, finetune, lr, weight_decay)
    scheduler = build_scheduler(optimizer, math.ceil(expected_rows / batch_size), epochs)
    if state is not None:
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        restore_rng(state["rng"], device, generator)
        del state
        print(f"[{name} seed={seed}] Resuming after epoch {len(history)}", flush=True)

    val = make_loader(data_dir, "val", batch_size, num_workers, device, masked, limit=limit)
    probe = make_loader(data_dir, epoch_split(1), batch_size, num_workers, device, masked, limit=limit or 1000)

    def save_metrics(completed):
        write_json(metrics_path, {
            **identity, "torch": str(torch.__version__),
            "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "history": history, "epochs_completed": len(history), "completed": completed,
            "best_epoch": best_epoch, "best_validation_uar": best_uar,
        })

    for epoch in range(len(history) + 1, epochs + 1):
        if epoch - 1 - best_epoch >= patience:
            break
        started = time.perf_counter()
        split = epoch_split(epoch)
        train = make_loader(data_dir, split, batch_size, num_workers, device, masked,
                            limit=limit, generator=generator)
        lr_at_start = optimizer.param_groups[0]["lr"]
        train_loss = train_epoch(model, name, finetune, train, device, optimizer, scheduler, use_bf16)
        train_probe = evaluate_loader(model, name, probe, device)
        validation = evaluate_loader(model, name, val, device)
        elapsed = time.perf_counter() - started
        history.append({
            "epoch": epoch, "train_split": split, "train_samples": len(train.dataset),
            "train_loss": train_loss, "train_probe_loss": train_probe["loss"],
            "train_probe_uar": train_probe["uar"], "train_probe_samples": train_probe["samples"],
            "validation_loss": validation["loss"], "epoch_seconds": elapsed, "lr_at_start": lr_at_start,
            **{key: value for key, value in validation.items() if key != "loss"},
        })
        del train

        improved = validation["uar"] > best_uar
        if improved:
            best_uar, best_epoch = validation["uar"], epoch
            pending = out_dir / f".best_epoch_{best_epoch:02d}.pt"
            atomic_torch_save({
                **identity, "weights": model.state_dict(), "labels": LABELS,
                "epoch": epoch, "validation_uar": best_uar,
            }, pending)
        # Commit last before publishing best. A preempted process can finish the
        # promotion on resume using the epoch recorded in the committed state.
        if not smoke:
            atomic_torch_save({
                "identity": identity, "history": history, "best_epoch": best_epoch,
                "best_validation_uar": best_uar, "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                "rng": rng_state(device, generator),
            }, ckpt_path)
        if improved:
            pending.replace(best_path)
        save_metrics(completed=False)
        print(f"[{config or name} seed={seed}] epoch {epoch}/{epochs} | "
              f"train loss={train_loss:.4f}, probe UAR={train_probe['uar']:.4f} | "
              f"val loss={validation['loss']:.4f}, UAR={validation['uar']:.4f}, "
              f"acc={validation['accuracy']:.4f}, F1={validation['macro_f1']:.4f} | "
              f"best={best_uar:.4f} (epoch {best_epoch}) | {elapsed:.1f}s", flush=True)

    del optimizer, scheduler, model
    loaded_name, loaded_model, loaded_purpose = load_model(best_path, stats_sha)
    if loaded_name != name or loaded_purpose != purpose or loaded_model.pool_mode != pool:
        raise ValueError("Reloaded checkpoint metadata mismatch")
    restored = evaluate_loader(loaded_model.to(device), name, val, device)
    if restored["uar"] != best_uar:
        raise ValueError(f"Best checkpoint validation UAR did not reproduce: {restored['uar']} vs {best_uar}")
    save_metrics(completed=True)
    print(f"[{config or name} seed={seed}] Finished. Best epoch={best_epoch}, val UAR={best_uar:.4f}", flush=True)
    return best_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--model", choices=STRIDES)
    selector.add_argument("--config", choices=CONFIGS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--purpose", default=DEFAULT_PURPOSE)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pool", choices=("mean", "masked"))
    parser.add_argument("--finetune", choices=("head", "full"))
    parser.add_argument("--smoke", action="store_true", help="Train one epoch on at most 128 rows per split")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.config:
        if args.pool or args.finetune:
            parser.error("--pool and --finetune are fixed by --config")
        args.model, args.pool, args.finetune = CONFIGS[args.config]
    return args


if __name__ == "__main__":
    args = vars(parse_args())
    torch.set_num_threads(args.pop("threads"))
    args["name"] = args.pop("model")
    args["device_arg"] = args.pop("device")
    args["pretrained_path"] = args.pop("pretrained")
    args["pool"] = args["pool"] or "mean"
    train_full(**args)
