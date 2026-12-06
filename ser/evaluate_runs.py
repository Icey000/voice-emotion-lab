"""Evaluate original runs or select and test the two winners from the v2 matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .cache import LABELS, write_json
from .experiments import CONFIGS, CREMA_CONFIGS, SEEDS
from .metrics import summarize
from .models import forward, load_model
from .train_full import evaluate_loader, load_split_tensors, load_stats, make_loader


DEFAULT_MODELS = ("scratch", "resnet18")
DEFAULT_SEEDS = SEEDS


@torch.inference_mode()
def evaluate_single_checkpoint(
    ckpt_path: Path,
    stats_sha: str,
    x_tensor: torch.Tensor,
    y_np: np.ndarray,
    batch_size: int = 32,
    measure_cpu_latency: bool = True,
):
    name, model, purpose = load_model(ckpt_path, stats_sha)
    preds = []
    for batch_x in x_tensor.split(batch_size):
        preds.append(forward(model, name, batch_x).argmax(1))
    pred_np = torch.cat(preds).numpy()
    metrics = summarize(y_np, pred_np)

    result = {
        "purpose": purpose,
        **metrics,
    }
    if measure_cpu_latency:
        first = x_tensor[:1].clone()
        for _ in range(5):
            forward(model, name, first)
        elapsed_ms = []
        for _ in range(30):
            t0 = time.perf_counter()
            forward(model, name, first)
            elapsed_ms.append(1000.0 * (time.perf_counter() - t0))
        result["cpu_forward_median_ms"] = statistics.median(elapsed_ms)
        result["cpu_forward_p95_ms"] = float(np.percentile(elapsed_ms, 95))
    return result


def aggregate_seed_metrics(per_seed: dict[str, dict]) -> dict:
    summary = {}
    for key in ("accuracy", "uar", "macro_f1"):
        vals = [m[key] for m in per_seed.values()]
        summary[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "values": vals,
        }
    summary["recall"] = {}
    for label in LABELS:
        vals = [m["recall"][label] for m in per_seed.values()]
        summary["recall"][label] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }
    if all("cpu_forward_median_ms" in m for m in per_seed.values()):
        meds = [m["cpu_forward_median_ms"] for m in per_seed.values()]
        p95s = [m["cpu_forward_p95_ms"] for m in per_seed.values()]
        summary["cpu_forward_median_ms_mean"] = float(np.mean(meds))
        summary["cpu_forward_p95_ms_mean"] = float(np.mean(p95s))
    return summary


def evaluate_suite(
    *,
    runs_dir: Path,
    data_dir: Path,
    seeds: tuple[int, ...],
    splits: tuple[str, ...],
    out_json: Path,
    bundle_dir: Path | None,
    bundle_seed: int | None,
    batch_size: int,
) -> dict:
    stats, stats_sha, stats_raw = load_stats(data_dir)

    report = {
        "stats_sha256": stats_sha,
        "protocol": stats.get("evaluation_protocol"),
        "actual_voice_verified": stats.get("actual_voice_verified"),
        "cpu_threads": torch.get_num_threads(),
        "timing": "1 cached spectrogram; 5 warmup and 30 timed CPU forwards, excludes audio/HTTP",
        "seeds": list(seeds),
        "splits": {},
        "runs": {},
    }

    best_seed_per_model = {}
    for model_name in DEFAULT_MODELS:
        report["runs"][model_name] = {}
        best_val_uar = -1.0
        for seed in seeds:
            run_dir = runs_dir / f"{model_name}_seed{seed}"
            metrics_file = run_dir / "metrics.json"
            ckpt_path = run_dir / f"{model_name}.pt"
            if not metrics_file.is_file() or not ckpt_path.is_file():
                raise FileNotFoundError(f"Incomplete run in {run_dir}: missing metrics.json or {model_name}.pt")
            train_meta = json.loads(metrics_file.read_text(encoding="utf-8"))
            if not train_meta.get("completed", False):
                raise ValueError(f"Run in {run_dir} is not marked completed (epochs_completed={train_meta.get('epochs_completed')})")
            val_uar = float(train_meta["best_validation_uar"])
            report["runs"][model_name][str(seed)] = {
                "best_epoch": train_meta["best_epoch"],
                "best_validation_uar": val_uar,
                "epochs_completed": train_meta["epochs_completed"],
                "checkpoint": str(ckpt_path),
            }
            if val_uar > best_val_uar:
                best_val_uar = val_uar
                best_seed_per_model[model_name] = seed

    for split in splits:
        x_tensor, _, y_np = load_split_tensors(data_dir, split)
        report["splits"][split] = {}
        for model_name in DEFAULT_MODELS:
            per_seed = {}
            for seed in seeds:
                ckpt_path = runs_dir / f"{model_name}_seed{seed}" / f"{model_name}.pt"
                per_seed[str(seed)] = evaluate_single_checkpoint(
                    ckpt_path,
                    stats_sha,
                    x_tensor,
                    y_np,
                    batch_size=batch_size,
                    measure_cpu_latency=(split == splits[0]),
                )
            report["splits"][split][model_name] = {
                "per_seed": per_seed,
                "aggregate": aggregate_seed_metrics(per_seed),
            }

    if bundle_dir is not None:
        bundle_dir.mkdir(parents=True, exist_ok=True)
        temp_stats = bundle_dir / "stats.json.part"
        temp_stats.write_bytes(stats_raw)
        temp_stats.replace(bundle_dir / "stats.json")
        selected = {}
        for model_name in DEFAULT_MODELS:
            chosen_seed = bundle_seed if bundle_seed is not None else best_seed_per_model[model_name]
            src_ckpt = runs_dir / f"{model_name}_seed{chosen_seed}" / f"{model_name}.pt"
            dst_ckpt = bundle_dir / f"{model_name}.pt"
            temp_ckpt = dst_ckpt.with_suffix(".pt.part")
            temp_ckpt.write_bytes(src_ckpt.read_bytes())
            temp_ckpt.replace(dst_ckpt)
            selected[model_name] = chosen_seed
        report["exported_bundle"] = {
            "dir": str(bundle_dir),
            "selected_seeds": selected,
            "selection_rule": "fixed_seed" if bundle_seed is not None else "highest_validation_uar_per_model",
        }

    write_json(out_json, report)
    return report


def mean_std(values):
    return {"mean": statistics.mean(values), "std": statistics.stdev(values)}


def collect_v2_runs(runs_dir, configs, stats_sha):
    matrix = {}
    for config in configs:
        arch, pool, finetune = CONFIGS[config]
        seeds = {}
        for seed in SEEDS:
            run = runs_dir / f"{config}_seed{seed}"
            metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            expected = {
                "schema": 2, "completed": True, "smoke": False, "config": config,
                "arch": arch, "pool": pool, "finetune": finetune, "seed": seed,
                "stats_sha256": stats_sha,
            }
            if any(metrics.get(key) != value for key, value in expected.items()):
                raise ValueError(f"{run} is not a completed full run of the expected configuration and data")
            checkpoint = run / f"{arch}.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            history = metrics["history"]
            best_epoch = metrics["best_epoch"]
            best_uar = metrics["best_validation_uar"]
            if (len(history) != metrics["epochs_completed"] or not 1 <= best_epoch <= len(history)
                    or best_uar != history[best_epoch - 1]["uar"] or not 0 <= best_uar <= 1
                    or best_uar != max(row["uar"] for row in history)):
                raise ValueError(f"{run} has inconsistent validation metrics")
            seeds[str(seed)] = {
                "checkpoint": str(checkpoint),
                "validation_uar": best_uar,
                "best_epoch": best_epoch,
                "seconds_to_best": math.fsum(row["epoch_seconds"] for row in history[:best_epoch]),
                "history": history,
            }
        matrix[config] = {
            "arch": arch, "pool": pool, "finetune": finetune, "per_seed": seeds,
            **{metric: mean_std([info[metric] for info in seeds.values()])
               for metric in ("validation_uar", "best_epoch", "seconds_to_best")},
        }
    return matrix


def round_one_baseline(path, stats_sha):
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["stats_sha256"] != stats_sha:
        raise ValueError(f"First-round report has different preprocessing statistics: {path}")
    return {
        model: {split: report["splits"][split][model]["aggregate"]["uar"] for split in ("val", "test")}
        for model in DEFAULT_MODELS
    }


def write_v2_table(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".csv.part")

    def percent(metric):
        return f"{metric['mean']:.2%} ± {metric['std']:.2%}"

    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(["配置", "模型", "池化", "训练范围", "验证 UAR（均值 ± 样本标准差）",
                        "最佳轮次（均值 ± 标准差）", "到最佳轮次的秒数（均值 ± 标准差）",
                        "测试 UAR（均值 ± 样本标准差）", "网页权重种子"])
        baseline = report.get("round_one")
        if baseline:
            scores = {split: " / ".join(f"{arch} {percent(scores[split])}" for arch, scores in baseline.items())
                      for split in ("val", "test")}
            table.writerow(["第一轮（8 轮）", "Scratch CNN / 冻结 ResNet18", "mean", "full / head",
                            scores["val"], "", "", scores["test"], ""])
        for config, data in report["configs"].items():
            timing = [f"{data[metric]['mean']:.1f} ± {data[metric]['std']:.1f}"
                      for metric in ("best_epoch", "seconds_to_best")]
            tested = report["test"].get(config)
            table.writerow([config, data["arch"], data["pool"], data["finetune"],
                            percent(data["validation_uar"]), *timing,
                            percent(tested["aggregate"]["uar"]) if tested else "",
                            tested["bundle_seed"] if tested else ""])
    temp.replace(path)


def evaluate_v2(*, runs_dir, data_dir, out_json, table, bundle_dir, baseline_path=None,
                crema=False, batch_size=32, device=torch.device("cpu")):
    stats, stats_sha, stats_raw = load_stats(data_dir)
    matrix = collect_v2_runs(runs_dir, CREMA_CONFIGS if crema else CONFIGS, stats_sha)
    report = {
        "stats_sha256": stats_sha, "protocol": stats.get("evaluation_protocol"),
        "actual_voice_verified": stats.get("actual_voice_verified"), "seeds": list(SEEDS),
        "selection_rule": "highest mean best-validation UAR across three seeds per family; "
                          "ties use matrix order; web checkpoint uses highest validation UAR, then lowest seed",
        "timing": "sum of epoch durations through the best epoch; excludes checkpoints and queueing",
        "configs": matrix, "test": {},
    }
    if baseline_path is not None:
        report["round_one"] = round_one_baseline(baseline_path, stats_sha)

    selected = {
        family: max(
            (config for config in matrix if config.startswith("S") == (family == "scratch")),
            key=lambda config: matrix[config]["validation_uar"]["mean"],
        )
        for family in ("scratch", "transfer")
    }
    report["selected"] = selected
    old_report = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
    models = []
    for config in selected.values():
        entry = matrix[config]
        seeds = entry["per_seed"]
        bundle_seed = max(seeds, key=lambda seed: seeds[seed]["validation_uar"])
        hashes = {}
        for seed, run in seeds.items():
            with Path(run["checkpoint"]).open("rb") as stream:
                hashes[seed] = hashlib.file_digest(stream, "sha256").hexdigest()
        previous = old_report.get("test", {}).get(config, {})
        if old_report.get("stats_sha256") == stats_sha and previous.get("checkpoint_sha256") == hashes:
            per_seed = previous["per_seed"]
        else:
            # Selection is finished before opening the test split. Each winning
            # seed gets one pass and all three are reported.
            test_loader = make_loader(data_dir, "test", batch_size, 0, device, entry["pool"] == "masked")
            per_seed = {}
            for seed, run in seeds.items():
                expected = {
                    "arch": entry["arch"], "pool": entry["pool"], "finetune": entry["finetune"],
                    "config": config, "seed": int(seed), "epoch": run["best_epoch"],
                    "validation_uar": run["validation_uar"],
                }
                name, model, _ = load_model(run["checkpoint"], stats_sha, expected=expected)
                per_seed[seed] = evaluate_loader(model.to(device), name, test_loader, device)
        report["test"][config] = {
            "bundle_seed": int(bundle_seed), "checkpoint_sha256": hashes, "per_seed": per_seed,
            "aggregate": aggregate_seed_metrics(per_seed),
        }
        models.append({"arch": entry["arch"], "config": config, "seed": int(bundle_seed)})

    write_json(out_json, report)
    write_v2_table(table, report)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    temp_stats = bundle_dir / "stats.json.part"
    temp_stats.write_bytes(stats_raw)
    temp_stats.replace(bundle_dir / "stats.json")
    for choice in models:
        source = matrix[choice["config"]]["per_seed"][str(choice["seed"])]["checkpoint"]
        dest = bundle_dir / f"{choice['arch']}.pt"
        temp = dest.with_suffix(".pt.part")
        shutil.copyfile(source, temp)
        temp.replace(dest)
    write_json(bundle_dir / "models.json", {"models": models})
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2", action="store_true", help="Evaluate the second-round matrix")
    parser.add_argument("--crema", action="store_true", help="Evaluate the independent S2/P2 speaker-disjoint runs")
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True, help="Unpacked feature cache")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--splits", nargs="+", choices=("val", "test"), default=["val", "test"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bundle-out", type=Path)
    parser.add_argument("--bundle-seed", type=int, default=None, help="Export a specific seed instead of best val UAR per model")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--curves", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("results/full_evaluation.json"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    torch.set_num_threads(args.threads)
    if args.v2 or args.crema:
        from .plot import plot_training_curves

        if (tuple(args.seeds) != SEEDS or args.splits != ["val", "test"] or args.bundle_seed is not None):
            raise SystemExit("V2 fixes the three seeds and validation-only selection before test")
        suffix = "crema_v2" if args.crema else "v2"
        report = evaluate_v2(
            runs_dir=args.runs_dir or Path("runs_crema_v2" if args.crema else "runs_v2"),
            data_dir=args.data_dir,
            out_json=args.out or Path(f"results/{suffix}_ablation.json"),
            table=args.table or Path(f"results/{suffix}_ablation.csv"),
            bundle_dir=args.bundle_out or Path("handoff/final_crema_v2" if args.crema else "handoff/final_v2"),
            baseline_path=None if args.crema else args.baseline,
            crema=args.crema, batch_size=args.batch_size,
        )
        curves = args.curves or Path(f"results/{suffix}_training_curves.png")
        try:
            plot_training_curves(report, curves)
        except ModuleNotFoundError as error:
            if error.name != "matplotlib":
                raise
            print("Tabular results and bundle saved. Install matplotlib and use ser.plot --training-curves to render the chart.")
        for family, config in report["selected"].items():
            print(f"{family}: {config} | val UAR {report['configs'][config]['validation_uar']['mean']:.2%} | "
                  f"test UAR {report['test'][config]['aggregate']['uar']['mean']:.2%}")
        raise SystemExit(0)
    summary = evaluate_suite(
        runs_dir=args.runs_dir or Path("runs"),
        data_dir=args.data_dir,
        seeds=tuple(args.seeds),
        splits=tuple(args.splits),
        out_json=args.out or Path("results/full_evaluation.json"),
        bundle_dir=args.bundle_out or Path("handoff/final"),
        bundle_seed=args.bundle_seed,
        batch_size=args.batch_size,
    )
    for split, models in summary["splits"].items():
        print(f"=== {split.upper()} ===")
        for model_name, data in models.items():
            agg = data["aggregate"]
            print(
                f"  {model_name}: UAR={agg['uar']['mean']:.4f}±{agg['uar']['std']:.4f}, "
                f"Acc={agg['accuracy']['mean']:.4f}±{agg['accuracy']['std']:.4f}, "
                f"MacroF1={agg['macro_f1']['mean']:.4f}±{agg['macro_f1']['std']:.4f}"
            )
