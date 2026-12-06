import csv
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ser.build_crema_cache import EMOTIONS, build_cache
from ser.cache import LABELS, write_json
from ser.evaluate_runs import evaluate_v2
from ser.experiments import CONFIGS, SEEDS
from ser.models import build_model, load_model
from ser.predictor import EmotionPredictor
from ser.train_full import load_stats
from test_train_full import make_synthetic_dataset


class V2PipelineTests(unittest.TestCase):
    def test_validation_selection_tests_only_winners_and_exports_web_bundle(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            make_synthetic_dataset(data, test_rows=5)
            _, sha, _ = load_stats(data)
            runs = root / "runs_v2"
            for config, (arch, pool, finetune) in CONFIGS.items():
                for seed in SEEDS:
                    run = runs / f"{config}_seed{seed}"
                    high = config in ("S2", "R3")
                    score = 0.4 + (seed - 42) * 0.01 if high else 0.3
                    info = {"schema": 2, "completed": True, "smoke": False, "config": config,
                            "arch": arch, "pool": pool, "finetune": finetune, "seed": seed,
                            "stats_sha256": sha}
                    write_json(run / "metrics.json", dict(
                        info, best_epoch=1, best_validation_uar=score, epochs_completed=1,
                        history=[{"epoch": 1, "uar": score, "train_probe_uar": 0.5, "epoch_seconds": 2.0}],
                    ))
                    if high:
                        torch.save(dict(info, epoch=1, validation_uar=score, purpose="test",
                                        labels=LABELS, weights=build_model(arch, pool).state_dict()),
                                   run / f"{arch}.pt")
                    else:
                        (run / f"{arch}.pt").write_text("only winning checkpoints can be opened", encoding="utf-8")
            args = dict(runs_dir=runs, data_dir=data, out_json=root / "report.json",
                        table=root / "table.csv", bundle_dir=root / "bundle", batch_size=5)
            with patch("ser.evaluate_runs.load_model", wraps=load_model) as load:
                report = evaluate_v2(**args)
                self.assertEqual(load.call_count, 6)
                evaluate_v2(**args)
                self.assertEqual(load.call_count, 6)
            self.assertEqual(report["selected"], {"scratch": "S2", "transfer": "R3"})
            self.assertEqual(report["test"]["S2"]["bundle_seed"], 44)
            self.assertAlmostEqual(report["configs"]["S2"]["validation_uar"]["mean"], 0.41)
            predictor = EmotionPredictor(args["bundle_dir"])
            time = np.arange(4000) / 16000
            result = predictor.predict_wav(0.5 * np.sin(2 * np.pi * 440 * time), 16000)
            self.assertEqual(set(result["predictions"]), {"scratch", "resnet18"})

    def test_crema_build_drops_fear_and_preserves_speaker_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio_dir = root / "AudioWAV"
            audio_dir.mkdir()
            manifest = root / "split.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["split", "actor_id", "filename", "emotion", "label_id"])
                for actor, split in enumerate(("train", "val", "test"), 1001):
                    for index, (code, emotion) in enumerate(EMOTIONS.items()):
                        filename = f"{actor}_DFA_{code}_XX.wav"
                        writer.writerow([split, actor, filename, emotion, LABELS.index(emotion)])
                        time = np.arange(4200 + 160 * index) / 16000
                        signal = (15000 * np.sin(2 * np.pi * (220 + 100 * index) * time)).astype("<i2")
                        with wave.open(str(audio_dir / filename), "wb") as wav:
                            wav.setparams((1, 2, 16000, len(signal), "NONE", "not compressed"))
                            wav.writeframes(signal.tobytes())
                writer.writerow(["test", 1003, "1003_DFA_FEA_XX.wav", "Fear", -1])
            output = root / "cache"
            reference = Path(__file__).resolve().parents[1] / "handoff/final/stats.json"
            if not reference.is_file():
                make_synthetic_dataset(root / "ref_data", train_rows=2, val_rows=2, test_rows=2)
                reference = root / "ref_data" / "stats.json"
            stats = build_cache(audio_dir, manifest, reference, output)
            self.assertEqual(stats["speakers"], {"train": 1, "val": 1, "test": 1})
            self.assertEqual(stats["fit_split"], "train")
            for split in ("train/epoch_01", "train/epoch_08", "val", "test"):
                features = np.load(output / split / "X.npy")
                valid = np.load(output / split / "valid_mask.npy")
                self.assertEqual(int(np.count_nonzero(np.where(valid[:, None, None, :], 0, features))), 0)
                self.assertEqual(sorted(np.load(output / split / "y.npy").tolist()), list(range(5)))
            self.assertEqual(json.loads((output / "stats.json").read_text())["clips_per_split"],
                             {"train": 5, "val": 5, "test": 5})
