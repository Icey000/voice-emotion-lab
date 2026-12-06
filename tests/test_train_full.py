"""Unit tests for full training, preemption resume, and multi-seed evaluation."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import ser.train_full as train_full_mod
from ser.cache import LABELS, SHAPE
from ser.evaluate_runs import evaluate_suite
from ser.models import build_model, forward, load_backbone, load_model, masked_input, temporal_pool


def make_synthetic_dataset(root: Path, train_rows: int = 10, val_rows: int = 10, test_rows: int = 10) -> None:
    rng = np.random.default_rng(1234)
    stats = {
        "evaluation_protocol": "credited_cast_disjoint_proxy",
        "actual_voice_verified": False,
        "labels": LABELS,
        "config": {
            "sample_rate": 16000,
            "min_samples": 4000,
            "max_samples": 48000,
            "window": "symmetric_hann",
            "win_length": 400,
            "hop_length": 160,
            "n_fft": 1024,
            "n_mels": 64,
            "mel_scale": "HTK",
            "fmin": 0,
            "fmax": 8000,
            "mel_norm": "peak_one",
            "floor_power": 1e-12,
            "center": False,
            "crop": "center",
            "partial_frame": "discard",
            "pad": "zero_after_zscore",
            "std_floor_db": 1e-6,
            "input_shape": list(SHAPE),
            "dtype": "float32",
        },
        "mean_db": [0.0] * 64,
        "std_db": [1.0] * 64,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "stats.json").write_bytes(json.dumps(stats).encode("utf-8"))

    def write_split(split: str, n: int):
        d = root / split
        d.mkdir(parents=True, exist_ok=True)
        x = rng.standard_normal((n, *SHAPE), dtype=np.float32)
        y = np.arange(n, dtype=np.int64) % len(LABELS)
        np.save(d / "X.npy", x)
        np.save(d / "y.npy", y)
        np.save(d / "valid_mask.npy", np.ones((n, SHAPE[-1]), dtype=np.bool_))

    for epoch in range(1, 9):
        write_split(f"train/epoch_{epoch:02d}", train_rows)
    write_split("val", val_rows)
    write_split("test", test_rows)


class TrainFullTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def tiny_model(name, pool="mean"):
        model = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Dropout(0.3), nn.Linear(16, 5))
        model.pool_mode = pool
        return model

    def test_epoch_cycle(self):
        self.assertEqual(train_full_mod.epoch_split(8), "train/epoch_08")
        self.assertEqual(train_full_mod.epoch_split(9), "train/epoch_01")
        self.assertEqual(train_full_mod.epoch_split(40), "train/epoch_08")

    def test_masked_forward_is_invariant_to_right_padding(self):
        x = torch.randn(1, 1, 64, 59)
        valid = torch.arange(59).unsqueeze(0) < 51
        padded_x = nn.functional.pad(x, (0, 343))
        padded_mask = nn.functional.pad(valid, (0, 343), value=False)
        with torch.inference_mode():
            for name in ("scratch", "scratch_wide", "resnet18", "cnn14"):
                with self.subTest(model=name):
                    model = build_model(name, "masked").eval()
                    torch.testing.assert_close(forward(model, name, x, valid),
                                               forward(model, name, padded_x, padded_mask),
                                               rtol=0, atol=0)

    def test_mask_keeps_partial_window_and_excludes_invalid_max(self):
        x = torch.zeros(1, 1, 64, 35)
        mask = torch.zeros(1, 35, dtype=torch.bool)
        mask[0, 34] = True
        _, reduced = masked_input(x, mask, 16)
        self.assertEqual(reduced.nonzero().tolist(), [[0, 2]])
        features = torch.tensor([[[[2., 99., 6.], [4., 99., 8.]]]])
        mask = torch.tensor([[True, False, True]])
        self.assertEqual(temporal_pool(features, mask).item(), 5.)
        self.assertEqual(temporal_pool(features, mask, include_max=True).item(), 12.)

    def test_cnn14_backbone_load(self):
        model = build_model("cnn14")
        weights = dict(model.state_dict())
        weights["conv_block1.conv1.weight"] = torch.ones_like(weights["conv_block1.conv1.weight"])
        weights["fc1.bias"] = torch.ones_like(weights["fc1.bias"])
        weights["fc_audioset.weight"] = torch.zeros(527, 2048)
        weights["fc_audioset.bias"] = torch.zeros(527)
        weights["logmel_extractor.melW"] = torch.zeros(257, 64)
        initial_head = model.fc_audioset.weight.detach().clone()
        load_backbone(model, "cnn14", weights)
        torch.testing.assert_close(model.conv_block1.conv1.weight, weights["conv_block1.conv1.weight"])
        torch.testing.assert_close(model.fc1.bias, weights["fc1.bias"])
        torch.testing.assert_close(model.fc_audioset.weight, initial_head)

    def test_train_and_resume_match_uninterrupted(self):
        with (tempfile.TemporaryDirectory() as tmp,
              patch("ser.train_full.build_model", self.tiny_model),
              patch("ser.models.build_model", self.tiny_model)):
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            make_synthetic_dataset(data_dir)

            full_dir = tmp_path / "runs_full" / "scratch_seed42"
            args = dict(name="scratch", seed=42, data_dir=data_dir, batch_size=4,
                        purpose="test_run", device_arg="cpu", epochs=4)
            best_full = train_full_mod.train_full(out_dir=full_dir, **args)
            full_metrics = json.loads((full_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertTrue(full_metrics["completed"])
            self.assertEqual(full_metrics["epochs_completed"], 4)

            resumed_dir = tmp_path / "runs_resumed" / "scratch_seed42"
            original = train_full_mod.train_epoch
            calls = 0

            def interrupted(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise InterruptedError("preempted")
                return original(*args, **kwargs)

            with patch.object(train_full_mod, "train_epoch", side_effect=interrupted):
                with self.assertRaises(InterruptedError):
                    train_full_mod.train_full(out_dir=resumed_dir, **args)

            mid_metrics = json.loads((resumed_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(mid_metrics["epochs_completed"], 2)

            best_resumed = train_full_mod.train_full(out_dir=resumed_dir, **args)
            resumed_metrics = json.loads((resumed_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertTrue(resumed_metrics["completed"])
            self.assertEqual(resumed_metrics["best_epoch"], full_metrics["best_epoch"])
            self.assertAlmostEqual(
                resumed_metrics["best_validation_uar"],
                full_metrics["best_validation_uar"],
                places=12,
            )

            stats_sha = full_metrics["stats_sha256"]
            loaded_name, loaded_model, purpose = load_model(best_resumed, stats_sha)
            self.assertEqual(loaded_name, "scratch")
            self.assertEqual(purpose, "test_run")
            with torch.inference_mode():
                out = loaded_model(torch.zeros((1, *SHAPE), dtype=torch.float32))
            self.assertEqual(tuple(out.shape), (1, len(LABELS)))

            for a, b in ((best_full, best_resumed), (full_dir / "checkpoint_last.pt", resumed_dir / "checkpoint_last.pt")):
                ckpt_a = torch.load(a, map_location="cpu", weights_only=True)
                ckpt_b = torch.load(b, map_location="cpu", weights_only=True)
                key = "weights" if "weights" in ckpt_a else "model_state"
                torch.testing.assert_close(ckpt_a[key], ckpt_b[key], rtol=0, atol=0)
            self.assertEqual(ckpt_a["scheduler_state"], ckpt_b["scheduler_state"])
            self.assertTrue(torch.equal(ckpt_a["rng"]["generator"], ckpt_b["rng"]["generator"]))

    def test_evaluate_suite_handles_completed_runs(self):
        with (tempfile.TemporaryDirectory() as tmp,
              patch("ser.train_full.build_model", self.tiny_model),
              patch("ser.models.build_model", self.tiny_model)):
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            make_synthetic_dataset(data_dir)
            runs_dir = tmp_path / "runs"

            for model_name in ("scratch",):
                for seed in (42, 43):
                    train_full_mod.train_full(
                        name=model_name,
                        seed=seed,
                        data_dir=data_dir,
                        out_dir=runs_dir / f"{model_name}_seed{seed}",
                        pretrained_path=tmp_path / "unused.pth",
                        batch_size=4,
                        lr=None,
                        num_workers=0,
                        purpose="test_run",
                        resume=False,
                        device_arg="cpu",
                        epochs=1,
                    )

            with self.assertRaises(FileNotFoundError):
                evaluate_suite(
                    runs_dir=runs_dir,
                    data_dir=data_dir,
                    seeds=(42, 43),
                    splits=("val", "test"),
                    out_json=tmp_path / "eval.json",
                    bundle_dir=tmp_path / "bundle",
                    bundle_seed=None,
                    batch_size=4,
                )


if __name__ == "__main__":
    unittest.main()
