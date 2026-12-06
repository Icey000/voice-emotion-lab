import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .audio import LogMel, to_mono_float
from .cache import LABELS, SHAPE
from .models import STRIDES, forward, load_model


class EmotionPredictor:
    def __init__(self, bundle):
        path = Path(bundle)
        raw = (path / "stats.json").read_bytes()
        stats = json.loads(raw)
        if stats["labels"] != LABELS:
            raise ValueError("Unexpected label order")
        self.features = LogMel(stats)
        self.models = {}
        self.purposes = {}
        manifest = path / "models.json"
        arches = [entry["arch"] for entry in json.loads(manifest.read_text(encoding="utf-8"))["models"]] \
            if manifest.is_file() else ["scratch", "resnet18"]
        if len(arches) != 2 or len(set(arches)) != 2 or any(arch not in STRIDES for arch in arches):
            raise ValueError("Bundle must declare two distinct, supported architectures")
        stats_sha = hashlib.sha256(raw).hexdigest()
        for expected in arches:
            name, model, purpose = load_model(path / f"{expected}.pt", stats_sha)
            if name != expected:
                raise ValueError("Unexpected model in bundle")
            self.models[name] = model
            self.purposes[name] = purpose

    @torch.inference_mode()
    def predict_features(self, features, valid_frames=None):
        x = np.asarray(features, dtype=np.float32)
        if x.shape != SHAPE or not np.isfinite(x).all():
            raise ValueError("Expected one finite [1,64,298] feature tensor")
        batch = torch.from_numpy(x.copy()).unsqueeze(0)
        if valid_frames is not None and not 1 <= valid_frames <= SHAPE[-1]:
            raise ValueError("Invalid count of valid mel frames")
        mask = None if valid_frames is None else torch.arange(SHAPE[-1])[None, :] < valid_frames
        results = {}
        for name, model in self.models.items():
            logits = forward(model, name, batch, mask)
            if logits.shape != (1, 5) or not torch.isfinite(logits).all():
                raise ValueError("Invalid classifier output")
            prob = logits[0].softmax(0).tolist()
            results[name] = {"label": LABELS[int(np.argmax(prob))],
                             "probabilities": dict(zip(LABELS, prob)), "purpose": self.purposes[name]}
        return results

    def predict_wav(self, audio, sample_rate):
        mono = to_mono_float(audio)
        features, mel_db = self.features(mono, sample_rate)
        if np.max(mel_db) <= 10 * np.log10(self.features.cfg["floor_power"]) + 1e-4:
            raise ValueError("No audible signal in the selected window")
        return {"predictions": self.predict_features(features, mel_db.shape[-1]), "labels": LABELS,
                "mel_db": mel_db, "hop_seconds": 0.01, "window_seconds": 0.025}
