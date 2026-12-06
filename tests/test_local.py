import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from ser.audio import LogMel
from ser.cache import LABELS
from ser.metrics import summarize
from ser.predictor import EmotionPredictor


BUNDLE = Path(__file__).resolve().parents[1] / "handoff" / "preview"


@unittest.skipUnless(BUNDLE.is_dir(), "Requires local handoff/preview bundle")
class LocalIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.engine = EmotionPredictor(BUNDLE)
        cls.logmel = LogMel(json.loads((BUNDLE / "stats.json").read_text()))

    def test_timing_padding_and_crop(self):
        t = np.arange(60000)
        x = .4 * np.sin(.05*t)
        features, db = self.logmel(x[:4000], 16000)
        self.assertEqual(db.shape, (64, 23))
        self.assertEqual(np.count_nonzero(features[:, :, 23:]), 0)
        expected, _ = self.logmel(x[6000:54000], 16000)
        full, _ = self.logmel(x, 16000)
        np.testing.assert_array_equal(full, expected)

    def test_web_sample_rates(self):
        for rate in (44100, 48000):
            x = np.arange(rate)/rate
            y = .2 * np.sin(2*np.pi*440*x)
            a, db = self.logmel(np.column_stack([y,y]), rate)
            self.assertEqual(db.shape, (64,98))
            self.assertTrue(np.isfinite(a).all())

    def test_invalid_audio(self):
        for x in (np.zeros(16000), np.ones(3999)*.1, np.array([np.nan]*4000)):
            with self.assertRaises(ValueError):
                self.engine.predict_wav(x, 16000)

    def test_five_class_probabilities(self):
        for result in self.engine.predict_features(np.zeros((1,64,298))).values():
            self.assertEqual(list(result["probabilities"]), LABELS)
            self.assertAlmostEqual(sum(result["probabilities"].values()), 1., places=5)

    def test_metrics_and_orientation(self):
        m = summarize([0,0,1,2,3,4], [1,1,1,1,3,4])
        self.assertAlmostEqual(m["accuracy"], .5)
        self.assertAlmostEqual(m["uar"], .6)
        self.assertAlmostEqual(m["macro_f1"], (.4+1+1)/5)
        self.assertEqual(m["confusion_true_by_predicted"][0][1], 2)

    def test_weights_use_matching_stats(self):
        cf = torch.load(BUNDLE / "resnet18.pt", map_location="cpu", weights_only=True)
        self.assertEqual(cf["stats_sha256"], hashlib.sha256((BUNDLE/"stats.json").read_bytes()).hexdigest())
        self.assertEqual(cf["purpose"], "local_cpu_preview")

    def test_both_legacy_bundles_load(self):
        final_dir = BUNDLE.with_name("final")
        if not final_dir.is_dir():
            self.skipTest("Requires local handoff/final bundle")
        final = EmotionPredictor(final_dir)
        for predictor in (self.engine, final):
            self.assertEqual(list(predictor.models), ["scratch", "resnet18"])
            self.assertTrue(all(model.pool_mode == "mean" for model in predictor.models.values()))


if __name__ == "__main__":
    unittest.main()
