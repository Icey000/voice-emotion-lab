import math
import wave

import numpy as np


def read_pcm16_wav(path):
    with wave.open(str(path), "rb") as f:
        if f.getsampwidth() != 2 or f.getcomptype() != "NONE":
            raise ValueError("Expected an uncompressed PCM16 WAV")
        samples = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
        return samples.reshape(-1, f.getnchannels()), f.getframerate()


def to_mono_float(audio):
    x = np.asarray(audio)
    if x.ndim not in (1, 2) or not x.size or (x.ndim == 2 and not 1 <= x.shape[1] <= 8):
        raise ValueError("Expected samples or samples × channels")
    if x.dtype.kind == "i":
        x = x.astype(np.float64) / (2 ** (8 * x.dtype.itemsize - 1))
    elif x.dtype.kind == "u" and x.dtype.itemsize == 1:
        x = (x.astype(np.float64) - 128) / 128
    elif x.dtype.kind == "f":
        x = x.astype(np.float64)
    else:
        raise ValueError("Unsupported audio sample type")
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 1.001:
        raise ValueError("Floating-point samples must be finite and normalized to [-1, 1]")
    return x if x.ndim == 1 else x.mean(axis=1)


def resample(x, source_rate, target_rate):
    if source_rate == target_rate:
        return x
    # Windowed sinc interpolation with an anti-aliasing low-pass on downsampling.
    cutoff = min(1., target_rate / source_rate) * 0.96
    radius = math.ceil(16 / cutoff)
    offsets = np.arange(-radius, radius + 1)
    out = np.empty(round(len(x) * target_rate / source_rate))
    for i in range(0, len(out), 2048):
        times = np.arange(i, min(i + 2048, len(out))) * source_rate / target_rate
        indices = times.astype(int)[:, None] + offsets
        delta = times[:, None] - indices
        window = np.where(abs(delta) < radius, .5 + .5 * np.cos(np.pi * delta / radius), 0.)
        kernel = cutoff * np.sinc(cutoff * delta) * window
        kernel /= kernel.sum(axis=1, keepdims=True)
        out[i:i+len(times)] = (x[np.clip(indices, 0, len(x)-1)] * kernel).sum(axis=1)
    return out


class LogMel:
    def __init__(self, stats):
        config = stats["config"]
        supported = {"sample_rate": 16000, "win_length": 400, "hop_length": 160,
                     "n_fft": 1024, "n_mels": 64, "window": "symmetric_hann", "center": False,
                     "mel_scale": "HTK", "mel_norm": "peak_one", "crop": "center",
                     "partial_frame": "discard", "pad": "zero_after_zscore"}
        if any(config[key] != value for key, value in supported.items()):
            raise ValueError("Unexpected feature configuration")
        self.cfg = config
        self.mean = np.asarray(stats["mean_db"])[:, None]
        self.std = np.maximum(np.asarray(stats["std_db"])[:, None], config["std_floor_db"])
        self.window = np.hanning(config["win_length"])
        fft_freq = np.fft.rfftfreq(config["n_fft"], 1/config["sample_rate"])
        mel_limits = 2595 * np.log10(1 + np.array([config["fmin"], config["fmax"]]) / 700)
        edges = 700 * (10**(np.linspace(*mel_limits, config["n_mels"]+2)/2595) - 1)
        rising = (fft_freq - edges[:-2,None]) / (edges[1:-1,None] - edges[:-2,None])
        falling = (edges[2:,None] - fft_freq) / (edges[2:,None] - edges[1:-1,None])
        self.filters = np.maximum(0, np.minimum(rising, falling))

    def spectrogram(self, audio, sample_rate):
        if not isinstance(sample_rate, (int, np.integer)) or not 8000 <= sample_rate <= 192000:
            raise ValueError("Expected a sampling rate between 8 and 192 kHz")
        cfg = self.cfg
        x = resample(to_mono_float(audio), sample_rate, cfg["sample_rate"])
        if len(x) < cfg["min_samples"]:
            raise ValueError("Record at least 0.25 seconds")
        start = max(0, (len(x) - cfg["max_samples"]) // 2)
        x = x[start:start+cfg["max_samples"]]
        frames = np.lib.stride_tricks.sliding_window_view(x, len(self.window))[::cfg["hop_length"]]
        spectrum = np.fft.rfft(frames * self.window, n=cfg["n_fft"])
        power = abs(spectrum)**2 * (2 / (cfg["n_fft"] * np.dot(self.window, self.window)))
        return 10 * np.log10(np.maximum(self.filters @ power.T, cfg["floor_power"]))

    def normalize(self, mel_db):
        features = np.zeros(self.cfg["input_shape"], dtype=np.float32)
        features[0, :, :mel_db.shape[-1]] = (mel_db - self.mean) / self.std
        return features

    def __call__(self, audio, sample_rate):
        mel_db = self.spectrogram(audio, sample_rate)
        return self.normalize(mel_db), mel_db.astype(np.float32)
