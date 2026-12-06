"""Build five-class speaker-disjoint CREMA-D features from the fixed actor manifest."""

import argparse
import csv
import hashlib
import io
import json
import tempfile
import wave
from pathlib import Path

import numpy as np

from .audio import LogMel, read_pcm16_wav
from .cache import LABELS, SHAPE, write_json
from .train_full import CACHE_EPOCHS, epoch_split, load_stats


EMOTIONS = {"HAP": "Happy", "NEU": "Neutral", "SAD": "Sad", "DIS": "Disgust", "ANG": "Anger"}
SOURCE_URL = "https://github.com/CheyneyComputerScience/CREMA-D"
SOURCE_COMMIT = "1658cd342dff90010aa843eaeebd53610a08b1dc"


def read_manifest(raw):
    splits = {split: [] for split in ("train", "val", "test")}
    speakers = {}
    seen = set()
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        split, actor, filename = (row[key] for key in ("split", "actor_id", "filename"))
        parts = filename.split("_")
        if len(parts) != 4 or Path(filename).name != filename or parts[0] != actor or not actor.isdecimal():
            raise ValueError(f"Invalid CREMA-D manifest entry: {filename}")
        if parts[2] == "FEA":
            continue
        emotion = EMOTIONS[parts[2]]
        label = LABELS.index(emotion)
        if (split not in splits or filename in seen or speakers.setdefault(actor, split) != split
                or row["emotion"] != emotion or int(row["label_id"]) != label):
            raise ValueError(f"Invalid label, duplicate clip or split leakage: {row}")
        seen.add(filename)
        splits[split].append((filename, actor, label))
    for split, rows in splits.items():
        if {label for _, _, label in rows} != set(range(len(LABELS))):
            raise ValueError(f"Split {split} must contain all five emotions")
    return splits


def read_clip(audio_dir, filename, processor):
    try:
        audio, rate = read_pcm16_wav(audio_dir / filename)
        return processor.spectrogram(audio, rate)
    except (OSError, EOFError, ValueError, wave.Error) as error:
        raise ValueError(f"Cannot process {filename}. Check the AudioWAV files and Git LFS download.") from error


def balanced_draws(labels, rng):
    count, remainder = divmod(len(labels), len(LABELS))
    quotas = np.full(len(LABELS), count)
    quotas[rng.permutation(len(LABELS))[:remainder]] += 1
    draws = []
    for label, quota in enumerate(quotas):
        available = np.flatnonzero(labels == label)
        repetitions, extra = divmod(quota, len(available))
        draws.extend(np.tile(available, repetitions))
        draws.extend(rng.choice(available, extra, replace=False))
    return rng.permutation(draws)


def apply_specaugment(features, valid_frames, rng, schedule):
    if rng.random() >= schedule["probability"]:
        return
    frequency_width = rng.integers(1 + schedule["frequency_max"])
    time_cap = min(schedule["time_max"], int(valid_frames * schedule["time_fraction_max"]))
    time_width = rng.integers(1 + time_cap)
    frequency_start = rng.integers(1 + features.shape[-2] - frequency_width)
    time_start = rng.integers(1 + valid_frames - time_width)
    features[:, frequency_start:frequency_start + frequency_width, :valid_frames] = 0
    features[:, :, time_start:time_start + time_width] = 0


def write_split(path, rows, features, lengths, draws, rng=None, schedule=None):
    path.mkdir(parents=True)
    x = np.lib.format.open_memmap(path / "X.npy", mode="w+", dtype=np.float32, shape=(len(draws), *SHAPE))
    selected_lengths = lengths[draws]
    np.save(path / "valid_mask.npy", np.arange(SHAPE[-1]) < selected_lengths[:, None])
    np.save(path / "y.npy", np.asarray([rows[index][2] for index in draws], dtype=np.int64))
    with (path / "index.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row", "filename", "actor_id", "emotion", "label_id", "valid_frames", "source_row"])
        for i, index in enumerate(draws):
            filename, actor, label = rows[index]
            x[i] = features[index]
            if rng is not None:
                apply_specaugment(x[i], selected_lengths[i], rng, schedule)
            writer.writerow([i, filename, actor, LABELS[label], label, selected_lengths[i], index])
    x.flush()


def build_cache(audio_dir, manifest, reference, output):
    raw = manifest.read_bytes()
    splits = read_manifest(raw)
    if output.exists():
        raise FileExistsError(output)
    reference_stats = json.loads(reference.read_text(encoding="utf-8"))
    stats = {
        "labels": LABELS, "config": reference_stats["config"],
        "mean_db": [0.0] * SHAPE[-2], "std_db": [1.0] * SHAPE[-2],
        "source": SOURCE_URL, "source_commit": SOURCE_COMMIT,
        "evaluation_protocol": "crema_d_actor_disjoint",
        "actual_voice_verified": True, "fit_split": "train",
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "speakers": {split: len({actor for _, actor, _ in rows}) for split, rows in splits.items()},
        "clips_per_split": {split: len(rows) for split, rows in splits.items()},
    }
    keys = ("sampler_seed", "augmentation_seed", "probability", "frequency_max", "time_max", "time_fraction_max")
    schedule = {key: reference_stats["training_schedule"][key] for key in keys}
    stats["training_schedule"] = {**schedule, "method": "balanced_epoch_mild_specaugment", "epochs": CACHE_EPOCHS}
    processor = LogMel(stats)

    # Fit the normalizer from training audio before decoding validation or test.
    # Keep raw training spectrograms so each waveform is decoded only once.
    train_mels = []
    total = np.zeros(SHAPE[-2])
    squares = np.zeros_like(total)
    frames = 0
    for filename, _, _ in splits["train"]:
        mel = read_clip(audio_dir, filename, processor)
        train_mels.append(mel)
        total += mel.sum(axis=1)
        squares += np.square(mel).sum(axis=1)
        frames += mel.shape[-1]
    mean = total / frames
    stats["mean_db"] = mean.tolist()
    stats["std_db"] = np.sqrt(np.maximum(0, squares / frames - np.square(mean))).tolist()
    stats["fit_valid_frames"] = frames
    processor = LogMel(stats)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".crema-build-") as temp:
        stage = Path(temp) / output.name
        for split, rows in splits.items():
            features = np.empty((len(rows), *SHAPE), dtype=np.float32)
            lengths = np.empty(len(rows), dtype=np.int64)
            for i, (filename, _, _) in enumerate(rows):
                mel = train_mels[i] if split == "train" else read_clip(audio_dir, filename, processor)
                features[i] = processor.normalize(mel)
                lengths[i] = mel.shape[-1]
            if split == "train":
                train_mels.clear()
                labels = np.asarray([label for _, _, label in rows])
                sampler = np.random.default_rng(schedule["sampler_seed"])
                augmenter = np.random.default_rng(schedule["augmentation_seed"])
                for epoch in range(1, CACHE_EPOCHS + 1):
                    write_split(stage / epoch_split(epoch), rows, features, lengths,
                                balanced_draws(labels, sampler), augmenter, schedule)
            else:
                write_split(stage / split, rows, features, lengths, np.arange(len(rows)))
            print(f"{split}: {len(rows)} WAVs, {stats['speakers'][split]} actors", flush=True)
        write_json(stage / "stats.json", stats)
        load_stats(stage)
        stage.rename(output)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, required=True, help="CREMA-D's AudioWAV directory")
    parser.add_argument("--manifest", type=Path, default=Path("results/crema_d_split.csv"))
    parser.add_argument("--reference-stats", type=Path, default=Path("handoff/final/stats.json"))
    parser.add_argument("--output", type=Path, default=Path(".local-cache/cache_crema_d_five"))
    args = parser.parse_args()
    build_cache(args.audio_dir, args.manifest, args.reference_stats, args.output)
