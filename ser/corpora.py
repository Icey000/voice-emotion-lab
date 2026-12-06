"""Verify the official transcript index and freeze a separate actor-disjoint CREMA-D manifest."""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from .cache import DEFAULT_ZIP, LABELS, Cache, write_json


M3ED_REV = "5d33b00ea82dd05383bab520e65225edfd0c5743"
CREMA_REV = "1658cd342dff90010aa843eaeebd53610a08b1dc"
ANNOTATIONS = f"https://raw.githubusercontent.com/AIM3-RUC/RUCM3ED/{M3ED_REV}/annotation.json"
CREMA_INDEX = f"https://api.github.com/repos/CheyneyComputerScience/CREMA-D/git/trees/{CREMA_REV}?recursive=1"


def provenance(cache, annotations):
    official = {f"{entry['Speaker']}_{name}.wav": entry["EmoAnnotation"]["final_main_emo"]
                for show in annotations.values() for dialog in show.values()
                for name, entry in dialog["Dialog"].items()}
    splits = {}
    for split in ("train", "val", "test"):
        folders = [e["directory"] for e in cache.stats["training_schedule"]["epoch_details"]] if split == "train" else [split]
        labels = {row["filename"]: row["emotion"] for folder in folders for row in cache.index(folder)}
        splits[split] = {"unique_files": len(labels), "official_filename_matches": sum(k in official for k in labels),
                         "official_main_emotion_matches": sum(official.get(k) == v for k,v in labels.items())}
    return {"annotation": ANNOTATIONS, "splits": splits, "speaker_field": "dialogue-local role, not a global voice ID",
            "wav_reference": "https://huggingface.co/datasets/UnFaZeD07/M3ED/tree/436b297a555fe88ff1d43f44594e163d837af794"}


def crema_split(tree, out):
    if tree["sha"] != CREMA_REV or tree["truncated"]:
        raise ValueError("Incomplete or unexpected upstream file index")
    wavs = sorted(Path(i["path"]).name for i in tree["tree"] if i["path"].startswith("AudioWAV/") and i["path"].endswith(".wav"))
    actors = sorted({n.split("_")[0] for n in wavs})
    if len(actors) != 91 or len(wavs) != 7442:
        raise ValueError("Unexpected upstream population")
    random.Random(42).shuffle(actors)
    split = {a: ("train" if i < 63 else "val" if i < 77 else "test") for i,a in enumerate(actors)}
    labels = dict(zip(("HAP","NEU","SAD","DIS","ANG"), LABELS))
    rows = []
    for name in wavs:
        actor, _, emotion, _ = name.split("_")
        if emotion in labels and name != "1076_MTI_SAD_XX.wav":
            label = labels[emotion]
            rows.append((split[actor],actor,name,label,LABELS.index(label)))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "crema_d_split.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split","actor_id","filename","emotion","label_id"])
        writer.writerows(rows)
    return {"source": CREMA_INDEX, "release_commit": CREMA_REV, "label_definition": "intended filename emotion",
            "split_seed": 42, "rows": len(rows), "speakers": dict(Counter(split.values())),
            "clips_per_split": dict(Counter(r[0] for r in rows)),
            "excluded": ["FEA", "1076_MTI_SAD_XX.wav (silent according to upstream README)"],
            "status": "Manifest only. Raw WAV quality and model performance have not been evaluated."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--annotation-file", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.annotation_file:
        annotations = json.loads(args.annotation_file.read_bytes())
    else:
        with urlopen(ANNOTATIONS, timeout=30) as f:
            annotations = json.load(f)
    with Cache(args.zip) as cache:
        write_json(args.out / "corpus_provenance.json", provenance(cache, annotations))
    with urlopen(CREMA_INDEX, timeout=30) as f:
        write_json(args.out / "crema_d_split.json", crema_split(json.load(f), args.out))
