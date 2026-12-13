"""Estimate both scores on photos excluded from training."""

import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if not (HERE / "score.py").exists():
    sys.path.insert(0, str(HERE.parent / "organiser"))
from score import NAMES, K, load_probabilities, score


def split_photos(rows):
    groups = np.array([row["photo"] for row in rows])
    photos = np.unique(groups)
    if len(photos) < 2:
        raise ValueError("Validation needs at least two source photos.")
    held = np.random.default_rng(42).permutation(photos)[: max(1, len(photos) // 5)]
    return np.isin(groups, held)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("validation"))
    parser.add_argument("--minutes", type=float, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.data / "train_params.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    held = split_photos(rows)
    with np.load(args.data / "train.npz") as train:
        images, labels = train["X"], train["y"]
    y = labels[held]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        data = work / "train"
        data.mkdir()
        np.savez(data / "train.npz", X=images[~held], y=labels[~held])
        np.savez(work / "held.npz", X=images[held])
        del images
        shutil.copy(args.data / "classes.json", data)
        shutil.copy(args.data / "classes.json", work)
        with (data / "train_params.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(row for row, skip in zip(rows, held) if not skip)
        model = work / "model.pt"
        probs = work / "probs.npz"
        subprocess.run(
            [
                sys.executable,
                HERE / "train.py",
                "--data",
                data,
                "--out",
                model,
                "--minutes",
                str(args.minutes),
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                HERE / "predict.py",
                "--model",
                model,
                "--images",
                work / "held.npz",
                "--out",
                probs,
            ],
            check=True,
        )
        predictions = load_probabilities(probs, len(y))
    base = [
        (np.bincount(labels[~held, j], minlength=k) + 1) / ((~held).sum() + k)
        for j, k in enumerate(K)
    ]
    metrics = score(predictions, y, base)
    np.savez(args.out / "checks.npz", indices=np.flatnonzero(held), **predictions)
    photos = {row["photo"] for row, use in zip(rows, held) if use}
    majority = np.array([prior.argmax() for prior in base])
    print(f"Validation on {len(y)} patches from {len(photos)} unseen photos")
    print(f"Most common class per question: {(y == majority).mean():.1%} accuracy")
    print("Question   Accuracy   Confidence score")
    for name in [*NAMES, "mean"]:
        print(f"{name:9}  {metrics['accuracy'][name]:7.1%}   {metrics['confidence'][name]:+10.4f}")


if __name__ == "__main__":
    main()
