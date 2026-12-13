"""Train the starter, predict practice probabilities, and build a Kaggle CSV."""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("darkroom_output"))
    parser.add_argument("--minutes", type=float, default=5)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--arch", default="starter")
    args = parser.parse_args()

    train = args.data / "train.npz"
    practice = args.data / "dev.npz"
    for file in (train, practice):
        if not file.is_file():
            parser.error(f"Missing {file}")
    args.out.mkdir(parents=True, exist_ok=True)
    model = args.out / "model.pt"
    probabilities = args.out / "dev_probs.npz"
    submission = args.out / "submission.csv"
    commands = [
        (
            "train.py",
            "--data",
            args.data,
            "--out",
            model,
            "--minutes",
            args.minutes,
            "--device",
            args.device,
            "--arch",
            args.arch,
        ),
        (
            "predict.py",
            "--model",
            model,
            "--images",
            practice,
            "--out",
            probabilities,
            "--device",
            args.device,
        ),
        ("make_submission.py", "--probs", probabilities, "--out", submission),
    ]
    for script, *flags in commands:
        subprocess.run([sys.executable, str(HERE / script), *map(str, flags)], check=True)
    print(f"Upload {submission} to the Kaggle practice leaderboard.")


if __name__ == "__main__":
    main()
