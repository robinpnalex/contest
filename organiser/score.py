"""Score a probabilities file against hidden labels.

    python organiser/score.py --probs final_probs.npz --labels data/final_labels.npz \
        [--params data/final_params_PRIVATE.csv] [--train data/train.npz]

Reports, per question and averaged:
  accuracy           share of patches where the top answer is right
  confidence score   1 - (your log-loss / log-loss of guessing the training base rates)
                     0 = no better than base rates, 1 = perfect. Probabilities are clipped
                     at 0.001, so one confident mistake costs at most ln(1000) = 6.9.
If --params is given, accuracy is also split into clean vs mystery-step patches.
"""
import argparse, csv, json
from zipfile import BadZipFile, ZipFile
import numpy as np

NAMES, K = ["resize", "filter", "jpeg"], [6, 5, 6]


def validate(P, n):
    for name, k in zip(NAMES, K):
        p = P[f"probs_{name}"]
        if p.shape != (n, k):
            raise ValueError(f"probs_{name} has shape {p.shape}, expected {(n, k)}")
        if p.dtype.kind not in "fiu" or not np.isfinite(p).all() or (p < 0).any():
            raise ValueError(f"probs_{name} must contain finite, nonnegative numbers")
        if not np.allclose(p.sum(1), 1, rtol=0, atol=1e-3):
            raise ValueError(f"probs_{name} rows must sum to 1")


def load_probabilities(path, n):
    expected = {f"probs_{name}.npy": n * k * 8 + 4096 for name, k in zip(NAMES, K)}
    with ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) != len(expected) or {entry.filename for entry in entries} != set(expected):
            raise ValueError("expected exactly the three probability arrays")
        if any(entry.file_size > expected[entry.filename] for entry in entries):
            raise ValueError("probability archive exceeds expected size")
        for entry in entries:
            with archive.open(entry) as file:
                version = np.lib.format.read_magic(file)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(file)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(file)
                else:
                    raise ValueError("unexpected NumPy file format version")
                k = K[NAMES.index(entry.filename.removeprefix("probs_").removesuffix(".npy"))]
                if shape != (n, k) or dtype.kind not in "fiu" or dtype.itemsize > 8:
                    raise ValueError(f"unexpected array shape or dtype: {entry.filename}")
    with np.load(path, allow_pickle=False) as archive:
        probabilities = {key: archive[key] for key in archive.files}
    validate(probabilities, n)
    return probabilities


def score(P, Y, base, mask=None):
    m = np.ones(len(Y), bool) if mask is None else mask
    acc, conf = {}, {}
    for j, name in enumerate(NAMES):
        p = P[f"probs_{name}"][m].astype(np.float64)
        y = Y[m, j]
        acc[name] = float((p.argmax(1) == y).mean())
        correct = p[np.arange(len(y)), y]
        conf[name] = float(1 - (-np.log(np.clip(correct, 1e-3, 1))).mean() / (-np.log(base[j][y])).mean())
    acc["mean"], conf["mean"] = float(np.mean(list(acc.values()))), float(np.mean(list(conf.values())))
    return {"accuracy": acc, "confidence": conf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--train", required=True, help="train.npz, for base rates"); ap.add_argument("--params", default="")
    a = ap.parse_args()
    with np.load(a.labels) as labels, np.load(a.train) as training:
        Y = labels["y"]
        ytr = training["y"]
    try:
        P = load_probabilities(a.probs, len(Y))
    except (BadZipFile, OSError, ValueError) as error:
        ap.error(f"invalid predictions: {error}")
    base = [(np.bincount(ytr[:, j], minlength=k) + 1) / (len(ytr) + k) for j, k in enumerate(K)]
    res = {"all": score(P, Y, base)}
    if a.params:
        with open(a.params, newline="") as file:
            mystery = np.array([int(row["mystery"]) for row in csv.DictReader(file)], bool)
        if len(mystery) != len(Y):
            ap.error("edit metadata and label counts differ")
        for name, mask in (("clean", ~mystery), ("mystery", mystery)):
            if mask.any():
                res[name] = score(P, Y, base, mask)
    print(json.dumps(res, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
