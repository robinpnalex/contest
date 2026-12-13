"""Turn prediction probabilities into a Kaggle practice submission.

    python starter/predict.py --model model.pt --images data/dev.npz --out dev_probs.npz
    python starter/make_submission.py --probs dev_probs.npz --out submission.csv

Columns: Id,Predicted. IDs combine the patch index and question, e.g. 17_resize.
"""

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument(
        "--format",
        default="kaggle",
        choices=["kaggle", "wide"],
        help="kaggle: Id,Predicted with Id like 17_resize (default); wide: id,resize,filter,jpeg",
    )
    a = ap.parse_args()
    P = np.load(a.probs)
    Q = ("resize", "filter", "jpeg")
    cols = [P[f"probs_{q}"].argmax(1) for q in Q]
    with open(a.out, "w") as f:
        if a.format == "kaggle":
            f.write("Id,Predicted\n")
            for i in range(len(cols[0])):
                for q, c in zip(Q, cols):
                    f.write(f"{i}_{q},{c[i]}\n")
        else:
            f.write("id,resize,filter,jpeg\n")
            for i, (r, fi, j) in enumerate(zip(*cols)):
                f.write(f"{i},{r},{fi},{j}\n")
    rows = len(cols[0]) * (len(Q) if a.format == "kaggle" else 1)
    print(f"wrote {a.out} ({rows} rows)")


if __name__ == "__main__":
    main()
