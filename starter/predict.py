"""Write class probabilities for a split.

    python starter/predict.py --model model.pt --images darkroom_data/dev.npz --out dev_probs.npz

Output: probs_resize (N,6), probs_filter (N,5), probs_jpeg (N,6). Each row sums to 1.
Averages the 8 rotations/flips of every patch.
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from model import ARCHS, NAMES, K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--bs", type=int, default=256)
    a = ap.parse_args()
    if a.bs < 1:
        ap.error("--bs must be positive")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    )
    ck = torch.load(a.model, map_location="cpu", weights_only=True)
    net = ARCHS[ck["arch"]]()
    net.load_state_dict(ck["state"])
    net.to(device).eval()
    with np.load(a.images) as images:
        X = torch.from_numpy(images["X"]).permute(0, 3, 1, 2)
    if not len(X):
        ap.error("image archive contains no patches")
    out = [[] for _ in K]
    with torch.inference_mode():
        for i in range(0, len(X), a.bs):
            xb = X[i : i + a.bs].to(device=device, dtype=torch.float32).div_(255)
            acc = [0] * len(K)
            for k in range(4):
                for m in (0, 1):
                    xv = torch.rot90(xb, k, (2, 3))
                    xv = torch.flip(xv, (3,)) if m else xv
                    for j, z in enumerate(torch.split(net(xv), K, 1)):
                        acc[j] = acc[j] + F.softmax(z, 1)
            for j in range(len(K)):
                out[j].append((acc[j] / 8).cpu().numpy())
    np.savez(a.out, **{f"probs_{n}": np.concatenate(o) for n, o in zip(NAMES, out)})
    print(f"wrote {a.out} for {len(X)} patches")


if __name__ == "__main__":
    main()
