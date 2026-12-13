"""Train a model on train.npz within a wall-clock budget and save it.

python starter/train.py --data darkroom_data --out model.pt --minutes 25 --arch starter
"""

import argparse
import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from model import ARCHS, K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="model.pt")
    ap.add_argument("--arch", default="starter", choices=list(ARCHS))
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument(
        "--ema", type=int, default=0, help="1 = keep an exponential moving average of the weights"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    a = ap.parse_args()
    if not math.isfinite(a.minutes) or a.minutes <= 0 or a.bs < 1:
        ap.error("--minutes and --bs must be positive")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    )
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    with np.load(os.path.join(a.data, "train.npz")) as data:
        X = torch.from_numpy(data["X"]).permute(0, 3, 1, 2)
        Y = torch.from_numpy(data["y"])
    if not len(X):
        ap.error("train.npz contains no patches")
    net = ARCHS[a.arch]().to(device)
    avg = copy.deepcopy(net) if a.ema else None
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=5e-4)
    total_seconds = a.minutes * 60
    reserve = min(30, max(total_seconds * 0.2, 4))
    budget = max(total_seconds - reserve, total_seconds * 0.1)
    t0 = time.monotonic()
    steps = 0
    examples = 0
    n = len(X)
    while time.monotonic() - t0 < budget:
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, a.bs):
            el = time.monotonic() - t0
            if steps and el > budget:
                break
            for g in opt.param_groups:  # warm-up then cosine decay over the time budget
                g["lr"] = (
                    a.lr * min(1, (steps + 1) / 200) * 0.5 * (1 + math.cos(math.pi * el / budget))
                )
            idx = perm[i : i + a.bs]
            batch = X[idx].to(device=device, dtype=torch.float32).div_(255)
            targets = Y[idx].to(device)
            x = torch.rot90(batch, np.random.randint(4), (2, 3))  # Preserve the JPEG block grid.
            if np.random.rand() < 0.5:
                x = torch.flip(x, (3,))
            loss = sum(
                F.cross_entropy(z, targets[:, j]) for j, z in enumerate(torch.split(net(x), K, 1))
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps += 1
            examples += len(idx)
            if avg is not None:
                with torch.no_grad():
                    for pa, pn in zip(avg.parameters(), net.parameters()):
                        pa.mul_(0.999).add_(pn, alpha=0.001)
                    for ba, bn in zip(avg.buffers(), net.buffers()):
                        ba.copy_(bn)
    final = avg if avg is not None else net
    torch.save({"arch": a.arch, "state": final.cpu().state_dict()}, a.out)
    print(
        f"trained {a.arch} on {device} for {time.monotonic() - t0:.0f}s, {examples / n:.1f} epochs -> {a.out}"
    )


if __name__ == "__main__":
    main()
