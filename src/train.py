"""Train WallFloorNet from random initialisation."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import WallFloorNet
from predict import MEAN, STD

ROOT = Path(__file__).resolve().parents[1]


def augment(x, y, crop=160):
    """Random flip, scale, shift and colour jitter, applied per image."""
    n, dev = len(x), x.device
    scale = torch.empty(n, device=dev).uniform_(0.55, 1.0)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0] = scale * (torch.randint(0, 2, (n,), device=dev) * 2 - 1)
    theta[:, 1, 1] = scale
    theta[:, :, 2] = (torch.rand(n, 2, device=dev) * 2 - 1) * (1 - scale)[:, None]
    grid = F.affine_grid(theta, (n, 3, crop, crop), align_corners=False)
    x = F.grid_sample(x.float() / 255, grid, align_corners=False)
    y = F.grid_sample(y[:, None].float(), grid, mode="nearest", align_corners=False)[:, 0].long()
    x = x * torch.empty(n, 3, 1, 1, device=dev).uniform_(0.75, 1.25) + torch.empty(n, 1, 1, 1, device=dev).uniform_(-.12, .12)
    return (x.clamp(0, 1) - MEAN) / STD, y


def loss_fn(logits, y):
    """Cross-entropy (per-pixel likelihood) + soft Dice on wall/floor (region overlap)."""
    ce = F.cross_entropy(logits, y, ignore_index=255)
    valid = (y != 255)[:, None]
    p = logits.softmax(1)[:, 1:] * valid
    t = torch.stack([y == 1, y == 2], 1).float()
    inter = (p * t).sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + 1)
    return ce + dice.mean()


@torch.inference_mode()
def validate(model, x, y):
    model.eval()
    inter, union = torch.zeros(2), torch.zeros(2)
    for i in range(0, len(x), 16):
        xb = (x[i:i + 16].float() / 255 - MEAN) / STD
        pred, yb = model(xb.to(next(model.parameters()).device)).argmax(1).cpu(), y[i:i + 16]
        for c in (1, 2):
            a, b = (pred == c) & (yb != 255), yb == c
            inter[c - 1] += (a & b).sum()
            union[c - 1] += (a | b).sum()
    return (inter / union.clamp(min=1)).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=90)
    ap.add_argument("--epochs", type=int, default=0, help="0 = fit to the time budget")
    ap.add_argument("--width", type=int, default=24)
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    cache = ROOT / "data/cache"
    X = torch.from_numpy(np.load(cache / "train_x.npy")).permute(0, 3, 1, 2)
    Y = torch.from_numpy(np.load(cache / "train_y.npy"))
    # validation images at the training resolution
    import cv2
    from PIL import Image
    files = sorted((cache / "val").glob("*.jpg"))
    vx = np.stack([cv2.resize(np.array(Image.open(f)), (192, 192), interpolation=cv2.INTER_AREA) for f in files])
    vy = np.stack([cv2.resize(np.array(Image.open(f.with_suffix(".png"))), (192, 192),
                              interpolation=cv2.INTER_NEAREST) for f in files])
    vx, vy = torch.from_numpy(vx).permute(0, 3, 1, 2), torch.from_numpy(vy)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WallFloorNet(args.width).to(device)
    (ROOT / "models").mkdir(exist_ok=True)
    print("params", sum(p.numel() for p in model.parameters()), "train", len(X), flush=True)
    bs = 24
    steps = len(X) // bs
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.02)
    start, done, best = time.time(), 0.0, 0.0
    epoch = 0
    while done < 1:
        model.train()
        order, total = torch.randperm(len(X)), 0.0
        for s in range(steps):
            # warm-up then cosine decay over the fraction of the budget used
            done = (epoch + s / steps) / args.epochs if args.epochs else (time.time() - start) / (args.minutes * 60)
            if done >= 1:
                break
            warm = min(1.0, (epoch * steps + s + 1) / 150)
            for g in opt.param_groups:
                g["lr"] = 3e-3 * warm * 0.5 * (1 + np.cos(np.pi * done))
            idx = order[s * bs:(s + 1) * bs]
            xb, yb = augment(X[idx].to(device), Y[idx].to(device))
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        epoch += 1
        done = epoch / args.epochs if args.epochs else (time.time() - start) / (args.minutes * 60)
        wall, floor = validate(model, vx, vy)
        print(f"epoch {epoch} loss {total / max(1, s + 1):.3f} val wall {wall:.3f} floor {floor:.3f} "
              f"min {(time.time() - start) / 60:.1f}", flush=True)
        if wall + floor > best:
            best = wall + floor
            torch.save({"width": args.width, "state": model.state_dict()}, ROOT / "models/wallfloor.pt")


if __name__ == "__main__":
    main()
