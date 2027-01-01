"""Score all approaches on held-out images; measure time and memory; save failure cases."""
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import WallFloorNet
from predict import predict_cnn, predict_grabcut, predict_prior

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def load_model():
    ck = torch.load(ROOT / "models/wallfloor.pt", map_location="cpu", weights_only=True)
    m = WallFloorNet(ck["width"])
    m.load_state_dict(ck["state"])
    return m.eval().float()


def methods(m):
    return {
        "position_prior": predict_prior,
        "grabcut_prior": predict_grabcut,
        "cnn_256": lambda x: predict_cnn(m, x, 256, refine=False),
        "cnn_256_guided": lambda x: predict_cnn(m, x, 256),
        "cnn_256_guided_tta": lambda x: predict_cnn(m, x, 256, tta=True),
        "cnn_192_guided": lambda x: predict_cnn(m, x, 192),
        "cnn_384_guided": lambda x: predict_cnn(m, x, 384),
    }


def boundary(mask):
    import cv2
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0


def boundary_f(pred, gt, tol):
    """F-score of mask outlines within `tol` pixels: sensitive to edges, unlike IoU."""
    import cv2
    p, g = boundary(pred), boundary(gt)
    if not p.any() or not g.any():
        return 0.0
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    pr = (p & (cv2.dilate(g.astype(np.uint8), k) > 0)).sum() / p.sum()
    rc = (g & (cv2.dilate(p.astype(np.uint8), k) > 0)).sum() / g.sum()
    return float(2 * pr * rc / (pr + rc + 1e-9))


def score(fn, files):
    inter, union, total = np.zeros(2), np.zeros(2), np.zeros(2)
    per, bf, times = [], [], []
    for f in files:
        rgb = np.array(Image.open(f).convert("RGB"))
        gt = np.array(Image.open(f.with_suffix(".png")))
        t = time.perf_counter()
        pred = fn(rgb)
        times.append(time.perf_counter() - t)
        valid = gt != 255
        ious = []
        for i, c in enumerate((1, 2)):
            p, g = (pred == c) & valid, gt == c
            a, b = (p & g).sum(), (p | g).sum()
            inter[i] += a
            union[i] += b
            total[i] += p.sum() + g.sum()
            ious.append(a / b if b else 1.0)
            bf.append(boundary_f(pred == c, g, max(2, round(0.0075 * np.hypot(*gt.shape)))))
        per.append((float(np.mean(ious)), f.name))
    iou = inter / union
    dice = 2 * inter / total
    return {"wall_iou": iou[0], "floor_iou": iou[1], "wall_dice": dice[0], "floor_dice": dice[1],
            "boundary_f": float(np.mean(bf)), "median_ms": 1000 * float(np.median(times))}, per


def peak_mb(name):
    """Peak resident memory of a fresh process running one method."""
    m = load_model() if name.startswith("cnn") else None
    img = np.array(Image.open(next((ROOT / "data/test_images").glob("*"))).convert("RGB"))
    methods(m)[name](img)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    m = load_model()
    files = sorted((ROOT / "data/cache/test").glob("*.jpg"))
    results, per = {}, {}
    for name, fn in methods(m).items():
        results[name], per[name] = score(fn, files)
        mem = subprocess.run([sys.executable, __file__, "--mem", name], capture_output=True, text=True, check=True)
        results[name]["peak_rss_mb"] = float(mem.stdout.strip())
        print(name, {k: round(float(v), 3) for k, v in results[name].items()}, flush=True)
    (OUT / "results.json").write_text(json.dumps({"images": len(files), "results": results}, indent=2, default=float))

    ranked = sorted(per["cnn_256_guided"])
    picks = {"failure": ranked[:6], "typical": ranked[len(ranked) // 2 - 3:len(ranked) // 2 + 3]}
    for tag, items in picks.items():
        tiles = []
        for s, fname in items:
            f = ROOT / "data/cache/test" / fname
            rgb = np.array(Image.open(f).convert("RGB"))
            gt = np.array(Image.open(f.with_suffix(".png")))
            row = [rgb, overlay(rgb, gt), overlay(rgb, predict_cnn(m, rgb)), overlay(rgb, predict_grabcut(rgb))]
            tiles.append(np.hstack([np.array(Image.fromarray(a).resize((320, 240))) for a in row]))
            print(tag, fname, round(s, 3))
        Image.fromarray(np.vstack(tiles)).save(OUT / f"{tag}_cases.jpg", quality=88)


def overlay(rgb, lab):
    out = rgb.astype(np.float32)
    for c, col in ((1, (40, 90, 255)), (2, (30, 220, 60))):
        out[lab == c] = 0.5 * out[lab == c] + 0.5 * np.array(col)
    return out.astype(np.uint8)


if __name__ == "__main__":
    if "--mem" in sys.argv:
        print(peak_mb(sys.argv[-1]))
    else:
        main()
