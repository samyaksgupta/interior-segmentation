"""Filter ADE20K SceneParse150 to interior photos and cache them as small arrays."""
import io
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SIZE = 192


def remap(a):
    """ADE ids -> 0 other, 1 wall, 2 floor, 255 unlabeled."""
    out = np.zeros_like(a)
    out[a == 1] = 1
    out[a == 4] = 2
    out[a == 0] = 255
    return out


def rows(names):
    for name in names:
        f = pq.ParquetFile(ROOT / "data/ade20k" / name)
        for batch in f.iter_batches(64, columns=["image", "annotation"]):
            for r in batch.to_pylist():
                ann = np.array(Image.open(io.BytesIO(r["annotation"]["bytes"])))
                # indoor proxy: visible indoor flooring and some wall
                if (ann == 4).mean() < 0.03 or (ann == 1).mean() < 0.05:
                    continue
                yield r["image"]["bytes"], ann


def main():
    (ROOT / "data/cache").mkdir(parents=True, exist_ok=True)
    xs, ys = [], []
    for raw, ann in rows(["train-0000.parquet", "train-0001.parquet"]):
        img = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
        xs.append(cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
        ys.append(cv2.resize(remap(ann), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST))
    np.save(ROOT / "data/cache/train_x.npy", np.stack(xs))
    np.save(ROOT / "data/cache/train_y.npy", np.stack(ys))
    print("train", len(xs))

    # held-out ADE validation: even indices tune, odd indices report
    for split in ("val", "test"):
        (ROOT / "data/cache" / split).mkdir(parents=True, exist_ok=True)
    n = 0
    for raw, ann in rows(["validation-0000.parquet"]):
        d = ROOT / "data/cache" / ("val" if n % 2 == 0 else "test")
        Image.open(io.BytesIO(raw)).convert("RGB").save(d / f"{n:05d}.jpg", quality=95)
        Image.fromarray(remap(ann)).save(d / f"{n:05d}.png")
        n += 1
    print("val+test", n)


if __name__ == "__main__":
    main()
