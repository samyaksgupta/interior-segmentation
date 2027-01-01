"""Assemble the self-contained Colab notebook from src/, trained weights and results."""
import base64
import io
import json
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "source": text, "outputs": [], "execution_count": None})


def b64(data):
    return base64.b64encode(data).decode()


def jpg(path, side):
    im = Image.open(path).convert("RGB")
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return b64(buf.getvalue())


METHOD = (ROOT / "docs/method.md").read_text()
md(METHOD)
md("## Code\nThe next cells write the project's source files into the runtime.")
for name in ("model.py", "predict.py"):
    code(f"%%writefile {name}\n" + (ROOT / "src" / name).read_text())

ck = torch.load(ROOT / "models/wallfloor.pt", map_location="cpu", weights_only=True)
ck["state"] = {k: v.half() if v.is_floating_point() else v for k, v in ck["state"].items()}
buf = io.BytesIO()
torch.save(ck, buf)
md("## Weights\nTrained by me from random initialisation (stored as float16, embedded so nothing is downloaded).")
code("import base64, io, torch\nfrom model import WallFloorNet\n"
     f"WEIGHTS = '{b64(buf.getvalue())}'\n"
     "ck = torch.load(io.BytesIO(base64.b64decode(WEIGHTS)), map_location='cpu', weights_only=True)\n"
     "model = WallFloorNet(ck['width']); model.load_state_dict(ck['state']); model = model.float().eval()\n"
     "print(sum(p.numel() for p in model.parameters()), 'parameters')")

sample = next((ROOT / "data/test_images").glob("*"))
md("## Input image\nSet `UPLOAD = True` to segment your own photos. Otherwise a sample is used.")
code("import numpy as np\nfrom PIL import Image, ImageOps\nUPLOAD = False\n"
     "if UPLOAD:\n    from google.colab import files\n    images = {k: io.BytesIO(v) for k, v in files.upload().items()}\n"
     f"else:\n    images = {{'sample.jpg': io.BytesIO(base64.b64decode('{jpg(sample, 1280)}'))}}")
md("## Segment\nShows the original beside the wall mask, floor mask and overlay, and saves the masks as PNG.")
code("""import time
import matplotlib.pyplot as plt
from predict import predict_cnn, predict_grabcut

def overlay(rgb, lab):
    out = rgb.astype(np.float32)
    for c, col in ((1, (40, 90, 255)), (2, (30, 220, 60))):
        out[lab == c] = 0.5 * out[lab == c] + 0.5 * np.array(col)
    return out.astype(np.uint8)

def show(name, rgb, lab, title, ms):
    fig, ax = plt.subplots(1, 4, figsize=(20, 5))
    panels = [(rgb, 'original'), (lab == 1, 'wall mask'), (lab == 2, 'floor mask'), (overlay(rgb, lab), f'{title}  {ms:.0f} ms')]
    for a, (im, t) in zip(ax, panels):
        a.imshow(im, cmap='gray'); a.set_title(t); a.axis('off')
    plt.show()

for name, handle in images.items():
    rgb = np.array(ImageOps.exif_transpose(Image.open(handle)).convert('RGB'))
    for title, fn in (('CNN', lambda x: predict_cnn(model, x, tta=True)), ('GrabCut baseline', predict_grabcut)):
        t = time.perf_counter(); lab = fn(rgb); ms = 1000 * (time.perf_counter() - t)
        show(name, rgb, lab, title, ms)
        if title == 'CNN':
            stem = name.rsplit('.', 1)[0]
            Image.fromarray((lab == 1).astype(np.uint8) * 255).save(stem + '_wall.png')
            Image.fromarray((lab == 2).astype(np.uint8) * 255).save(stem + '_floor.png')""")

res = json.loads((ROOT / "outputs/results.json").read_text())
rows = "\n".join(
    f"| {n} | {r['wall_iou']:.3f} | {r['floor_iou']:.3f} | {r['wall_dice']:.3f} | {r['floor_dice']:.3f} "
    f"| {r['boundary_f']:.3f} | {r['median_ms']:.0f} | {r['peak_rss_mb']:.0f} |"
    for n, r in res["results"].items())
md(f"## Results on {res['images']} held-out ADE20K interiors (laptop CPU, i7-8650U, 4 threads)\n\n"
   "| method | wall IoU | floor IoU | wall Dice | floor Dice | boundary F | ms / image | peak RAM MB |\n"
   "|---|---|---|---|---|---|---|---|\n" + rows)
md((ROOT / "docs/findings.md").read_text())
for tag, title in (("typical", "Typical results"), ("failure", "Worst failures")):
    md(f"### {title}\nColumns: input, ground truth, CNN, GrabCut.\n\n"
       f"![{tag}](data:image/jpeg;base64,{jpg(ROOT / f'outputs/{tag}_cases.jpg', 1600)})")

md("## Training (optional, off by default)\nThe weights above came from this exact code, starting from random "
   "initialisation. Inference does not need it. Set `RUN_TRAINING = True` to reproduce: it downloads about 1 GB of "
   "ADE20K, needs about 3 GB of RAM for the data, and is best run on a GPU runtime.")
code("!mkdir -p src data/ade20k")
for name in ("model.py", "predict.py", "prepare_data.py", "train.py"):
    code(f"%%writefile src/{name}\n" + (ROOT / "src" / name).read_text())
code("""RUN_TRAINING = False
EPOCHS = 40
if RUN_TRAINING:
    import subprocess, sys, urllib.request
    base = 'https://huggingface.co/datasets/zhoubolei/scene_parse_150/resolve/refs%2Fconvert%2Fparquet/scene_parsing'
    for part in ('train/0000', 'train/0001', 'validation/0000'):
        urllib.request.urlretrieve(f'{base}/{part}.parquet', 'data/ade20k/' + part.replace('/', '-') + '.parquet')
    for cmd in (['src/prepare_data.py'], ['src/train.py', '--epochs', str(EPOCHS)]):
        subprocess.run([sys.executable, '-u', *cmd], check=True)""")

nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}}}
for i, c in enumerate(cells):
    c["id"] = f"c{i}"
(ROOT / "wall_floor_segmentation.ipynb").write_text(json.dumps(nb))
print("notebook", (ROOT / "wall_floor_segmentation.ipynb").stat().st_size // 1024, "KB")
