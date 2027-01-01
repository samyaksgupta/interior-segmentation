# Interior wall and floor segmentation

A 539k-parameter U-Net trained from random weights, compared with a classical GrabCut baseline.
No pretrained or fine-tuned model is used.

- `wall_floor_segmentation.ipynb` - submission notebook (self-contained, runs on a fresh Colab CPU)
- `train_colab.ipynb` - GPU training notebook
- `src/` - model, data preparation, training, inference, evaluation
- `scripts/build_notebook.py` - rebuilds the submission notebook
- `docs/` - method and findings (also shown in the notebook)
- `outputs/results.json` - metrics, timing, memory

Reproduce: download the three ADE20K parquet files into `data/ade20k/` (see the notebook's training section), then

    python src/prepare_data.py
    python src/train.py --epochs 40
    python src/evaluate.py
    python scripts/build_notebook.py
