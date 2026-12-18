#!/usr/bin/env python3
"""Evaluate a checkpoint on the validation and test halves of the hand-labelled LOFAR test set.

From ``mobilenet_v2_eval.py`` in the thesis code. Reports AUROC, AUPRC and F1
(pixel-wise), writes ``metrics.json`` and a few example PNGs
(input | ground truth | prediction).

Example::

    python training/evaluate.py --checkpoint checkpoints/best.pth --out artifacts
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _env  # noqa: F401,I001  (clear message when PyTorch is missing)
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision, BinaryF1Score
from tqdm import tqdm

from dataset import DEFAULT_DATASET, RFIDataset, load_dataset, split_test
from model import load_checkpoint


def run(model, ds, dev, batch_size: int, bins: int | None = None):
    metrics = [BinaryAUROC(thresholds=bins).to(dev), BinaryAveragePrecision(thresholds=bins).to(dev),
               BinaryF1Score().to(dev)]
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    with torch.no_grad():
        for x, y in tqdm(loader, desc="evaluating"):
            x, y = x.to(dev), y.to(dev)
            probs = torch.sigmoid(model(x).float())[:, 0]
            for m in metrics:
                m.update(probs.flatten(), y.flatten())
    auroc, auprc, f1 = (float(m.compute()) for m in metrics)
    return {"auroc": auroc, "auprc": auprc, "f1": f1}


def save_examples(model, ds, dev, out: Path, n: int = 4) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    for i in range(min(n, len(ds))):
        x, y = ds[i]
        with torch.no_grad():
            p = torch.sigmoid(model(x[None].to(dev)).float())[0, 0].cpu().numpy() > 0.5
        fig, ax = plt.subplots(1, 3, figsize=(12, 4.3))
        for a_, img, t in zip(ax, (x[0].numpy(), y.numpy(), p),
                              ("input (normalised dB)", "ground truth", "prediction")):
            a_.imshow(img, aspect="auto", cmap="Blues_r" if t.startswith("input") else "gray",
                      interpolation="nearest")
            a_.set_title(t)
            a_.set_xlabel("frequency channel")
        ax[0].set_ylabel("time")
        fig.tight_layout()
        fig.savefig(out / f"example_{i}.png", dpi=90)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pth"))
    ap.add_argument("--data", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--out", type=Path, default=Path("artifacts"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--no-fake-quant", action="store_true")
    ap.add_argument("--in-memory", action="store_true",
                    help="load the whole dataset into RAM (~13 GB) instead of memory-mapping it")
    ap.add_argument("--metric-bins", type=int, default=0,
                    help="compute AUROC/AUPRC on N probability bins (constant memory) instead of "
                         "exactly (keeps every validation pixel: ~3 MB per image); 0 = exact")
    a = ap.parse_args()

    dev = torch.device(a.device)
    model = load_checkpoint(a.checkpoint, map_location=dev).to(dev)
    _, _, x_test, y_test = load_dataset(a.data, in_memory=a.in_memory)
    (x_val, y_val), (x_te, y_te) = split_test(x_test, y_test)
    fq = not a.no_fake_quant

    results = {"checkpoint": str(a.checkpoint), "fake_quant": fq,
               "metric_bins": a.metric_bins or "exact"}
    for name, (x, y) in (("val", (x_val, y_val)), ("test", (x_te, y_te))):
        results[name] = run(model, RFIDataset(x, y, fake_quant=fq), dev, a.batch_size,
                            a.metric_bins or None)
        r = results[name]
        print(f"{name:5s} AUROC {r['auroc']:.4f}  AUPRC {r['auprc']:.4f}  F1 {r['f1']:.4f}")

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "metrics.json").write_text(json.dumps(results, indent=2))
    save_examples(model, RFIDataset(x_te, y_te, fake_quant=fq), dev, a.out / "examples")
    print(f"wrote {a.out / 'metrics.json'} and {a.out / 'examples'}/")


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    main()
