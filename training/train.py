#!/usr/bin/env python3
"""Train the U-Net/MobileNetV2 RFI segmentation model on the LOFAR dataset.

From ``mobilenet_v2_trainer.py`` in the thesis code; same recipe:

- U-Net, MobileNetV2 encoder (ImageNet weights), 1 channel in, 1 logit out
- loss 0.6 * BCE(pos_weight=9) + 0.4 * Dice
- AdamW lr 1e-3, weight decay 0.04; 10 epochs linear warm-up, then cosine to 1e-6 over 100
- fp16 autocast, input fake-quantised to int8 (quantisation-aware)
- validation on half of the hand-labelled test set; model selection on
  0.2*AUROC + 0.4*AUPRC + 0.4*F1; early stop after 5 epochs without improvement

Writes ``<out>/epoch_XXX.pth`` for every improvement, ``<out>/best.pth`` and
``<out>/train_log.csv``. ``<out>/last.pth`` holds the complete training state after every
epoch; ``--resume auto`` continues from it (batch jobs with a time limit, see
``training/slurm/train.sbatch``).

Example (see training/README.md)::

    python training/train.py --data data/dataset.pkl --out checkpoints
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import shutil
import sysconfig
import time
from pathlib import Path

import _env  # noqa: F401,I001  (clear message when PyTorch is missing)
import torch
from torch.utils.data import DataLoader
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision, BinaryF1Score
from tqdm import tqdm

from dataset import DEFAULT_DATASET, RFIDataset, head, load_dataset, split_test
from model import ComboLoss, build_model


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATASET, help="dataset pickle")
    ap.add_argument("--out", type=Path, default=Path("checkpoints"), help="output directory")
    ap.add_argument("--epochs", type=int, default=100, help="cosine epochs (after warm-up)")
    ap.add_argument("--warmup-epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=5, help="stop after this many epochs without improvement; 0 = never stop early")
    ap.add_argument("--batch-size", type=int, default=96,
                    help="thesis: 96 (needs a large GPU); use 16-32 on 8-12 GB cards")
    ap.add_argument("--val-batch-size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.04)
    ap.add_argument("--workers", type=int, default=2, help="DataLoader worker processes")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-amp", action="store_true", help="disable fp16 autocast")
    ap.add_argument("--no-compile", action="store_true", help="disable torch.compile")
    ap.add_argument("--no-fake-quant", action="store_true", help="train without int8 fake quant")
    ap.add_argument("--no-pretrained", action="store_true", help="no ImageNet encoder weights")
    ap.add_argument("--resume", help="checkpoint to continue from, or 'auto': <out>/last.pth if it "
                    "exists (for batch jobs that are resubmitted after a time limit)")
    ap.add_argument("--limit", type=int, help="use only the first N training samples")
    ap.add_argument("--in-memory", action="store_true",
                    help="load the whole dataset into RAM (~13 GB) instead of memory-mapping it")
    ap.add_argument("--metric-bins", type=int, default=0,
                    help="compute AUROC/AUPRC on N probability bins (constant memory) instead of "
                         "exactly (keeps every validation pixel: ~3 MB per image); 0 = exact")
    return ap.parse_args()


def compile_problem(dev: torch.device) -> str | None:
    """Why ``torch.compile`` cannot work here, or None. It generates and compiles C code at run
    time (Triton kernels on a GPU, C++ on a CPU), which needs the Python headers and a compiler.
    """
    include = sysconfig.get_paths().get("include", "")
    if not os.path.exists(os.path.join(include, "Python.h")):
        return (f"Python.h is missing in {include} (Python development headers). Install them "
                "(python3-devel / python3-dev), load a Python module that has them, or create "
                ".venv-train with uv (its Pythons include them)")
    if dev.type == "cuda":
        if importlib.util.find_spec("triton") is None:
            return "Triton is not installed"
        if not (os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc")
                or shutil.which("clang")):
            return "no C compiler (gcc/cc/clang) on PATH; e.g. module load GCC"
    elif not (os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
              or shutil.which("clang++")):
        return "no C++ compiler (g++/c++/clang++) on PATH"
    return None


def evaluate(model, loader, device, metrics) -> tuple[float, float, float]:
    model.eval()
    for m in metrics:
        m.reset()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            probs = torch.sigmoid(model(x).float())[:, 0]
            for m in metrics:
                m.update(probs.flatten(), y.flatten())
    return tuple(float(m.compute()) for m in metrics)


def main() -> None:
    a = parse_args()
    dev = torch.device(a.device)
    use_amp = dev.type == "cuda" and not a.no_amp
    a.out.mkdir(parents=True, exist_ok=True)

    x_train, y_train, x_test, y_test = load_dataset(a.data, in_memory=a.in_memory)
    if a.limit:
        x_train, y_train = head(x_train, a.limit), head(y_train, a.limit)
    (x_val, y_val), _ = split_test(x_test, y_test)
    print(f"train {len(x_train)}  val {len(x_val)}  device {dev}  amp {use_amp}", flush=True)

    fq = not a.no_fake_quant
    loader_kw = dict(num_workers=a.workers, pin_memory=dev.type == "cuda",
                     persistent_workers=a.workers > 0)
    train_loader = DataLoader(RFIDataset(x_train, y_train, fake_quant=fq), batch_size=a.batch_size,
                              shuffle=True, drop_last=False, **loader_kw)
    val_loader = DataLoader(RFIDataset(x_val, y_val, fake_quant=fq), batch_size=a.val_batch_size,
                            shuffle=False, **loader_kw)

    model = build_model(pretrained=not a.no_pretrained).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-3, end_factor=1.0,
                                               total_iters=a.warmup_epochs)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs, eta_min=1e-6)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine],
                                                      milestones=[a.warmup_epochs])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_epoch, best, bad = 0, 0.0, 0
    resume = a.resume
    if resume == "auto":
        resume = a.out / "last.pth" if (a.out / "last.pth").exists() else None
        if resume is None:
            print(f"--resume auto: no {a.out / 'last.pth'}, starting from scratch", flush=True)
    if resume:
        ck = torch.load(resume, map_location=dev, weights_only=False)
        from model import clean_state_dict
        model.load_state_dict(clean_state_dict(ck["model_state_dict"]))
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = ck["epoch"]
        if "scheduler_state_dict" in ck:  # last.pth: the complete training state
            scheduler.load_state_dict(ck["scheduler_state_dict"])
            scaler.load_state_dict(ck["scaler_state_dict"])
            best, bad = ck["best"], ck["bad"]
        else:  # an epoch_XXX.pth / best.pth checkpoint
            best = ck.get("composite", 0.0)
            for _ in range(start_epoch):
                scheduler.step()
        print(f"resumed from {resume} at epoch {start_epoch} (best composite {best:.4f})", flush=True)
        if ck.get("finished"):
            # checkpoints from before "stopped_early" was recorded: early if epochs were left
            early = ck.get("stopped_early", start_epoch < a.warmup_epochs + a.epochs)
            if early and (a.patience == 0 or bad < a.patience):
                # stopped early before, but the patience is larger now: train on
                print(f"training stopped early at epoch {start_epoch}; continuing with patience "
                      f"{a.patience or 'off'}", flush=True)
            else:
                why = (f"it stopped early after {bad} epochs without improvement and --patience is "
                       f"{a.patience}" if early else f"all {start_epoch} epochs are done")
                print(f"training had already finished ({why}); nothing to do. Delete last.pth "
                      "(RESUME=none in the scripts) to train again, or raise --patience "
                      "(PATIENCE= in the scripts) to continue a run that stopped early.")
                return

    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    run_model = model
    if not a.no_compile:
        problem = compile_problem(dev)
        if problem:
            print(f"WARNING: not using torch.compile: {problem}. Training continues without it "
                  "(slower, same result); --no-compile silences this.", flush=True)
        else:
            run_model = torch.compile(model)
    compile_checked = run_model is model  # becomes True once a compiled step has succeeded

    def no_compile_fallback(e: Exception) -> None:
        nonlocal run_model
        msg = str(e).strip().splitlines()[0][:300] if str(e).strip() else ""
        print(f"\nWARNING: torch.compile failed ({type(e).__name__}: {msg}). Continuing without "
              "it (slower, same result); use --no-compile to skip the attempt.", flush=True)
        run_model = model
        torch._dynamo.reset()
    criterion = ComboLoss().to(dev)
    bins = a.metric_bins or None
    metrics = [BinaryAUROC(thresholds=bins).to(dev), BinaryAveragePrecision(thresholds=bins).to(dev),
               BinaryF1Score().to(dev)]

    log_path = a.out / "train_log.csv"
    new_log = not log_path.exists()
    log = open(log_path, "a", newline="")
    w = csv.writer(log)
    if new_log:
        w.writerow(["epoch", "lr", "train_loss", "val_auroc", "val_auprc", "val_f1", "composite",
                    "seconds"])

    total = a.warmup_epochs + a.epochs

    def save_last(epoch: int, finished: bool, stopped_early: bool) -> None:
        """Complete training state after every epoch, for --resume (written atomically)."""
        tmp = a.out / "last.pth.tmp"
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(), "best": best, "bad": bad,
                    "finished": finished, "stopped_early": stopped_early}, tmp)
        tmp.replace(a.out / "last.pth")

    for epoch in range(start_epoch, total):
        t0 = time.time()
        model.train()
        lr = scheduler.get_last_lr()[0]
        running = 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{total} lr {lr:.2e}")
        for x, y in pbar:
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True).unsqueeze(1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                try:
                    out = run_model(x)
                except Exception as e:  # noqa: BLE001 - compile errors surface on the first call
                    if compile_checked:
                        raise
                    no_compile_fallback(e)
                    out = run_model(x)
                compile_checked = True
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        scheduler.step()
        train_loss = running / len(train_loader)

        try:
            auroc, auprc, f1 = evaluate(run_model, val_loader, dev, metrics)
        except Exception as e:  # noqa: BLE001 - the no_grad graph is compiled separately
            if run_model is model:
                raise
            no_compile_fallback(e)
            auroc, auprc, f1 = evaluate(run_model, val_loader, dev, metrics)
        comp = 0.2 * auroc + 0.4 * auprc + 0.4 * f1
        dt = time.time() - t0
        w.writerow([epoch + 1, f"{lr:.3e}", f"{train_loss:.5f}", f"{auroc:.4f}", f"{auprc:.4f}",
                    f"{f1:.4f}", f"{comp:.4f}", f"{dt:.0f}"])
        log.flush()
        print(f"epoch {epoch + 1}: loss {train_loss:.4f}  val AUROC {auroc:.4f} AUPRC {auprc:.4f} "
              f"F1 {f1:.4f}  composite {comp:.4f}  ({dt:.0f} s)", flush=True)

        if comp > best:
            best, bad = comp, 0
            path = a.out / f"epoch_{epoch + 1:03d}.pth"
            torch.save({"epoch": epoch + 1, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(), "loss": train_loss,
                        "composite": comp, "val": {"auroc": auroc, "auprc": auprc, "f1": f1}},
                       path)
            shutil.copyfile(path, a.out / "best.pth")
            print(f"  new best -> {path}", flush=True)
        else:
            bad += 1
        stop = a.patience > 0 and bad >= a.patience
        save_last(epoch + 1, finished=stop or epoch + 1 == total, stopped_early=stop)
        if stop:
            print(f"no improvement for {a.patience} epochs: stopping", flush=True)
            break
    log.close()
    print(f"best composite {best:.4f}; best model: {a.out / 'best.pth'}")


if __name__ == "__main__":
    main()
