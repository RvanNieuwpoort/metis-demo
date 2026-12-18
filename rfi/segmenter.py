"""Inference back-ends: 512x512 normalised spectrogram -> boolean RFI mask.

Based on ``inference_axelera.py`` from the thesis code. Two independent choices
(see :func:`make_segmenter`):

``backend`` -- *what* flags the data:

- ``cnn``      the trained U-Net (default), on the device below
- ``baseline`` classical median/MAD threshold flagger (:class:`BaselineSegmenter`, no model)
- ``null``     flags nothing (:class:`NullSegmenter`)

``device`` -- *where* the CNN runs:

- ``metis``  compiled int8 model on the Axelera Metis AIPU (:class:`MetisSegmenter`)
- ``cpu``    the ONNX model on any CPU via onnxruntime (:class:`CpuSegmenter`); no GPU
             needed: ~0.1 s per 512x512 window on a laptop, a few s on the board's A53
- ``auto``   metis if the Axelera runtime and the compiled model are present, else cpu

All take ``x`` float32 (512, 512) in [-1, 1] (rows = time, columns =
frequency, see :mod:`rfi.preprocess`) and return bool (512, 512).

``python -m rfi.segmenter --help`` compares back-ends on test data and
benchmarks latency (docs/user/03-compiling.md, "Checking the compiled model").
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import time
from pathlib import Path

import numpy as np

from .config import Settings
from .preprocess import (
    SPECTROGRAM_SIZE,
    THESIS_QUANT_SCALE,
    THESIS_QUANT_ZERO,
    logit,
    quantize,
)

LOG = logging.getLogger(__name__)

# Fallbacks from the thesis' compiled model (inference_axelera.py), used only
# if the runtime does not expose quantisation info on its TensorInfo objects.
_THESIS_OUT_SCALE = 0.112619
_THESIS_OUT_ZERO = -24
_THESIS_IN_PADDING = ((0, 0), (1, 1), (1, 63), (0, 0))


class Segmenter:
    name = "base"

    def predict(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def set_threshold(self, p: float) -> None:
        self.threshold = float(p)

    def close(self) -> None:
        pass


class NullSegmenter(Segmenter):
    name = "null"

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.zeros(x.shape, bool)


class BaselineSegmenter(Segmenter):
    """Classical flagger: per-channel median over time, global MAD noise estimate.

    A pixel is flagged when it exceeds its channel's median by ``k`` robust
    standard deviations; a row (time sample) that is mostly flagged is
    flagged completely (broadband bursts).
    This is roughly what simple thresholding flaggers do and is a useful
    reference next to the CNN. ``threshold`` (0..1) is mapped onto k = 2..8.
    """

    name = "baseline"

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def predict(self, x: np.ndarray) -> np.ndarray:
        k = 2.0 + 6.0 * self.threshold
        med_f = np.median(x, axis=0, keepdims=True)  # channel baseline
        resid = x - med_f
        sigma = 1.4826 * np.median(np.abs(resid - np.median(resid))) + 1e-6
        mask = resid > k * sigma
        # broadband events: flag the whole row if most of it is already flagged
        mask |= (mask.mean(axis=1) > 0.5)[:, None]
        # empty (padding) rows are exactly -1 everywhere: never flag them
        mask &= x > -1.0 + 1e-6
        return mask


class CpuSegmenter(Segmenter):
    """The CNN on the CPU: float ONNX model via onnxruntime. Same model as on the Metis, before
    int8 compilation, so it is also the reference for checking the Metis results.

    With ``fake_quant`` (default) the input is quantised/dequantised with the thesis'
    input scale, matching what the model saw during quantisation-aware training and
    (approximately) what the Metis sees. ``threads`` limits onnxruntime's thread pool
    (0 = all cores; on the board leave a core for the SDR worker).
    """

    name = "cpu"

    def __init__(self, path: Path, threshold: float = 0.5, fake_quant: bool = True,
                 threads: int | None = None):
        import onnxruntime as ort

        if not Path(path).exists():
            raise FileNotFoundError(
                f"ONNX model {path} not found: train the model (docs/user/02-training.md) and copy "
                "mobilenet_final.onnx into models/, or use --backend baseline")
        so = ort.SessionOptions()
        # Always explicit: otherwise onnxruntime pins threads to every CPU of the machine, which
        # fails with "pthread_setaffinity_np" errors when the process may only use some of them.
        so.intra_op_num_threads = threads or len(os.sched_getaffinity(0))
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        LOG.info("CPU model %s (onnxruntime %s, threads %s)", path, ort.__version__,
                 so.intra_op_num_threads)
        self.input_name = self.sess.get_inputs()[0].name
        self.threshold = threshold
        self.fake_quant = fake_quant

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.fake_quant:
            q = quantize(x, THESIS_QUANT_SCALE, THESIS_QUANT_ZERO)
            x = (q.astype(np.float32) - THESIS_QUANT_ZERO) * THESIS_QUANT_SCALE
        logits = self.sess.run(None, {self.input_name: x[None, None].astype(np.float32)})[0]
        return logits[0, 0] > logit(self.threshold)


class MetisSegmenter(Segmenter):
    """Compiled model on the Axelera Metis AIPU via ``axelera.runtime``.

    The compiled model takes an int8 NHWC tensor, padded to the AIPU's
    alignment (the thesis model: (1, 512, 512, 1) -> (1, 514, 576, 1)), and
    returns an int8 NHWC tensor of logits (also possibly padded).

    Quantisation scale/zero-point and padding are read from the model's
    ``TensorInfo`` (``model.inputs()`` / ``model.outputs()``), because they
    change every time the model is retrained/recompiled.

    Thresholding is done in the int8 domain: with ``logit = (q - zp) * scale``
    and ``scale > 0``, ``sigmoid(logit) > p``  <=>  ``q > zp + logit(p)/scale``.
    For p = 0.5 that is simply ``q > zp``: no dequantisation, no sigmoid.
    """

    name = "metis"

    def __init__(self, model_path: Path, threshold: float = 0.5, aipu_cores: int = 1):
        try:
            from axelera.runtime import Context  # only available inside the Voyager SDK venv
        except ImportError as e:
            raise ImportError(f"--device metis: Axelera runtime not available ({e}). Run inside "
                              "the Voyager SDK venv, or use --device cpu") from e
        if not Path(model_path).exists():
            raise FileNotFoundError(f"compiled model {model_path} not found: compile it "
                                    "(docs/user/03-compiling.md), or use --device cpu")

        self._stack = contextlib.ExitStack()
        self.ctx = self._stack.enter_context(Context())
        self.model = self.ctx.load_model(str(model_path))
        in_info, out_info = self.model.inputs()[0], self.model.outputs()[0]
        batch = in_info.shape[0]
        if batch != 1:
            LOG.warning("model compiled for batch %d; this code feeds batch 1", batch)
        # One instance is plenty for this demo (a few inferences per second);
        # more cores only help the throughput benchmark.
        self.instances = []
        for _ in range(max(1, aipu_cores)):
            conn = self.ctx.device_connect(None, batch)
            self.instances.append(conn.load_model_instance(self.model, num_sub_devices=batch,
                                                           aipu_cores=batch))
        self.in_shape = tuple(in_info.shape)
        self.out_shape = tuple(out_info.shape)
        self.in_scale, self.in_zero = _qparams(in_info, THESIS_QUANT_SCALE, THESIS_QUANT_ZERO, "input")
        self.out_scale, self.out_zero = _qparams(out_info, _THESIS_OUT_SCALE, _THESIS_OUT_ZERO, "output")
        self.in_padding = _padding(in_info, _THESIS_IN_PADDING)
        self.out_padding = _padding(out_info, ((0, 0),) * len(self.out_shape))
        self.in_buf = np.full(self.in_shape, self.in_zero, np.int8)
        self.out_buf = np.zeros(self.out_shape, np.int8)
        self.threshold = threshold
        self._next = 0
        LOG.info("Metis model %s: in %s scale=%.6g zp=%d pad=%s | out %s scale=%.6g zp=%d pad=%s",
                 model_path, self.in_shape, self.in_scale, self.in_zero, self.in_padding,
                 self.out_shape, self.out_scale, self.out_zero, self.out_padding)

    def quantize_input(self, x: np.ndarray) -> np.ndarray:
        """float (512, 512) -> padded int8 NHWC input tensor."""
        q = quantize(x, self.in_scale, self.in_zero)[None, :, :, None]
        return np.pad(q, self.in_padding, mode="constant", constant_values=self.in_zero)

    def predict(self, x: np.ndarray) -> np.ndarray:
        self.in_buf[...] = self.quantize_input(x)
        inst = self.instances[self._next]
        self._next = (self._next + 1) % len(self.instances)
        inst.run([self.in_buf], [self.out_buf])
        out = self.out_buf[tuple(slice(b, (-e) if e else None) for b, e in self.out_padding)]
        q_thresh = self.out_zero + logit(self.threshold) / self.out_scale
        return out[0, :SPECTROGRAM_SIZE, :SPECTROGRAM_SIZE, 0] > q_thresh

    def close(self) -> None:
        self._stack.close()


def _qparams(info, scale_fb: float, zero_fb: int, what: str) -> tuple[float, int]:
    scale = getattr(info, "scale", None)
    zero = getattr(info, "zero_point", None)
    if scale is None or zero is None:
        LOG.warning("runtime gives no %s quantisation info; using thesis values "
                    "(check with axmodeltool!)", what)
        return scale_fb, zero_fb
    return float(scale), int(zero)


def _padding(info, fallback) -> tuple[tuple[int, int], ...]:
    pad = getattr(info, "padding", None)
    if pad is None:
        LOG.warning("runtime gives no padding info; using fallback %s", fallback)
        return tuple(tuple(p) for p in fallback)
    return tuple((int(b), int(e)) for b, e in pad)


BACKENDS = ("cnn", "baseline", "null")
DEVICES = ("auto", "metis", "cpu")
#: backend names of earlier versions / shorthands: name -> (backend, device)
ALIASES = {"metis": ("cnn", "metis"), "cpu": ("cnn", "cpu"), "onnx": ("cnn", "cpu")}


def metis_available(model_path: Path) -> tuple[bool, str]:
    """Can the CNN run on the Metis here? Returns (ok, reason)."""
    try:
        import axelera.runtime  # noqa: F401
    except ImportError:
        return False, "Axelera runtime (Voyager SDK) not installed"
    if not Path(model_path).exists():
        return False, f"compiled model {model_path} not found"
    return True, "Axelera runtime and compiled model found"


def resolve(backend: str, device: str, model_path: Path) -> tuple[str, str]:
    """Normalise (backend, device): applies aliases and resolves device "auto"."""
    if backend in ALIASES:
        backend, device = ALIASES[backend]
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r} (choose from {BACKENDS})")
    if device not in DEVICES:
        raise ValueError(f"unknown device {device!r} (choose from {DEVICES})")
    if backend == "cnn" and device == "auto":
        ok, why = metis_available(model_path)
        device = "metis" if ok else "cpu"
        LOG.info("device auto -> %s (%s)", device, why)
    return backend, device


def make_segmenter(settings: Settings) -> Segmenter:
    """Create the segmenter for ``settings.backend`` / ``settings.device``."""
    backend, device = resolve(settings.backend, settings.device, settings.model_path)
    if backend == "baseline":
        return BaselineSegmenter(settings.threshold)
    if backend == "null":
        return NullSegmenter(settings.threshold)
    if device == "metis":
        return MetisSegmenter(settings.model_path, settings.threshold, settings.aipu_cores)
    return CpuSegmenter(settings.onnx_path, settings.threshold, threads=settings.cpu_threads)


# ----------------------------------------------------------------------------
# CLI: compare back-ends / benchmark
# ----------------------------------------------------------------------------


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def main(argv: list[str] | None = None) -> None:
    from .preprocess import normalize_db

    ap = argparse.ArgumentParser(
        prog="python -m rfi.segmenter",
        description="Run back-ends on LOFAR test spectrograms: latency, agreement (IoU) "
                    "between back-ends, and agreement with the ground truth.")
    ap.add_argument("--backends", default="metis,cpu",
                    help="comma-separated list of metis, cpu, baseline, null; the first is the "
                         "reference for the agreement IoU")
    ap.add_argument("--data", type=Path, default=Path("models/replay_test.npz"),
                    help="npz with 'db' and 'mask' (from training/make_subsets.py)")
    ap.add_argument("--n", type=int, default=20, help="number of spectrograms")
    ap.add_argument("--model", type=Path, default=Path("models/rfi_unet/model.json"))
    ap.add_argument("--onnx", type=Path, default=Path("models/mobilenet_final.onnx"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--cpu-threads", type=int, default=0, help="onnxruntime threads (0 = all)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    d = np.load(a.data)
    db, gt = d["db"][: a.n].astype(np.float32), d["mask"][: a.n].astype(bool)
    if db.ndim == 4:
        db, gt = db[..., 0], gt[..., 0]
    xs = [normalize_db(x) for x in db]

    s = Settings(model_path=a.model, onnx_path=a.onnx, threshold=a.threshold,
                 cpu_threads=a.cpu_threads)
    results = {}
    for name in a.backends.split(","):
        s.backend = name.strip()  # "metis"/"cpu" are aliases for the CNN on that device
        seg = make_segmenter(s)
        seg.predict(xs[0])  # warm-up
        t, masks = [], []
        for x in xs:
            t0 = time.perf_counter()
            masks.append(seg.predict(x))
            t.append(time.perf_counter() - t0)
        seg.close()
        results[s.backend] = masks
        iou_gt = np.mean([_iou(m, g) for m, g in zip(masks, gt)])
        print(f"{s.backend:9s} latency mean {1e3 * np.mean(t):7.2f} ms  p99 "
              f"{1e3 * np.percentile(t, 99):7.2f} ms  ({1 / np.mean(t):6.1f} /s)  "
              f"IoU vs ground truth {iou_gt:.3f}  flagged {100 * np.mean(masks):.1f}%")
    names = list(results)
    for other in names[1:]:
        iou = np.mean([_iou(m, o) for m, o in zip(results[names[0]], results[other])])
        print(f"agreement {names[0]} vs {other}: mean IoU {iou:.3f}")


if __name__ == "__main__":
    main()
