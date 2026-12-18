"""The processing process: source -> rolling 512x512 buffer -> segmenter -> ZMQ PUB.

Successor of the main loop of ``inference_axelera.py`` in the thesis code.

Process/thread layout (docs/dev/architecture.md)::

    SdrWorker process  --mp.Queue-->  this process  --ZMQ PUB :5080-->  web server / OpenCV viewer
                       <--mp.Queue--  (control)     <--ZMQ REP :5081--  web server / OpenCV viewer

The SDR (USB reads + FFTs) runs in its own process so its CPU load does not
stall inference and vice versa. This process keeps a rolling window of the last
512 rows per mode, runs the model on the whole window every ``infer_stride``
new rows and publishes the masks of the new rows only. Every row is thus
classified with up to 511 rows of history as context, exactly like the
512x512 training patches.

Replay is the exception: its spectrograms are separate observations, and a window spanning
two of them would show the model an artificial jump at the join. The replay source sends each
spectrogram whole, one ahead of playback, and the model classifies it once as one 512x512
input (as in training); the rows then get their mask from that result.

Inference runs in a background thread (one job at a time) so that a slow
model -- the CNN on a CPU takes 0.1-3 s per window -- never blocks control
requests or the intake of new rows. Rows that arrive while the model is busy
are simply included in the next job, so the effective stride adapts to the
speed of the device.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import logging
import multiprocessing as mp
import queue
import signal
import time
from pathlib import Path

import numpy as np
import zmq

from . import protocol
from .config import Settings
from .preprocess import SPECTROGRAM_SIZE, db_to_display, normalize_db
from .sdr_source import Rows, worker_main
from .segmenter import BACKENDS, DEVICES, Segmenter, make_segmenter

LOG = logging.getLogger("rfi.pipeline")

# keys of a "params" command handled by this process; all others go to the source
PIPELINE_PARAMS = {"threshold", "infer_stride"}


class RollingBuffer:
    """The last 512 normalised rows (time x frequency) fed to the model."""

    def __init__(self, size: int = SPECTROGRAM_SIZE):
        self.size = size
        self.x = np.full((size, size), -1.0, np.float32)
        self.filled = 0

    def reset(self) -> None:
        self.x[:] = -1.0
        self.filled = 0

    def push(self, rows: np.ndarray) -> None:
        n = min(len(rows), self.size)
        self.x = np.roll(self.x, -n, axis=0)
        self.x[-n:] = rows[-n:]
        self.filled = min(self.size, self.filled + n)

    def view(self) -> np.ndarray:
        """Model input. While the window is not yet full (just after start/retune),
        the empty part is filled by repeating the rows received so far, so the
        model sees realistic texture instead of an artificial constant block
        with a sharp edge (which both the CNN and the baseline flagger would
        react to)."""
        if self.filled == 0 or self.filled >= self.size:
            return self.x
        v = self.x.copy()
        have = self.x[self.size - self.filled:]
        missing = self.size - self.filled
        reps = -(-missing // self.filled)  # ceil
        v[:missing] = np.tile(have, (reps, 1))[-missing:]
        return v


class Pipeline:
    def __init__(self, settings: Settings, segmenter: Segmenter | None = None):
        self.s = settings
        # model first: if it cannot be loaded, fail before the SDR worker is started
        self.segmenter: Segmenter = segmenter or make_segmenter(settings)
        LOG.info("segmenter: %s", self.segmenter.name)

        ctx = mp.get_context("spawn")
        self.out_q = ctx.Queue(maxsize=64)
        self.ctrl_q = ctx.Queue()
        self.worker = ctx.Process(target=worker_main, args=(settings, self.out_q, self.ctrl_q),
                                  name="sdr-worker", daemon=True)
        self.worker.start()
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1,
                                                              thread_name_prefix="infer")
        self.job: concurrent.futures.Future | None = None
        self.job_meta: dict | None = None

        self.zctx = zmq.Context.instance()
        self.pub = self.zctx.socket(zmq.PUB)
        self.pub.setsockopt(zmq.SNDHWM, 50)  # slow subscribers lose batches, we never block
        self.pub.bind(f"tcp://{settings.bind_host}:{settings.data_port}")
        self.rep = self.zctx.socket(zmq.REP)
        self.rep.bind(f"tcp://{settings.bind_host}:{settings.control_port}")

        self.buffer = RollingBuffer()
        self.epoch = -1
        self.mode = settings.mode
        self.row_id = 0
        # rows received but not yet published: (power uint8, gt bool|None, meta Rows)
        self.pending_power: list[np.ndarray] = []
        self.pending_gt: list[np.ndarray] = []
        self.pending_meta: Rows | None = None
        self.n_pending = 0
        self.pending_parts: list[tuple[int | None, int, int]] = []  # (segment, first row, n)
        # replay: whole spectrograms (normalised) waiting for / kept for their mask, and masks
        self.seg_patches: dict[int, np.ndarray] = {}
        self.seg_masks: dict[int, np.ndarray] = {}
        self.mask_gen = 0  # bumped when the threshold changes: older segment results are stale
        self._t_pub = time.monotonic()
        self.source_state: dict = {}
        self.error: str | None = None
        self.stats = {"rows_per_s": 0.0, "infer_ms": 0.0, "infer_per_s": 0.0, "dropped": 0,
                      "flagged_pct": 0.0}
        self._row_times: collections.deque = collections.deque()
        self._t_infer = time.monotonic()
        self.running = True

    # -- control ----------------------------------------------------------------
    def handle_control(self) -> None:
        while self.rep.poll(0):
            try:
                req = json.loads(self.rep.recv())
                reply = self.command(req)
            except Exception as e:  # noqa: BLE001 - always answer a REQ
                LOG.exception("bad control request")
                reply = {"ok": False, "error": str(e)}
            self.rep.send(json.dumps(reply).encode())

    def command(self, req: dict) -> dict:
        cmd = req.get("cmd")
        if cmd in ("ping", "state", "stats"):
            return {"ok": True, **self.state()}
        if cmd == "mode":
            modes = self.source_state.get("modes", [])
            if req.get("mode") not in modes:
                return {"ok": False, "error": f"mode must be one of {modes}"}
            self.ctrl_q.put(req)
            return {"ok": True}
        if cmd == "tune":
            f = float(req["center_hz"])
            if not 24e6 <= f <= 1766e6:
                return {"ok": False, "error": "center_hz must be within 24..1766 MHz"}
            if not self.source_state.get("tunable", False):
                return {"ok": False, "error": "this source cannot be tuned"}
            self.ctrl_q.put({"cmd": "tune", "center_hz": f})
            return {"ok": True}
        if cmd == "params":
            local = {k: v for k, v in req.items() if k in PIPELINE_PARAMS}
            if "threshold" in local:
                self.s.threshold = float(np.clip(local["threshold"], 0.01, 0.99))
                self.segmenter.set_threshold(self.s.threshold)
                self.seg_masks.clear()  # replay: classify the kept spectrograms again
                self.mask_gen += 1
            if "infer_stride" in local:
                self.s.infer_stride = int(np.clip(local["infer_stride"], 1, SPECTROGRAM_SIZE))
            remote = {k: v for k, v in req.items() if k not in PIPELINE_PARAMS}
            if len(remote) > 1:  # more than just "cmd"
                self.ctrl_q.put(remote)
            return {"ok": True}
        return {"ok": False, "error": f"unknown command {cmd!r}"}

    def state(self) -> dict:
        return {
            "source": self.s.source,
            "backend": self.segmenter.name,  # "metis" | "cpu" | "baseline" | "null"
            "busy": self.job is not None,
            "threshold": self.s.threshold,
            "infer_stride": self.s.infer_stride,
            "source_state": self.source_state,
            "stats": self.stats,
            "error": self.error,
        }

    # -- data -------------------------------------------------------------------
    def on_rows(self, rows: Rows) -> None:
        if rows.epoch != self.epoch or rows.mode != self.mode:
            # retune / mode switch: old history is meaningless for the new view
            self.epoch, self.mode = rows.epoch, rows.mode
            self.buffer.reset()
            self._clear_pending()
            self._row_times.clear()
            self.seg_patches.clear()
            self.seg_masks.clear()
        n = rows.db.shape[0]
        for seg, patch in rows.patches:
            self.seg_patches[seg] = normalize_db(patch)
        if rows.segment is None:
            self.buffer.push(normalize_db(rows.db))
        self.pending_parts.append((rows.segment, rows.segment_row, n))
        self.pending_power.append(db_to_display(rows.db))
        if rows.gt is not None:
            self.pending_gt.append(rows.gt)
        self.pending_meta = rows
        self.n_pending += n
        # row rate over a sliding window of source timestamps (robust to bursty queue draining)
        self._row_times.append((rows.ts, n))
        while len(self._row_times) > 2 and rows.ts - self._row_times[0][0] > 5.0:
            self._row_times.popleft()
        span = rows.ts - self._row_times[0][0]
        if span > 0:
            self.stats["rows_per_s"] = sum(k for _, k in list(self._row_times)[1:]) / span
        self.error = None

    def _clear_pending(self) -> None:
        self.pending_power, self.pending_gt, self.n_pending = [], [], 0
        self.pending_parts = []

    def maybe_infer(self) -> None:
        """Start an inference job when enough new rows are pending and the model is idle."""
        if self.seg_patches:
            self._infer_segments()
            return
        if self.job is not None or self.n_pending == 0:
            return
        stride = 1 if self.mode == "sweep" else self.s.infer_stride
        stale = time.monotonic() - self._t_infer > 0.5  # slow sources: don't hold rows back
        if self.n_pending < stride and not stale:
            return
        power = np.concatenate(self.pending_power)
        gt = np.concatenate(self.pending_gt) if self.pending_gt else None
        n = min(len(power), SPECTROGRAM_SIZE)
        if len(power) > n:
            self.stats["dropped"] += len(power) - n
        meta = self.pending_meta
        # the pending rows are the newest n rows of this snapshot of the window
        x = self.buffer.view().copy()
        self.job_meta = {
            "kind": "window",
            "power": power[-n:], "gt": gt[-n:] if gt is not None and len(gt) >= n else None,
            "n": n, "meta": meta, "epoch": self.epoch, "filled": self.buffer.filled,
        }
        self._clear_pending()
        self.job = self.executor.submit(self._timed_predict, x)

    def _infer_segments(self) -> None:
        """Replay: publish the pending rows once their spectrogram's mask is known, and
        classify the next whole spectrogram that has no mask yet."""
        stride = self.s.infer_stride
        stale = time.monotonic() - self._t_pub > 0.5
        if (self.n_pending and (self.n_pending >= stride or stale)
                and all(seg in self.seg_masks for seg, _, _ in self.pending_parts)):
            mask = np.concatenate([self.seg_masks[seg][r0:r0 + n]
                                   for seg, r0, n in self.pending_parts])
            power = np.concatenate(self.pending_power)
            gt = np.concatenate(self.pending_gt) if self.pending_gt else None
            meta, current = self.pending_meta, self.pending_parts[-1][0]
            self._clear_pending()
            self._publish(power, mask, gt, meta, filled=SPECTROGRAM_SIZE)
            for d in (self.seg_patches, self.seg_masks):  # finished spectrograms
                for seg in [s for s in d if s < current]:
                    del d[seg]
        if self.job is None:
            todo = sorted(s for s in self.seg_patches if s not in self.seg_masks)
            if todo:
                self.job_meta = {"kind": "segment", "segment": todo[0], "epoch": self.epoch,
                                 "gen": self.mask_gen}
                self.job = self.executor.submit(self._timed_predict, self.seg_patches[todo[0]])

    def _timed_predict(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        mask = self.segmenter.predict(x)
        return mask, time.perf_counter() - t0

    def collect(self) -> None:
        """Publish the result of a finished inference job (main thread: ZMQ is not thread-safe)."""
        if self.job is None or not self.job.done():
            return
        job, jm = self.job, self.job_meta
        self.job, self.job_meta = None, None
        try:
            mask, infer_s = job.result()
        except Exception as e:  # noqa: BLE001 - keep running, report in the UI
            LOG.exception("inference failed")
            self.error = f"inference failed: {e}"
            return
        if jm["epoch"] != self.epoch:
            return  # retuned while the model was running: these rows are obsolete
        now = time.monotonic()
        self.stats["infer_ms"] = _ema(self.stats["infer_ms"], 1e3 * infer_s, 0.2)
        self.stats["infer_per_s"] = _ema(self.stats["infer_per_s"],
                                         1.0 / max(now - self._t_infer, 1e-3), 0.2)
        self._t_infer = now
        if jm["kind"] == "segment":
            if jm["gen"] == self.mask_gen and jm["segment"] in self.seg_patches:
                self.seg_masks[jm["segment"]] = mask
            return
        n = jm["n"]
        self._publish(jm["power"], mask[-n:], jm["gt"], jm["meta"], jm["filled"])

    def _publish(self, power, mask, gt, meta: Rows, filled: int) -> None:
        self.stats["flagged_pct"] = float(100.0 * mask.mean())
        batch = protocol.Batch(
            row_id=self.row_id, mode=meta.mode, f_start=meta.f_start, f_step=meta.f_step,
            epoch=meta.epoch, ts=meta.ts, power=power, mask=mask, gt=gt,
            stats={**self.stats, "backend": self.segmenter.name, "source": self.s.source,
                   "db_offset": round(meta.db_offset, 2), "filled": filled},
        )
        self.pub.send_multipart(protocol.encode(batch))
        self.row_id += len(power)
        self._t_pub = time.monotonic()

    def run(self) -> None:
        LOG.info("publishing on tcp://%s:%d, control on :%d", self.s.bind_host, self.s.data_port,
                 self.s.control_port)
        while self.running:
            self.handle_control()
            try:
                kind, payload = self.out_q.get(timeout=0.02)
            except queue.Empty:
                kind = None
            if kind == "rows":
                self.on_rows(payload)
                # drain whatever else is ready before running the model once
                while True:
                    try:
                        kind, payload = self.out_q.get_nowait()
                    except queue.Empty:
                        break
                    if kind == "rows":
                        self.on_rows(payload)
                    else:
                        self._on_msg(kind, payload)
            elif kind is not None:
                self._on_msg(kind, payload)
            self.collect()
            self.maybe_infer()
            if not self.worker.is_alive():
                LOG.error("SDR worker died (exit code %s)", self.worker.exitcode)
                self.error = "SDR worker process died; see logs"
                time.sleep(1)

    def _on_msg(self, kind: str, payload) -> None:
        if kind == "state":
            self.source_state = payload
        elif kind == "error":
            self.error = payload
            LOG.warning(payload)

    def close(self) -> None:
        self.running = False
        try:
            self.ctrl_q.put({"cmd": "quit"})
            self.worker.join(timeout=3)
        finally:
            if self.worker.is_alive():
                self.worker.terminate()
            self.executor.shutdown(wait=True)
            self.segmenter.close()
            self.pub.close(0)
            self.rep.close(0)


def _ema(old: float, new: float, a: float) -> float:
    return new if old == 0 else (1 - a) * old + a * new


def build_parser() -> argparse.ArgumentParser:
    d = Settings()
    ap = argparse.ArgumentParser(
        prog="python -m rfi.pipeline",
        description="RFI pipeline: SDR/replay source -> segmentation -> ZMQ stream "
                    f"(data :{d.data_port}, control :{d.control_port}).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--source", default=d.source, choices=["rtl", "synthetic", "replay", "iq"],
                    help="rtl=live dongle, synthetic=simulated scene, replay=LOFAR test data, "
                         "iq=recorded IQ file")
    ap.add_argument("--mode", default=d.mode, choices=["sweep", "zoom"], help="initial mode")
    ap.add_argument("--device", default=d.device, choices=list(DEVICES),
                    help="where the CNN runs: metis (AIPU), cpu (onnxruntime, any machine) or "
                         "auto (metis if the Axelera runtime and compiled model exist, else cpu)")
    ap.add_argument("--backend", default=d.backend, choices=list(BACKENDS),
                    help="what flags the data: cnn (trained model, runs on --device), "
                         "baseline (classical threshold flagger, no model needed) or null")
    ap.add_argument("--model", type=Path, default=d.model_path,
                    help="compiled Metis model.json (device metis)")
    ap.add_argument("--onnx", type=Path, default=d.onnx_path, help="ONNX model (device cpu)")
    ap.add_argument("--cpu-threads", type=int, default=d.cpu_threads,
                    help="onnxruntime threads for device cpu (0 = all cores)")
    ap.add_argument("--replay-path", type=Path, default=None,
                    help="replay: npz (default models/replay_test.npz); iq: .npy capture")
    ap.add_argument("--replay-rate", type=float, default=d.replay_rate,
                    help="rows/s for replay and synthetic zoom")
    ap.add_argument("--center", type=float, default=d.sdr.zoom_center_hz,
                    help="zoom centre frequency (Hz)")
    ap.add_argument("--sweep-start", type=float, default=d.sdr.sweep_start_hz, help="Hz")
    ap.add_argument("--sweep-stop", type=float, default=d.sdr.sweep_stop_hz, help="Hz")
    ap.add_argument("--gain", default=str(d.sdr.gain), help="tuner gain in dB or 'auto'")
    ap.add_argument("--zoom-avg", type=int, default=d.sdr.zoom_avg,
                    help="FFTs averaged per zoom row")
    ap.add_argument("--zoom-offset", type=float, default=d.zoom.db_offset,
                    help="dB offset RTL->model domain in zoom mode (when auto-level is off)")
    ap.add_argument("--sweep-offset", type=float, default=d.sweep.db_offset,
                    help="dB offset in sweep mode (when auto-level is off)")
    ap.add_argument("--no-zoom-auto-level", action="store_true",
                    help="use the fixed zoom offset instead of auto-levelling")
    ap.add_argument("--no-sweep-auto-level", action="store_true",
                    help="use the fixed sweep offset instead of auto-levelling")
    ap.add_argument("--level-target", type=float, default=d.zoom.auto_target_db,
                    help="auto-level: noise floor in the model's dB domain (LOFAR training data: ~61)")
    ap.add_argument("--threshold", type=float, default=d.threshold, help="flagging probability")
    ap.add_argument("--infer-stride", type=int, default=d.infer_stride,
                    help="zoom: run the model every N new rows")
    ap.add_argument("--aipu-cores", type=int, default=d.aipu_cores)
    ap.add_argument("--bind", default=d.bind_host, help="interface for the ZMQ sockets")
    ap.add_argument("--data-port", type=int, default=d.data_port)
    ap.add_argument("--control-port", type=int, default=d.control_port)
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap


def settings_from_args(a: argparse.Namespace) -> Settings:
    s = Settings(source=a.source, mode=a.mode, backend=a.backend, device=a.device,
                 model_path=a.model, onnx_path=a.onnx, cpu_threads=a.cpu_threads,
                 replay_path=a.replay_path, replay_rate=a.replay_rate,
                 threshold=a.threshold, infer_stride=a.infer_stride, aipu_cores=a.aipu_cores,
                 bind_host=a.bind, data_port=a.data_port, control_port=a.control_port)
    s.sdr.zoom_center_hz = a.center
    s.sdr.sweep_start_hz = a.sweep_start
    s.sdr.sweep_stop_hz = a.sweep_stop
    s.sdr.gain = "auto" if a.gain == "auto" else float(a.gain)
    s.sdr.zoom_avg = a.zoom_avg
    s.zoom.db_offset = a.zoom_offset
    s.sweep.db_offset = a.sweep_offset
    s.zoom.auto_level = not a.no_zoom_auto_level
    s.sweep.auto_level = not a.no_sweep_auto_level
    s.zoom.auto_target_db = s.sweep.auto_target_db = a.level_target
    return s


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        p = Pipeline(settings_from_args(a))
    except (FileNotFoundError, ImportError, ValueError) as e:
        LOG.error("%s", e)
        raise SystemExit(2) from None

    def stop(*_):
        p.running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        p.run()
    finally:
        p.close()
        LOG.info("stopped")


if __name__ == "__main__":
    main()
