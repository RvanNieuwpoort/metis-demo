"""Data sources producing spectrogram rows, and the worker process that runs them.

Based on ``data_gen.py`` from the thesis code (``RTL`` -> :class:`RtlSource`
zoom mode, ``Data`` -> :class:`ReplaySource`).

Every source returns :class:`Rows`: model-domain dB values (i.e. *after* the
RTL->LOFAR level offset, *before* the 43..90 dB clip), plus frequency metadata.

Sources
-------
- :class:`RtlSource`        live RTL-SDR, "zoom" (one 2.4 MHz window) or "sweep" (24-240 MHz)
- :class:`SyntheticSource`  simulated RFI scene with ground truth, no hardware needed
- :class:`ReplaySource`     LOFAR test spectrograms (``models/replay_test.npz``) with ground truth
- ``RtlSource(sdr=IqFileSdr(...))``  a recorded IQ file played back through the zoom DSP

Run ``python -m rfi.sdr_source --help`` for a hardware check / IQ recorder.
"""

from __future__ import annotations

import argparse
import logging
import math
import queue
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import dsp
from .config import ModeParams, SdrParams, Settings
from .preprocess import LOFAR_NOISE_FLOOR_DB, SPECTROGRAM_SIZE, power_to_db

LOG = logging.getLogger(__name__)


@dataclass
class Rows:
    """A block of consecutive spectrogram rows (oldest first)."""

    db: np.ndarray  # float32 (n, width), model-domain dB
    mode: str
    f_start: float
    f_step: float
    epoch: int
    ts: float
    gt: np.ndarray | None = None  # bool (n, width) ground truth, if known
    db_offset: float = 0.0  # level offset in use (for the UI)
    #: replay: the separate spectrogram (counted from 0, not wrapped) these rows belong to, and
    #: the index of the first row in it. The pipeline then classifies whole spectrograms.
    segment: int | None = None
    segment_row: int = 0
    #: replay: whole spectrograms (segment, model-domain dB 512x512) to classify, sent ahead
    patches: list = field(default_factory=list)


class Source:
    """Interface of all sources."""

    mode: str = "zoom"
    modes: tuple[str, ...] = ("zoom",)
    epoch: int = 0

    def read(self) -> Rows | None:
        """Return the next rows; may block briefly, returns None if nothing is ready yet."""
        raise NotImplementedError

    def command(self, cmd: dict) -> None:
        """Apply a control command: {"cmd": "mode"|"tune"|"params", ...}."""

    def state(self) -> dict:
        return {"mode": self.mode, "modes": list(self.modes), "epoch": self.epoch}

    def close(self) -> None:
        pass

    def _bump_epoch(self) -> None:
        self.epoch += 1


# ----------------------------------------------------------------------------
# RTL-SDR
# ----------------------------------------------------------------------------


class IqFileSdr:
    """Stand-in for ``rtlsdr.RtlSdr`` that plays a recorded complex IQ ``.npy`` file in real time.

    Record one with ``python -m rfi.sdr_source --record capture.npy --fc 100e6``.
    """

    def __init__(self, path: Path, sample_rate: float = 2.4e6, center_freq: float = 100e6):
        self.data = np.load(path, mmap_mode="r")
        if not np.iscomplexobj(self.data):
            raise ValueError(f"{path}: expected complex IQ samples")
        self.sample_rate = sample_rate
        self.center_freq = center_freq
        self.gain = 0.0
        self.freq_correction = 0
        self.pos = 0
        self._t_next = time.monotonic()

    def read_samples(self, n: int) -> np.ndarray:
        out = np.empty(n, np.complex64)
        got = 0
        while got < n:
            take = min(n - got, len(self.data) - self.pos)
            out[got:got + take] = self.data[self.pos:self.pos + take]
            got += take
            self.pos = (self.pos + take) % len(self.data)
        # pace like real hardware
        self._t_next = max(self._t_next, time.monotonic() - 0.5) + n / self.sample_rate
        delay = self._t_next - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        return out

    def close(self) -> None:
        pass


def open_rtlsdr(p: SdrParams):
    """Open the first RTL-SDR dongle and apply the static settings."""
    from rtlsdr import RtlSdr  # imported lazily: not needed for the other sources

    sdr = RtlSdr()
    sdr.sample_rate = p.sample_rate
    sdr.center_freq = p.zoom_center_hz
    if p.ppm:
        sdr.freq_correction = p.ppm
    sdr.gain = p.gain
    return sdr


class RtlSource(Source):
    """Live RTL-SDR source with two modes.

    zoom
        Continuous capture of one ``sample_rate`` wide window around
        ``zoom_center_hz``; every row averages ``zoom_avg`` Hann-windowed FFTs
        of ``nfft`` points (2.4 MS/s, 512, 48 -> ~98 rows/s, 4.7 kHz channels).
    sweep
        Hops across [sweep_start_hz, sweep_stop_hz] keeping the central
        ``sweep_keep`` of each hop and rebins to ``nfft`` output channels
        (~120 hops, ~0.42 MHz channels, ~1-3 s per row). Hops are processed a
        few at a time so control commands are not blocked during a sweep.
    """

    modes = ("sweep", "zoom")

    def __init__(self, settings: Settings, sdr=None):
        self.p = settings.sdr
        self.sdr = sdr if sdr is not None else open_rtlsdr(self.p)
        self.is_file = isinstance(self.sdr, IqFileSdr)
        self.modes = ("zoom",) if self.is_file else ("sweep", "zoom")
        self.mode = "zoom" if self.is_file else settings.mode
        self.levels = {
            "zoom": _level(settings.zoom),
            "sweep": _level(settings.sweep),
        }
        self.epoch = 0
        self._sweep_reset()
        self._apply_tuning()

    # -- control --------------------------------------------------------------
    def command(self, cmd: dict) -> None:
        c = cmd.get("cmd")
        if c == "mode" and cmd.get("mode") in self.modes and cmd["mode"] != self.mode:
            self.mode = cmd["mode"]
            self._bump_epoch()
            self._apply_tuning()
        elif c == "tune" and not self.is_file:
            self.p.zoom_center_hz = float(cmd["center_hz"])
            self.mode = "zoom"
            self._bump_epoch()
            self._apply_tuning()
        elif c == "params":
            if "gain" in cmd:
                g = cmd["gain"]
                self.p.gain = "auto" if g == "auto" else float(g)
                self.sdr.gain = self.p.gain
                self.levels[self.mode].reset()
            if "zoom_avg" in cmd:
                self.p.zoom_avg = max(1, int(cmd["zoom_avg"]))
            _update_level(self.levels[self.mode], cmd)

    def state(self) -> dict:
        lv = self.levels[self.mode]
        return {
            **super().state(),
            "tunable": not self.is_file,
            "center_hz": self.p.zoom_center_hz,
            "gain": self.p.gain,
            "db_offset": lv.db_offset,
            "auto_level": lv.auto_level,
            "auto_target_db": lv.auto_target_db,
            "sweep_start_hz": self.p.sweep_start_hz,
            "sweep_stop_hz": self.p.sweep_stop_hz,
            "zoom_avg": self.p.zoom_avg,
        }

    def _apply_tuning(self) -> None:
        self.levels[self.mode].reset()
        if self.mode == "zoom":
            self.sdr.center_freq = self.p.zoom_center_hz
            # flush samples captured at the old frequency
            self.sdr.read_samples(self.p.sweep_settle_samples)
        else:
            self._sweep_reset()

    # -- data -----------------------------------------------------------------
    def read(self) -> Rows | None:
        return self._read_zoom() if self.mode == "zoom" else self._read_sweep()

    def _read_zoom(self) -> Rows:
        p = self.p
        per_row = p.nfft * p.zoom_avg
        # ~50 ms of samples per USB read: fewer, larger reads are cheaper
        rows_per_read = max(1, round(0.05 * p.sample_rate / per_row))
        samples = self.sdr.read_samples(per_row * rows_per_read)
        power = dsp.psd_rows(samples, p.nfft, p.zoom_avg)
        if p.dc_fix:
            dsp.fix_dc(power)
        lv = self.levels["zoom"]
        db = lv.apply(power_to_db(power))
        return Rows(db=db, mode="zoom", f_start=p.zoom_center_hz - p.sample_rate / 2,
                    f_step=p.sample_rate / p.nfft, epoch=self.epoch, ts=time.time(),
                    db_offset=lv.db_offset)

    def _sweep_reset(self) -> None:
        self._centers = dsp.hop_centers(self.p.sweep_start_hz, self.p.sweep_stop_hz,
                                        self.p.sample_rate, self.p.sweep_keep)
        self._hop = 0
        self._hops: list[tuple[float, np.ndarray]] = []

    def _read_sweep(self, hops_per_call: int = 8) -> Rows | None:
        p = self.p
        n = p.nfft * p.sweep_avg
        for _ in range(hops_per_call):
            fc = float(self._centers[self._hop])
            self.sdr.center_freq = fc
            samples = self.sdr.read_samples(p.sweep_settle_samples + n)[p.sweep_settle_samples:]
            power = dsp.psd(samples, p.nfft)
            if p.dc_fix:
                dsp.fix_dc(power)
            self._hops.append((fc, power))
            self._hop += 1
            if self._hop == len(self._centers):
                break
        if self._hop < len(self._centers):
            return None
        row = dsp.stitch_sweep(self._hops, p.sample_rate, p.sweep_keep, p.sweep_start_hz,
                               p.sweep_stop_hz, p.nfft, p.sweep_rebin)
        self._hop = 0
        self._hops = []
        lv = self.levels["sweep"]
        db = lv.apply(power_to_db(row)[None, :])
        return Rows(db=db, mode="sweep", f_start=p.sweep_start_hz,
                    f_step=(p.sweep_stop_hz - p.sweep_start_hz) / p.nfft, epoch=self.epoch,
                    ts=time.time(), db_offset=lv.db_offset)

    def close(self) -> None:
        try:
            self.sdr.close()
        except Exception:  # noqa: BLE001 - best effort on shutdown
            pass


def _level(mp: ModeParams) -> dsp.LevelControl:
    return dsp.LevelControl(mp.db_offset, mp.auto_level, mp.auto_target_db)


def _update_level(lv: dsp.LevelControl, cmd: dict) -> None:
    lv.update(db_offset=cmd.get("db_offset"), auto_level=cmd.get("auto_level"),
              auto_target_db=cmd.get("auto_target_db"))


# ----------------------------------------------------------------------------
# Synthetic scene (no hardware)
# ----------------------------------------------------------------------------


@dataclass
class Emitter:
    """One simulated transmitter. Levels are in model-domain dB per ~5 kHz channel."""

    f_hz: float
    width_hz: float
    level_db: float
    mean_on_s: float = math.inf  # inf -> always on
    mean_off_s: float = 0.0
    drift_hz_s: float = 0.0
    on: bool = True


class SyntheticSource(Source):
    """A simulated 24-240 MHz radio environment with exact ground-truth masks.

    Lets you run and develop the whole demo without SDR, Metis or dataset. The
    scene contains FM broadcast, DAB blocks, intermittent airband and amateur
    traffic, some CW carriers, a drifting carrier and broadband impulses. Both
    "sweep" and "zoom" views are rendered from the same emitters, so zooming
    into the FM band in the sweep shows FM stations.
    """

    modes = ("sweep", "zoom")

    def __init__(self, settings: Settings, seed: int = 1):
        self.p = settings.sdr
        self.mode = settings.mode
        self.rate = settings.replay_rate
        self.sweep_rate = 1.0  # rows/s in sweep mode
        self.floor_db = LOFAR_NOISE_FLOOR_DB  # where auto-level would put a real receiver
        self.epoch = 0
        self.rng = np.random.default_rng(seed)
        self.emitters = self._make_scene()
        self.t = 0.0
        self._t_next = time.monotonic()
        self.levels = {"zoom": dsp.LevelControl(0.0), "sweep": dsp.LevelControl(0.0)}

    def _make_scene(self) -> list[Emitter]:
        r = self.rng
        em: list[Emitter] = []
        for f in np.arange(88.1e6, 108e6, 0.4e6):  # FM broadcast
            if r.random() < 0.55:
                em.append(Emitter(f + r.choice([0, 0.1e6]), 180e3, r.uniform(12, 30)))
        for f in (174.928e6, 178.352e6, 188.928e6, 195.936e6, 202.928e6, 206.352e6, 223.936e6):
            em.append(Emitter(f, 1.536e6, r.uniform(8, 16)))  # DAB blocks
        for _ in range(12):  # airband AM voice, intermittent
            em.append(Emitter(r.uniform(118e6, 137e6), 8e3, r.uniform(10, 25),
                              mean_on_s=r.uniform(1, 4), mean_off_s=r.uniform(2, 15), on=False))
        for _ in range(6):  # 2 m amateur / PMR-like FM, intermittent
            em.append(Emitter(r.uniform(144e6, 146e6), 12e3, r.uniform(10, 25),
                              mean_on_s=r.uniform(2, 8), mean_off_s=r.uniform(3, 20), on=False))
        for _ in range(25):  # CW carriers anywhere
            em.append(Emitter(r.uniform(24e6, 240e6), 1e3, r.uniform(6, 20)))
        em.append(Emitter(99.6e6, 2e3, 15, drift_hz_s=2e3))  # drifting carrier near FM
        em.append(Emitter(150.5e6, 1e3, 18, drift_hz_s=-500))
        return em

    def command(self, cmd: dict) -> None:
        c = cmd.get("cmd")
        if c == "mode" and cmd.get("mode") in self.modes and cmd["mode"] != self.mode:
            self.mode = cmd["mode"]
            self._bump_epoch()
        elif c == "tune":
            self.p.zoom_center_hz = float(cmd["center_hz"])
            self.mode = "zoom"
            self._bump_epoch()
        elif c == "params":
            _update_level(self.levels[self.mode], cmd)

    def state(self) -> dict:
        lv = self.levels[self.mode]
        return {**super().state(), "tunable": True, "center_hz": self.p.zoom_center_hz, "gain": "n/a",
                "db_offset": lv.db_offset, "auto_level": lv.auto_level,
                "auto_target_db": lv.auto_target_db, "sweep_start_hz": self.p.sweep_start_hz,
                "sweep_stop_hz": self.p.sweep_stop_hz}

    def _grid(self) -> tuple[float, float, int]:
        n = self.p.nfft
        if self.mode == "sweep":
            return self.p.sweep_start_hz, (self.p.sweep_stop_hz - self.p.sweep_start_hz) / n, n
        return self.p.zoom_center_hz - self.p.sample_rate / 2, self.p.sample_rate / n, n

    def _step(self, dt: float) -> None:
        r = self.rng
        for e in self.emitters:
            if math.isfinite(e.mean_on_s):
                mean = e.mean_on_s if e.on else e.mean_off_s
                if r.random() < dt / max(mean, 1e-3):
                    e.on = not e.on
            if e.drift_hz_s:
                e.f_hz += e.drift_hz_s * dt
                if not 24e6 < e.f_hz < 240e6:
                    e.drift_hz_s = -e.drift_hz_s

    def _row(self, f_start: float, f_step: float, n: int, avg: int) -> tuple[np.ndarray, np.ndarray]:
        r = self.rng
        lo = f_start + f_step * np.arange(n)
        hi = lo + f_step
        floor = 10 ** (self.floor_db / 10)
        # averaged |FFT|^2 of noise: Gamma(avg, 1/avg) distributed
        noise = floor * r.gamma(avg, 1.0 / avg, n)
        sig = np.zeros(n)
        for e in self.emitters:
            if not e.on:
                continue
            elo, ehi = e.f_hz - e.width_hz / 2, e.f_hz + e.width_hz / 2
            if ehi < lo[0] or elo > hi[-1]:
                continue
            overlap = np.clip(np.minimum(hi, ehi) - np.maximum(lo, elo), 0, None)
            frac = overlap / min(f_step, e.width_hz)
            fade = 10 ** (r.normal(0, 0.5) / 10)  # slow-ish scintillation
            sig += floor * 10 ** (e.level_db / 10) * np.clip(frac, 0, 1) * fade
        if r.random() < (0.02 if self.mode == "zoom" else 0.08):  # broadband impulse
            if self.mode == "zoom":
                sl = slice(0, n)
            else:
                a = r.integers(0, n - 16)
                sl = slice(a, a + r.integers(4, 16))
            sig[sl] += floor * 10 ** (r.uniform(4, 12) / 10)
        db = power_to_db(noise + sig)
        gt = sig > 0.5 * floor  # RFI where the injected power exceeds -3 dB SNR
        return db, gt

    def read(self) -> Rows | None:
        rate = self.sweep_rate if self.mode == "sweep" else self.rate
        n_rows = 1 if self.mode == "sweep" else min(64, max(1, int(rate * 0.05)))
        self._t_next = max(self._t_next, time.monotonic() - 0.5) + n_rows / rate
        delay = self._t_next - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        f_start, f_step, n = self._grid()
        avg = self.p.sweep_avg if self.mode == "sweep" else self.p.zoom_avg
        dbs, gts = [], []
        for _ in range(n_rows):
            self._step(1.0 / rate)
            db, gt = self._row(f_start, f_step, n, avg)
            dbs.append(db)
            gts.append(gt)
        lv = self.levels[self.mode]
        db = lv.apply(np.stack(dbs))
        return Rows(db=db, mode=self.mode, f_start=f_start, f_step=f_step, epoch=self.epoch,
                    ts=time.time(), gt=np.stack(gts), db_offset=lv.db_offset)


# ----------------------------------------------------------------------------
# Replay of LOFAR test data
# ----------------------------------------------------------------------------


class ReplaySource(Source):
    """Plays LOFAR test spectrograms row by row, with the AOFlagger/expert ground truth.

    Reads the ``replay_test.npz`` written by ``training/make_subsets.py``:
    ``db`` float16 (N, 512, 512) in dB and ``mask`` uint8 (N, 512, 512).
    The spectrograms are shown one after the other, scrolling row by row. They are separate
    observations, so the model must not see a window that spans two of them: the jump at the
    join looks like broadband RFI. Each spectrogram is therefore sent whole (``Rows.patches``,
    one ahead of playback) and classified as one 512x512 input, exactly as in training and
    evaluation; its rows carry ``segment``/``segment_row`` so the pipeline can pick their mask.
    Frequency axis is unknown (shown as channel numbers).
    """

    modes = ("replay",)
    mode = "replay"

    def __init__(self, settings: Settings):
        path = settings.replay_path or (settings.model_path.parent.parent / "replay_test.npz")
        d = np.load(path)
        self.db_all = d["db"]
        self.mask_all = d["mask"].astype(bool)
        if self.db_all.ndim == 4:
            self.db_all = self.db_all[..., 0]
            self.mask_all = self.mask_all[..., 0]
        self.rate = settings.replay_rate
        self.k = 0  # spectrogram counter (segment id); the data index is k % N
        self.r = 0  # row within it
        self.sent = -1  # highest segment whose whole spectrogram was sent ahead
        self.epoch = 0
        self.level = dsp.LevelControl(0.0)
        self._t_next = time.monotonic()
        LOG.info("replaying %d spectrograms from %s", len(self.db_all), path)

    def command(self, cmd: dict) -> None:
        if cmd.get("cmd") == "params":
            _update_level(self.level, cmd)

    def state(self) -> dict:
        return {**super().state(), "tunable": False, "db_offset": self.level.db_offset, "auto_level": False,
                "spectrogram": self.k % len(self.db_all), "n_spectrograms": len(self.db_all)}

    def read(self) -> Rows:
        # never across two spectrograms
        n_rows = min(64, max(1, int(self.rate * 0.05)), SPECTROGRAM_SIZE - self.r)
        self._t_next = max(self._t_next, time.monotonic() - 0.5) + n_rows / self.rate
        delay = self._t_next - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        n = len(self.db_all)
        # the current and the next spectrogram, so the next mask is ready before it plays
        patches = [(k, self.level.apply(self.db_all[k % n].astype(np.float32)))
                   for k in (self.k, self.k + 1) if k > self.sent]
        self.sent = max(self.sent, self.k + 1)
        seg, r0 = self.k, self.r
        db = self.level.apply(self.db_all[seg % n, r0:r0 + n_rows].astype(np.float32))
        gt = self.mask_all[seg % n, r0:r0 + n_rows]
        self.r += n_rows
        if self.r >= SPECTROGRAM_SIZE:
            self.r, self.k = 0, self.k + 1
        return Rows(db=db, mode="replay", f_start=0.0, f_step=0.0, epoch=self.epoch,
                    ts=time.time(), gt=gt, db_offset=self.level.db_offset,
                    segment=seg, segment_row=r0, patches=patches)


# ----------------------------------------------------------------------------
# Worker process
# ----------------------------------------------------------------------------


def make_source(settings: Settings) -> Source:
    if settings.source == "rtl":
        return RtlSource(settings)
    if settings.source == "iq":
        if settings.replay_path is None:
            raise ValueError("--source iq needs --replay-path capture.npy")
        sdr = IqFileSdr(settings.replay_path, settings.sdr.sample_rate, settings.sdr.zoom_center_hz)
        return RtlSource(settings, sdr=sdr)
    if settings.source == "synthetic":
        return SyntheticSource(settings)
    if settings.source == "replay":
        return ReplaySource(settings)
    raise ValueError(f"unknown source {settings.source!r}")


def worker_main(settings: Settings, out_q, ctrl_q) -> None:
    """Entry point of the SdrWorker process.

    Puts ``("rows", Rows)``, ``("state", dict)`` and ``("error", str)`` tuples on
    ``out_q``; reads command dicts from ``ctrl_q``. Never blocks on a full
    ``out_q``: rows are dropped instead (counted in the state).
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s sdr %(levelname)s %(message)s")
    source = None
    dropped = 0
    pending: list[dict] = []  # commands received while the source could not be opened
    while True:
        if source is None:
            try:
                source = make_source(settings)
                for c in pending:
                    source.command(c)
                pending.clear()
                out_q.put(("state", source.state()))
            except Exception as e:  # noqa: BLE001 - report and retry (e.g. dongle unplugged)
                LOG.error("cannot open source %s: %s", settings.source, e)
                _put_latest(out_q, ("error", f"cannot open source '{settings.source}': {e}"))
                time.sleep(2.0)
                _drain(ctrl_q, pending)
                if any(c.get("cmd") == "quit" for c in pending):
                    return
                continue
        cmds: list[dict] = []
        _drain(ctrl_q, cmds)
        for c in cmds:
            if c.get("cmd") == "quit":
                source.close()
                return
            try:
                source.command(c)
            except Exception as e:  # noqa: BLE001
                _put_latest(out_q, ("error", f"command {c} failed: {e}"))
        if cmds:
            _put_latest(out_q, ("state", source.state()))
        try:
            rows = source.read()
        except Exception as e:  # noqa: BLE001 - USB errors etc.: reopen
            LOG.exception("source read failed")
            _put_latest(out_q, ("error", f"source read failed: {e}"))
            source.close()
            source = None
            time.sleep(1.0)
            continue
        if rows is None:
            continue
        try:
            out_q.put_nowait(("rows", rows))
        except queue.Full:
            dropped += rows.db.shape[0]
            if dropped % 1000 < rows.db.shape[0]:
                LOG.warning("pipeline too slow, dropped %d rows so far", dropped)


def _drain(q, into: list) -> None:
    while True:
        try:
            into.append(q.get_nowait())
        except queue.Empty:
            return


def _put_latest(q, item) -> None:
    try:
        q.put(item, timeout=0.5)
    except queue.Full:
        pass


# ----------------------------------------------------------------------------
# CLI: hardware check and IQ recorder
# ----------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m rfi.sdr_source",
        description="Check the RTL-SDR (prints rows/s and strongest channels) or record IQ.")
    ap.add_argument("--source", default="rtl", choices=["rtl", "synthetic", "replay", "iq"])
    ap.add_argument("--mode", default="zoom", choices=["zoom", "sweep"])
    ap.add_argument("--fc", type=float, default=100e6, help="zoom centre frequency in Hz")
    ap.add_argument("--gain", default="10", help="tuner gain in dB or 'auto'")
    ap.add_argument("--seconds", type=float, default=5.0, help="how long to run")
    ap.add_argument("--replay-path", type=Path, help="npz/npy file for replay/iq sources")
    ap.add_argument("--record", type=Path, metavar="FILE.npy",
                    help="record raw complex64 IQ at --fc for --seconds instead")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    s = Settings(source=a.source, mode=a.mode, replay_path=a.replay_path)
    s.sdr.zoom_center_hz = a.fc
    s.sdr.gain = "auto" if a.gain == "auto" else float(a.gain)

    if a.record:
        sdr = open_rtlsdr(s.sdr)
        sdr.read_samples(s.sdr.sweep_settle_samples)
        n = int(a.seconds * s.sdr.sample_rate)
        chunks, got = [], 0
        while got < n:
            c = sdr.read_samples(min(262144, n - got)).astype(np.complex64)
            chunks.append(c)
            got += len(c)
        np.save(a.record, np.concatenate(chunks))
        sdr.close()
        print(f"wrote {got} samples ({a.seconds:.1f} s at {s.sdr.sample_rate / 1e6} MS/s, "
              f"fc={a.fc / 1e6:.3f} MHz) to {a.record}")
        return

    src = make_source(s)
    t0, n, last = time.monotonic(), 0, None
    while time.monotonic() - t0 < a.seconds:
        r = src.read()
        if r is not None:
            n += r.db.shape[0]
            last = r
    dt = time.monotonic() - t0
    src.close()
    if last is None:
        print("no rows received")
        return
    print(f"mode={last.mode} rows={n} in {dt:.1f} s -> {n / dt:.1f} rows/s")
    row = last.db[-1]
    print(f"model-domain dB: median {np.median(row):.1f}, max {row.max():.1f}, "
          f"offset {last.db_offset:.1f} (model window is 43..90 dB)")
    top = np.argsort(row)[::-1][:8]
    for i in sorted(top):
        f = last.f_start + (i + 0.5) * last.f_step
        print(f"  channel {i:3d}  {f / 1e6:9.4f} MHz  {row[i]:5.1f} dB")


if __name__ == "__main__":
    main()
