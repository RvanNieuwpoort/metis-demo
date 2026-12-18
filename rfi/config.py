"""Configuration: defaults for the SDR, DSP, inference and network ports.

Everything here can be overridden on the command line of ``python -m rfi.pipeline``
(see ``--help``); most "live" parameters can also be changed at runtime from the
web UI / OpenCV viewer through the control channel (see docs/dev/protocol.md).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

from .preprocess import LOFAR_NOISE_FLOOR_DB, RTL_LOFAR_DB_OFFSET, SPECTROGRAM_SIZE

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"

# ZMQ ports (PUB = results stream, REP = control)
DATA_PORT = 5080
CONTROL_PORT = 5081
WEB_PORT = 8000


@dataclass
class ModeParams:
    """Level calibration for one mode (sweep and zoom have very different levels)."""

    #: dB added to the RTL PSD before the 43..90 dB model window
    db_offset: float = RTL_LOFAR_DB_OFFSET
    #: if True, db_offset is adapted continuously so the median noise floor lands on auto_target_db
    auto_level: bool = True
    #: target noise floor (model dB domain) for auto-level: that of the LOFAR training data
    auto_target_db: float = LOFAR_NOISE_FLOOR_DB


@dataclass
class SdrParams:
    """Parameters for the RTL-SDR sources."""

    sample_rate: float = 2.4e6
    #: tuner gain in dB, or "auto"
    gain: float | str = 10.0
    #: FFT length == number of frequency channels per row (model width)
    nfft: int = SPECTROGRAM_SIZE
    #: frequency correction (ppm); the RTL-SDR Blog V4 has a TCXO, 0 is usually fine
    ppm: int = 0
    # --- zoom mode -------------------------------------------------------------
    zoom_center_hz: float = 100.0e6
    #: FFT frames averaged per row (thesis: 16 -> ~290 rows/s; 48 -> ~98 rows/s)
    zoom_avg: int = 48
    #: interpolate over the DC spike in the centre bin
    dc_fix: bool = True
    # --- sweep mode ------------------------------------------------------------
    sweep_start_hz: float = 24.0e6
    sweep_stop_hz: float = 240.0e6
    #: FFT frames averaged per hop
    sweep_avg: int = 16
    #: fraction of each hop's band kept (edges suffer from filter roll-off)
    sweep_keep: float = 0.75
    #: samples discarded after retuning (PLL settling), ~8 ms at 2.4 MS/s
    sweep_settle_samples: int = 16384
    #: how sweep bins are combined into 512 output bins: "max" keeps narrowband RFI visible
    sweep_rebin: str = "max"


@dataclass
class Settings:
    """All runtime settings of the pipeline process."""

    #: "rtl" (live), "synthetic" (no hardware), "replay" (dataset npz), "iq" (recorded IQ file)
    source: str = "rtl"
    #: initial mode for rtl/synthetic sources: "sweep" or "zoom"
    mode: str = "sweep"
    #: path for replay/iq sources
    replay_path: Path | None = None
    #: rows per second for replay/synthetic-zoom playback
    replay_rate: float = 100.0

    sdr: SdrParams = field(default_factory=SdrParams)
    zoom: ModeParams = field(default_factory=ModeParams)
    sweep: ModeParams = field(default_factory=ModeParams)

    #: what flags the data: "cnn" (trained U-Net), "baseline" (classical) or "null"
    backend: str = "cnn"
    #: where the CNN runs: "metis", "cpu" or "auto" (metis if runtime + compiled model present)
    device: str = "auto"
    #: compiled model for the Metis
    model_path: Path = MODELS_DIR / "rfi_unet" / "model.json"
    #: ONNX model for the CPU
    onnx_path: Path = MODELS_DIR / "mobilenet_final.onnx"
    #: onnxruntime threads for device cpu (0 = all cores)
    cpu_threads: int = 0
    #: probability threshold for flagging
    threshold: float = 0.5
    #: in zoom mode, run inference after this many new rows (each run covers 512 rows of history)
    infer_stride: int = 32
    #: Metis: number of AIPU cores / model instances
    aipu_cores: int = 1

    bind_host: str = "0.0.0.0"
    data_port: int = DATA_PORT
    control_port: int = CONTROL_PORT

    def mode_params(self, mode: str) -> ModeParams:
        return self.sweep if mode == "sweep" else self.zoom

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        for k in ("replay_path", "model_path", "onnx_path"):
            d[k] = str(d[k]) if d[k] is not None else None
        return d
