"""Message formats between the pipeline, the web server, the browser and the OpenCV viewer.

Full spec with examples: docs/dev/protocol.md.

Data stream (ZMQ PUB on :5080, multipart, one message per batch of new rows)::

    frame 0: header, UTF-8 JSON (see Batch fields below)
    frame 1: power, uint8 [n_rows x width], 0..255 == 43..90 dB (model input window)
    frame 2: mask,  np.packbits(bool [n_rows x width]) -- 1 = RFI
    frame 3: (optional) ground-truth mask, packbits, only for replay/synthetic sources

Rows are ordered oldest -> newest; ``row_id`` is the id of the first row.

Websocket (server -> browser): the same frames concatenated into one binary
message::

    uint32 LE header length | header JSON | power | mask | [gt]

with ``header["sizes"] = [len(power), len(mask), len(gt) or 0]``.

Control (ZMQ REP on :5081): JSON request -> JSON reply ``{"ok": bool, ...}``.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Batch:
    """A batch of segmented rows as published by the pipeline."""

    row_id: int
    mode: str  # "sweep" | "zoom" | "replay"
    f_start: float  # Hz, lower edge of channel 0
    f_step: float  # Hz per channel
    epoch: int  # increments on every retune / mode change: viewers clear their history
    ts: float  # unix time of the newest row
    power: np.ndarray  # uint8 (n, width)
    mask: np.ndarray  # bool (n, width)
    gt: np.ndarray | None = None  # bool (n, width)
    stats: dict = field(default_factory=dict)  # rows_per_s, infer_ms, backend, ...

    @property
    def n_rows(self) -> int:
        return int(self.power.shape[0])

    @property
    def width(self) -> int:
        return int(self.power.shape[1])

    def header(self) -> dict:
        return {
            "v": 1,
            "row_id": int(self.row_id),
            "n_rows": self.n_rows,
            "width": self.width,
            "mode": self.mode,
            "f_start": float(self.f_start),
            "f_step": float(self.f_step),
            "epoch": int(self.epoch),
            "ts": float(self.ts),
            "has_gt": self.gt is not None,
            "stats": self.stats,
        }


def encode(batch: Batch) -> list[bytes]:
    """Batch -> ZMQ multipart frames."""
    frames = [
        json.dumps(batch.header()).encode(),
        np.ascontiguousarray(batch.power, dtype=np.uint8).tobytes(),
        np.packbits(batch.mask.astype(bool), axis=None).tobytes(),
    ]
    if batch.gt is not None:
        frames.append(np.packbits(batch.gt.astype(bool), axis=None).tobytes())
    return frames


def decode(frames: list[bytes]) -> Batch:
    """ZMQ multipart frames -> Batch."""
    h = json.loads(frames[0])
    n, w = h["n_rows"], h["width"]
    power = np.frombuffer(frames[1], np.uint8).reshape(n, w)
    mask = np.unpackbits(np.frombuffer(frames[2], np.uint8), count=n * w).reshape(n, w).astype(bool)
    gt = None
    if h.get("has_gt") and len(frames) > 3:
        gt = np.unpackbits(np.frombuffer(frames[3], np.uint8), count=n * w).reshape(n, w).astype(bool)
    return Batch(row_id=h["row_id"], mode=h["mode"], f_start=h["f_start"], f_step=h["f_step"],
                 epoch=h["epoch"], ts=h["ts"], power=power, mask=mask, gt=gt,
                 stats=h.get("stats", {}))


def frames_to_ws(frames: list[bytes]) -> bytes:
    """ZMQ frames -> one websocket binary message (no numpy round-trip)."""
    header = json.loads(frames[0])
    sizes = [len(frames[1]), len(frames[2]), len(frames[3]) if len(frames) > 3 else 0]
    header["sizes"] = sizes
    hb = json.dumps(header).encode()
    return b"".join([struct.pack("<I", len(hb)), hb, *frames[1:]])


def control_request(cmd: str, **kwargs) -> bytes:
    return json.dumps({"cmd": cmd, **kwargs}).encode()
