#!/usr/bin/env python3
"""OpenCV viewer for the RFI pipeline stream -- for bring-up, debugging and laptops.

Based on ``subs_bin.py`` from the thesis code (https://gitlab.com/nboom/bachelor-thesis).
Subscribes to the pipeline's ZMQ data stream and shows, side by side::

    spectrogram | RFI mask | overlay | ground truth (replay/synthetic only)

Runs on the board or on any machine that can reach it::

    pip install pyzmq numpy opencv-python
    python viewer/cv_viewer.py --host <board-ip>

Keys: q quit · s sweep · z zoom · <-/-> (or a/d) retune +-1 MHz in zoom ·
      +/- level offset +-2 dB · o toggle overlay panel · t threshold cycle

It only needs numpy, pyzmq and OpenCV: the message decoding below mirrors
``rfi.protocol.decode`` so this file works stand-alone (without the rfi package).
"""

from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np
import zmq

SURFACE = (25, 25, 25)  # BGR
RFI_BGR = (36, 102, 231)  # orange #e76624
GT_BGR = (191, 91, 217)  # pink #d95bbf, as in the web UI
# arrow-key codes differ per OpenCV backend (GTK, Qt, Windows); a/d always work
LEFT = (ord("a"), 81, 65361, 2424832)
RIGHT = (ord("d"), 83, 65363, 2555904)


def decode(frames: list[bytes]):
    """ZMQ multipart -> (header, power uint8 (n,w), mask bool, gt bool|None). See rfi/protocol.py."""
    h = json.loads(frames[0])
    n, w = h["n_rows"], h["width"]
    power = np.frombuffer(frames[1], np.uint8).reshape(n, w)
    mask = np.unpackbits(np.frombuffer(frames[2], np.uint8), count=n * w).reshape(n, w).astype(bool)
    gt = None
    if h.get("has_gt") and len(frames) > 3:
        gt = np.unpackbits(np.frombuffer(frames[3], np.uint8), count=n * w).reshape(n, w).astype(bool)
    return h, power, mask, gt


def blue_lut() -> np.ndarray:
    """Same single-hue blue ramp as the web UI (rfi/static/app.js), as a 256x1x3 BGR LUT."""
    stops = [(0.00, "#191919"), (0.18, "#0e3d7e"), (0.38, "#1b64be"), (0.58, "#338ced"),
             (0.78, "#84b9f3"), (0.92, "#cce3fd"), (1.00, "#ffffff")]
    xs = [s[0] for s in stops]
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for _, c in stops], float)
    t = np.linspace(0, 1, 256)
    lut = np.stack([np.interp(t, xs, rgb[:, k]) for k in range(3)], axis=1)
    return lut[:, ::-1].astype(np.uint8).reshape(256, 1, 3)  # RGB -> BGR


class Viewer:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.ctx = zmq.Context()
        self.sub = self.ctx.socket(zmq.SUB)
        # Socket options must be set BEFORE connect (the thesis viewer set CONFLATE
        # afterwards, where it has no effect). No CONFLATE here: it does not work with
        # multipart messages; a small high-water mark gives the same "drop if slow".
        self.sub.setsockopt(zmq.RCVHWM, 20)
        self.sub.setsockopt(zmq.SUBSCRIBE, b"")
        self.sub.connect(f"tcp://{a.host}:{a.data_port}")
        self.lut = blue_lut()
        self.history = a.history
        self.reset(None)
        self.show_overlay = True
        self.threshold = 0.5
        self.header: dict = {}
        self.last_print = time.monotonic()
        self.rows_seen = 0

    def reset(self, h: dict | None) -> None:
        w = h["width"] if h else 512
        self.key = (h["epoch"], h["mode"], w) if h else None
        self.power = np.zeros((self.history, w), np.uint8)
        self.mask = np.zeros((self.history, w), bool)
        self.gt = np.zeros((self.history, w), bool)
        self.has_gt = False

    def control(self, cmd: dict) -> dict | None:
        """One request/reply on the control socket (new REQ socket each time: robust to timeouts)."""
        req = self.ctx.socket(zmq.REQ)
        req.setsockopt(zmq.LINGER, 0)
        req.connect(f"tcp://{self.a.host}:{self.a.control_port}")
        try:
            req.send(json.dumps(cmd).encode())
            if req.poll(2000):
                reply = json.loads(req.recv())
                if not reply.get("ok"):
                    print("rejected:", reply.get("error"))
                return reply
            print("control: no reply from pipeline")
            return None
        finally:
            req.close(0)

    def on_batch(self, frames: list[bytes]) -> None:
        h, power, mask, gt = decode(frames)
        if self.key != (h["epoch"], h["mode"], h["width"]):
            self.reset(h)
        n = min(h["n_rows"], self.history)
        # newest row on top, like the web UI
        for buf, new in ((self.power, power), (self.mask, mask), (self.gt, gt)):
            if new is None:
                continue
            buf[n:] = buf[:-n].copy()
            buf[:n] = new[::-1][:n]
        self.has_gt = gt is not None
        self.header = h
        self.rows_seen += h["n_rows"]

    def render(self) -> np.ndarray:
        img = cv2.applyColorMap(self.power, self.lut)
        mask_img = np.full_like(img, SURFACE)
        mask_img[self.mask] = RFI_BGR
        panels = [img, mask_img]
        if self.show_overlay:
            ov = img.copy()
            ov[self.mask] = (0.4 * ov[self.mask] + 0.6 * np.array(RFI_BGR)).astype(np.uint8)
            panels.append(ov)
        if self.has_gt:
            g = np.full_like(img, SURFACE)
            g[self.gt] = GT_BGR
            panels.append(g)
        sep = np.full((img.shape[0], 6, 3), 11, np.uint8)
        body = panels[0]
        for p in panels[1:]:
            body = np.hstack([body, sep, p])
        if self.a.scale != 1.0:
            body = cv2.resize(body, None, fx=self.a.scale, fy=self.a.scale,
                              interpolation=cv2.INTER_NEAREST)
        # status strip
        h, st = self.header, self.header.get("stats", {})
        strip = np.full((44, body.shape[1], 3), SURFACE, np.uint8)
        if h:
            f0, df, w = h["f_start"], h["f_step"], h["width"]
            rng = (f"{f0 / 1e6:.3f}-{(f0 + df * w) / 1e6:.3f} MHz" if df else "channels 0-511")
            line1 = (f"{h['mode']}  {rng}   backend {st.get('backend')}  source {st.get('source')}"
                     f"   panels: spectrogram | mask{' | overlay' if self.show_overlay else ''}"
                     f"{' | ground truth' if self.has_gt else ''}")
            line2 = (f"rows/s {st.get('rows_per_s', 0):.1f}   inference {st.get('infer_ms', 0):.1f} ms"
                     f"   flagged {st.get('flagged_pct', 0):.1f}%   offset {st.get('db_offset', 0):.1f} dB"
                     f"   [q]uit [s]weep [z]oom [a/d] tune [+/-] level [o]verlay [t]hreshold")
            for i, t in enumerate((line1, line2)):
                cv2.putText(strip, t, (8, 17 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (239, 239, 239), 1, cv2.LINE_AA)
        return np.vstack([strip, body])

    def on_key(self, k: int) -> bool:
        if k in (ord("q"), 27):
            return False
        h = self.header
        if k == ord("s"):
            self.control({"cmd": "mode", "mode": "sweep"})
        elif k == ord("z"):
            self.control({"cmd": "mode", "mode": "zoom"})
        elif k in LEFT + RIGHT and h.get("f_step"):
            centre = h["f_start"] + h["f_step"] * h["width"] / 2
            if h["mode"] == "sweep":
                centre = 100e6
            step = -1e6 if k in LEFT else 1e6
            self.control({"cmd": "tune", "center_hz": centre + step})
        elif k in (ord("+"), ord("="), ord("-")):
            off = h.get("stats", {}).get("db_offset", 0.0) + (2.0 if k != ord("-") else -2.0)
            self.control({"cmd": "params", "db_offset": off, "auto_level": False})
        elif k == ord("o"):
            self.show_overlay = not self.show_overlay
        elif k == ord("t"):
            self.threshold = {0.5: 0.7, 0.7: 0.3, 0.3: 0.5}.get(self.threshold, 0.5)
            print("threshold", self.threshold)
            self.control({"cmd": "params", "threshold": self.threshold})
        return True

    def run(self) -> None:
        print(f"listening on tcp://{self.a.host}:{self.a.data_port} ... (q to quit)")
        cv2.namedWindow("RFI stream", cv2.WINDOW_NORMAL)
        t0 = time.monotonic()
        while True:
            got = False
            while self.sub.poll(0 if got else 30):
                self.on_batch(self.sub.recv_multipart())
                got = True
            if got:
                cv2.imshow("RFI stream", self.render())
            k = cv2.waitKeyEx(1)
            if k != -1 and not self.on_key(k & 0xFF if k < 256 else k):
                break
            now = time.monotonic()
            if now - self.last_print > 10:
                print(f"received {self.rows_seen / (now - t0):.1f} rows/s")
                self.last_print = now
        cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="machine running rfi.pipeline")
    ap.add_argument("--data-port", type=int, default=5080)
    ap.add_argument("--control-port", type=int, default=5081)
    ap.add_argument("--history", type=int, default=512, help="rows shown")
    ap.add_argument("--scale", type=float, default=1.0, help="zoom factor of the window contents")
    Viewer(ap.parse_args()).run()


if __name__ == "__main__":
    main()
