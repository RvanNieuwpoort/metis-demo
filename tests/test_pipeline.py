"""End-to-end: synthetic source -> pipeline -> ZMQ, and the web API."""
import json
import socket
import threading
import time

import numpy as np
import zmq

from rfi import protocol
from rfi.config import Settings
from rfi.pipeline import Pipeline, RollingBuffer
from rfi.segmenter import BaselineSegmenter


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_rolling_buffer_tiles_until_full():
    b = RollingBuffer(8)
    b.push(np.arange(3 * 8, dtype=np.float32).reshape(3, 8))
    v = b.view()
    assert v.shape == (8, 8)
    np.testing.assert_array_equal(v[-3:], np.arange(24).reshape(3, 8))
    assert set(v[:, 0]) <= {0.0, 8.0, 16.0}
    b.push(np.ones((10, 8), np.float32))
    assert b.filled == 8 and (b.view() == 1).all()


def test_pipeline_synthetic_end_to_end():
    s = Settings(source="synthetic", mode="zoom", backend="baseline", bind_host="127.0.0.1",
                 data_port=free_port(), control_port=free_port(), replay_rate=200)
    p = Pipeline(s)
    t = threading.Thread(target=p.run, daemon=True)
    t.start()
    ctx = zmq.Context.instance()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.connect(f"tcp://127.0.0.1:{s.data_port}")
    req = ctx.socket(zmq.REQ)
    req.connect(f"tcp://127.0.0.1:{s.control_port}")
    try:
        batches = []
        t0 = time.time()
        while time.time() - t0 < 20 and sum(b.n_rows for b in batches) < 300:
            if sub.poll(200):
                batches.append(protocol.decode(sub.recv_multipart()))
        assert sum(b.n_rows for b in batches) >= 300
        b = batches[-1]
        assert b.mode == "zoom" and b.gt is not None and b.width == 512
        assert b.stats["backend"] == "baseline"

        req.send(json.dumps({"cmd": "mode", "mode": "sweep"}).encode())
        assert json.loads(req.recv())["ok"]
        req.send(json.dumps({"cmd": "mode", "mode": "bogus"}).encode())
        assert not json.loads(req.recv())["ok"]
        t0 = time.time()
        while time.time() - t0 < 10:
            if sub.poll(200):
                b = protocol.decode(sub.recv_multipart())
                if b.mode == "sweep":
                    break
        assert b.mode == "sweep" and b.f_start == 24e6
        req.send(json.dumps({"cmd": "params", "threshold": 0.7, "infer_stride": 8}).encode())
        assert json.loads(req.recv())["ok"]
        req.send(b'{"cmd": "state"}')
        st = json.loads(req.recv())
        assert st["threshold"] == 0.7 and st["infer_stride"] == 8
    finally:
        p.running = False
        t.join(timeout=5)
        p.close()
        sub.close(0)
        req.close(0)


def test_server_without_pipeline_reports_503(monkeypatch):
    from fastapi.testclient import TestClient

    from rfi import server

    monkeypatch.setattr(server.hub, "control_port", free_port())
    monkeypatch.setattr(server.hub, "data_port", free_port())
    with TestClient(server.app) as c:
        assert c.get("/").status_code == 200
        assert "waterfall" in c.get("/static/app.js").text
        r = c.get("/api/state")
        assert r.status_code == 503
        assert c.post("/api/params", json={"bogus": 1}).status_code == 422


class SlowSegmenter(BaselineSegmenter):
    """Like a CNN on a slow CPU: 1.5 s per window."""

    name = "slow"

    def predict(self, x):
        time.sleep(1.5)
        return super().predict(x)


def test_slow_model_does_not_block_control():
    s = Settings(source="synthetic", mode="zoom", bind_host="127.0.0.1",
                 data_port=free_port(), control_port=free_port(), replay_rate=200)
    p = Pipeline(s, segmenter=SlowSegmenter())
    t = threading.Thread(target=p.run, daemon=True)
    t.start()
    ctx = zmq.Context.instance()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.connect(f"tcp://127.0.0.1:{s.data_port}")
    req = ctx.socket(zmq.REQ)
    req.connect(f"tcp://127.0.0.1:{s.control_port}")
    try:
        busy_seen, worst = False, 0.0
        t_end = time.time() + 5
        while time.time() < t_end:
            t0 = time.perf_counter()
            req.send(b'{"cmd": "state"}')
            st = json.loads(req.recv())
            worst = max(worst, time.perf_counter() - t0)
            busy_seen |= st["busy"]
            time.sleep(0.1)
        assert busy_seen, "inference never ran"
        assert worst < 0.5, f"control blocked for {worst:.2f} s while the model was running"
        # rows that arrived during the slow inference are published in larger batches
        rows = 0
        while sub.poll(100):
            rows += protocol.decode(sub.recv_multipart()).n_rows
        assert rows > 300
    finally:
        p.running = False
        t.join(timeout=5)
        p.close()
        sub.close(0)
        req.close(0)


class RecordingSegmenter(BaselineSegmenter):
    """Deterministic stand-in for the CNN that remembers every input it was given."""

    name = "recording"

    def __init__(self):
        super().__init__()
        self.inputs = []

    def predict(self, x):
        self.inputs.append(x.copy())
        return x > 0.0


def test_replay_classifies_whole_spectrograms(tmp_path):
    """Replay must never show the model a window that spans two separate spectrograms."""
    from rfi.preprocess import normalize_db

    rng = np.random.default_rng(0)
    n, size = 3, 512
    db = (rng.normal(61, 2, (n, size, size)) + 8 * np.arange(n)[:, None, None]).astype(np.float16)
    path = tmp_path / "replay.npz"
    np.savez(path, db=db, mask=np.zeros((n, size, size), np.uint8))
    s = Settings(source="replay", bind_host="127.0.0.1", data_port=free_port(),
                 control_port=free_port(), replay_rate=2000, replay_path=path)
    seg = RecordingSegmenter()
    p = Pipeline(s, segmenter=seg)
    t = threading.Thread(target=p.run, daemon=True)
    ctx = zmq.Context.instance()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.connect(f"tcp://127.0.0.1:{s.data_port}")
    time.sleep(0.3)  # let the subscription settle before data flows
    t.start()
    try:
        masks = []
        t0 = time.time()
        while time.time() - t0 < 20 and sum(len(m) for m in masks) < n * size:
            if sub.poll(200):
                masks.append(protocol.decode(sub.recv_multipart()).mask)
    finally:
        p.running = False
        t.join(timeout=5)
        p.close()
        sub.close(0)
    expected = [normalize_db(d.astype(np.float32)) for d in db]
    # every model input is one whole spectrogram, never a mix of two
    assert seg.inputs
    for x in seg.inputs:
        assert any(np.array_equal(x, e) for e in expected)
    # and the published rows carry exactly that spectrogram's mask, in order
    got = np.concatenate(masks)
    assert len(got) >= n * size
    want = np.concatenate([e > 0.0 for e in expected])
    np.testing.assert_array_equal(got[:n * size], want)
