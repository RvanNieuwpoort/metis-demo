import json
import struct

import numpy as np

from rfi import protocol


def make_batch(gt=True):
    rng = np.random.default_rng(0)
    return protocol.Batch(row_id=7, mode="zoom", f_start=98.8e6, f_step=4687.5, epoch=3, ts=1.5,
                          power=rng.integers(0, 256, (5, 512), dtype=np.uint8),
                          mask=rng.random((5, 512)) > 0.7,
                          gt=(rng.random((5, 512)) > 0.5) if gt else None,
                          stats={"rows_per_s": 99.0})


def test_roundtrip():
    for gt in (True, False):
        b = make_batch(gt)
        d = protocol.decode(protocol.encode(b))
        assert (d.row_id, d.mode, d.epoch, d.f_start) == (7, "zoom", 3, 98.8e6)
        np.testing.assert_array_equal(d.power, b.power)
        np.testing.assert_array_equal(d.mask, b.mask)
        if gt:
            np.testing.assert_array_equal(d.gt, b.gt)
        else:
            assert d.gt is None


def test_ws_frame_layout():
    frames = protocol.encode(make_batch())
    msg = protocol.frames_to_ws(frames)
    hl = struct.unpack("<I", msg[:4])[0]
    h = json.loads(msg[4:4 + hl])
    assert h["sizes"] == [len(frames[1]), len(frames[2]), len(frames[3])]
    assert len(msg) == 4 + hl + sum(h["sizes"])
    # mask bits as the browser unpacks them (big-endian bit order)
    mbytes = msg[4 + hl + h["sizes"][0]:][: h["sizes"][1]]
    bits = [(mbytes[i >> 3] >> (7 - (i & 7))) & 1 for i in range(5 * 512)]
    np.testing.assert_array_equal(np.array(bits).reshape(5, 512).astype(bool), make_batch().mask)
