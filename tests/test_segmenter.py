"""MetisSegmenter against a fake axelera.runtime (no hardware needed)."""
import sys
import types

import numpy as np
import pytest

from rfi import segmenter as seg


class FakeInfo:
    def __init__(self, shape, scale, zp, padding):
        self.shape, self.scale, self.zero_point, self.padding = shape, scale, zp, padding


class FakeInstance:
    """'Model' = identity on the (unpadded) input, so logits == inputs."""

    def __init__(self, in_info, out_info):
        self.in_info, self.out_info = in_info, out_info

    def run(self, inputs, outputs):
        x = inputs[0]
        (pt, pb), (pl, pr) = self.in_info.padding[1], self.in_info.padding[2]
        core = x[:, pt:x.shape[1] - pb, pl:x.shape[2] - pr, :]
        logits = (core.astype(np.float32) - self.in_info.zero_point) * self.in_info.scale
        q = np.clip(np.round(logits / self.out_info.scale + self.out_info.zero_point), -128, 127)
        outputs[0][...] = self.out_info.zero_point
        outputs[0][:, :512, :512, :] = q.astype(np.int8)


@pytest.fixture
def fake_runtime(monkeypatch):
    in_info = FakeInfo((1, 514, 576, 1), 0.0075, 5, ((0, 0), (1, 1), (1, 63), (0, 0)))
    out_info = FakeInfo((1, 512, 512, 1), 0.11, -24, ((0, 0), (0, 0), (0, 0), (0, 0)))

    class Model:
        def inputs(self):
            return [in_info]

        def outputs(self):
            return [out_info]

    class Conn:
        def load_model_instance(self, model, **kw):
            return FakeInstance(in_info, out_info)

    class Context:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def load_model(self, path):
            return Model()

        def device_connect(self, dev, batch):
            return Conn()

    rt = types.ModuleType("axelera.runtime")
    rt.Context = Context
    ax = types.ModuleType("axelera")
    ax.runtime = rt
    monkeypatch.setitem(sys.modules, "axelera", ax)
    monkeypatch.setitem(sys.modules, "axelera.runtime", rt)


def test_metis_pads_quantizes_and_thresholds(fake_runtime, tmp_path):
    (tmp_path / "model.json").write_text("{}")
    m = seg.MetisSegmenter(tmp_path / "model.json", threshold=0.5)
    assert m.in_buf.shape == (1, 514, 576, 1)
    x = np.full((512, 512), -0.5, np.float32)
    x[100, 200] = 0.8
    x[:, 300] = 0.2
    mask = m.predict(x)
    assert mask.shape == (512, 512)
    assert mask[100, 200] and mask[:, 300].all()
    assert mask.sum() == 512 + 1
    # padding uses the zero point
    q = m.quantize_input(x)
    assert q[0, 0, 0, 0] == 5 and q[0, -1, -1, 0] == 5
    # higher threshold -> logit 0.2 no longer flagged (sigmoid(0.2)=0.55 < 0.6)
    m.set_threshold(0.6)
    mask = m.predict(x)
    assert mask[100, 200] and not mask[:, 300].any()


def test_baseline_flags_bright_pixels():
    rng = np.random.default_rng(0)
    x = np.clip(rng.normal(-0.5, 0.02, (512, 512)), -1, 1).astype(np.float32)
    x[50:60, 10] = 0.5
    x[200, :] = -0.2
    m = seg.BaselineSegmenter().predict(x)
    assert m[50:60, 10].all() and m[200].all()
    assert m.mean() < 0.01


# ---------------------------------------------------------------- device selection / CPU

def identity_onnx(path):
    """Tiny ONNX 'model' whose logits equal its input: mask = x > 0 at threshold 0.5."""
    import onnx
    from onnx import TensorProto, helper

    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 512, 512])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 512, 512])
    graph = helper.make_graph([helper.make_node("Identity", ["input"], ["output"])], "id", [inp], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, path)


def test_cpu_segmenter_runs_onnx(tmp_path):
    p = tmp_path / "m.onnx"
    identity_onnx(p)
    from rfi.config import Settings

    m = seg.make_segmenter(Settings(device="cpu", onnx_path=p))
    assert isinstance(m, seg.CpuSegmenter) and m.name == "cpu"
    x = np.full((512, 512), -0.5, np.float32)
    x[10, 20] = 0.5
    mask = m.predict(x)
    assert mask.sum() == 1 and mask[10, 20]


def test_cpu_segmenter_missing_model_is_explained(tmp_path):
    from rfi.config import Settings

    with pytest.raises(FileNotFoundError, match="--backend baseline"):
        seg.make_segmenter(Settings(device="cpu", onnx_path=tmp_path / "missing.onnx"))


def test_resolve_auto_without_runtime_picks_cpu(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "axelera", None)  # import fails
    monkeypatch.setitem(sys.modules, "axelera.runtime", None)
    assert seg.resolve("cnn", "auto", tmp_path / "model.json") == ("cnn", "cpu")
    assert seg.resolve("baseline", "auto", tmp_path / "x") == ("baseline", "auto")
    assert seg.resolve("onnx", "auto", tmp_path / "x") == ("cnn", "cpu")  # old name still works


def test_resolve_auto_with_runtime_and_model_picks_metis(tmp_path, fake_runtime):
    model = tmp_path / "model.json"
    model.write_text("{}")
    assert seg.resolve("cnn", "auto", model) == ("cnn", "metis")
    assert seg.resolve("cnn", "auto", tmp_path / "nope.json") == ("cnn", "cpu")


def test_make_segmenter_metis(tmp_path, fake_runtime):
    from rfi.config import Settings

    (tmp_path / "model.json").write_text("{}")
    m = seg.make_segmenter(Settings(device="metis", model_path=tmp_path / "model.json"))
    assert m.name == "metis"
    with pytest.raises(FileNotFoundError, match="--device cpu"):
        seg.make_segmenter(Settings(device="metis", model_path=tmp_path / "missing.json"))
