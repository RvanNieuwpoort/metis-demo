# Metis integration

## Toolchain

```
ONNX (float) ──compiler.quantize(calibration)──► quantised model ──compiler.compile──► models/rfi_unet/model.json + binaries
                     Voyager SDK, x86 host                                        │
                                                                                  ▼
                                                         axelera.runtime on the board (aarch64)
```

`compile/compile.py`:

```python
config = CompilerConfig(aipu_cores_used=1, resources_used=0.25)   # thesis setting
quantized = compiler.quantize(model="mobilenet_final.onnx", calibration_dataset=loader,
                              config=config, transform_fn=transform)
compiler.compile(quantized, config, Path("models/rfi_unet"))
```

- **Calibration** uses `calib_subset.npz`: 200 random training spectrograms, already
  normalised to [−1, 1] and stored as float16. `transform_fn` only reshapes them to
  `(1, 1, 512, 512)` float32. The calibration data determines the int8 scale of every tensor,
  so it must look like real input. That is the reason to use LOFAR training data, not RTL
  data or random values.
- `aipu_cores_used=1, resources_used=0.25`: the model is compiled to run on one of the Metis
  AIPU's four cores. Up to four instances could then run in parallel (`--aipu-cores` of the
  pipeline). The demo needs only one: about 3 inferences per second in zoom mode, and one per
  sweep row.
- **Version lock**: the compiled model only runs on the Voyager runtime of the same SDK version.

## Runtime (`rfi/segmenter.py::MetisSegmenter`)

Based on the thesis' `inference_axelera.py` and Axelera's `axruntime_example.py`:

```python
ctx = Context()                                         # kept open for the process lifetime
model = ctx.load_model("models/rfi_unet/model.json")
in_info, out_info = model.inputs()[0], model.outputs()[0]
conn = ctx.device_connect(None, batch)                  # batch = in_info.shape[0] = 1
inst = conn.load_model_instance(model, num_sub_devices=batch, aipu_cores=batch)
inst.run([in_buf], [out_buf])                           # int8 numpy arrays
```

### Input tensor

`in_info` (a `TensorInfo`) gives `shape` (padded), `scale`, `zero_point` and `padding`, a list
of `(before, after)` per NHWC dimension. For the thesis model:

```
unpadded (1, 512, 512, 1)  →  padded (1, 514, 576, 1)
padding ((0,0), (1,1), (1,63), (0,0))
```

The AIPU wants aligned widths (576 = 9 × 64) and a 1-pixel border for the first 3×3
convolution. Per inference:

```python
q = clip(round(x / scale + zero_point), −128, 127).astype(int8)[None, :, :, None]
q = np.pad(q, padding, constant_values=zero_point)    # pad with the quantised value of 0.0
```

### Output tensor and thresholding

The output is int8 logits, `(1, 512, 512, 1)` plus possible padding that is sliced off using
`out_info.padding`. Dequantised: `logit = (q − zp_out) · scale_out`. Since `scale_out > 0`:

```
sigmoid(logit) > p   ⇔   logit > ln(p/(1−p))   ⇔   q > zp_out + ln(p/(1−p)) / scale_out
```

For p = 0.5 that is just `q > zp_out`. No float conversion and no sigmoid are needed, so the
thesis' `torch.sigmoid` dependency on the board is gone.

### Why the parameters are read, not hard-coded

The thesis hard-coded the quantisation (`QUANTIZE_SCALE/ZERO`, `DEQUANT_SCALE/ZERO`) and the
padding of *its* compiled model. Every retraining or recompilation changes them, and wrong
values silently produce garbage masks. `MetisSegmenter` reads them from the `TensorInfo`
objects and logs them at start-up:

```
Metis model models/rfi_unet/model.json: in (1, 514, 576, 1) scale=0.00754225 zp=5 pad=((0, 0), (1, 1), (1, 63), (0, 0)) | out ...
```

If a runtime version does not expose them, it falls back to the thesis values with a warning.
Check them with `axmodeltool` and, if needed, adjust `_THESIS_*` in `rfi/segmenter.py`.

## Validating a compiled model

```bash
python -m rfi.segmenter --backends metis,cpu --data models/replay_test.npz --n 20
```

This runs both back-ends on the same LOFAR test spectrograms and reports:

- latency and throughput;
- IoU against the expert ground truth per back-end;
- the agreement IoU between back-ends. int8 versus float should be at least about 0.9.
  Lower values point to a calibration or parameter problem.

`tests/test_segmenter.py` covers the quantise → pad → run → slice → threshold chain with a fake
runtime whose "model" is the identity function. It runs without hardware.

## Performance notes

- The thesis measured throughput with 4 instances in parallel. For the live demo latency
  matters more than throughput, and one instance is plenty.
- Host-side cost per inference: quantise and pad 512×576 int8 (~2–5 ms on an A53 in numpy),
  plus the runtime call. The model itself takes a few ms on the AIPU.
- `infer_stride` trades AIPU load against mask latency in zoom mode. At 98 rows/s and stride
  32 that is ~3 inferences/s, and the newest mask is at most ~0.33 s old.
