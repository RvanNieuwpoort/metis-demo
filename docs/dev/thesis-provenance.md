# Provenance of the thesis code

This project incorporates the code of Nick Boom's LIACS BSc thesis,
<https://gitlab.com/nboom/bachelor-thesis> (MIT License, © 2026 Nick Boom), commit `7f2a9e7`.
The code was refactored into this repository rather than vendored. This page records where
each part went and what changed, so results can be compared with the thesis.

## File mapping

| Thesis file | Now | Notes |
|---|---|---|
| `RFI_Dataset.py` | `rfi/preprocess.py` (constants, numpy maths), `training/dataset.py` (torch `RFIDataset`, `load_pickle`, `split_test`) | Same preprocessing. Dataset path is a CLI argument. |
| `mobilenet_v2_trainer.py` | `training/train.py`, `training/model.py` | Same model, loss, optimiser, schedule, fake quant, composite score, early stopping. |
| `mobilenet_v2_eval.py` | `training/evaluate.py` | Same metrics and val/test split. Writes `metrics.json` and example PNGs. |
| `mobilenet_v2_onnx_export.py` | `training/export_onnx.py` | Same export settings, plus an onnxruntime parity check. |
| `compile_mobilenet_v2_to_axelera.py` | `compile/compile.py` | Same compiler calls/config. Calibrates from `calib_subset.npz` instead of the full pickle. |
| `inference_axelera.py` | `rfi/segmenter.py` (`MetisSegmenter`), `rfi/pipeline.py` | Restructured, see below. |
| `data_gen.py` | `rfi/sdr_source.py` (`RtlSource` zoom mode ← `RTL`, `ReplaySource` ← `Data`), `rfi/dsp.py` | Sweep mode, synthetic and IQ sources added. |
| `subs_bin.py` | `viewer/cv_viewer.py` | New message format, controls, bug fixes. |
| `pyproject.toml` | `pyproject.toml` (extras `train`, `board`, `dev`, `viewer`) | |
| `swinumamba_trainer.py`, `swinumamba_eval.py` | — | Not carried over: less developed according to the thesis README, and they need the external Swin-UMamba repo. |

## Behavioural changes

| Area | Thesis | Now | Why |
|---|---|---|---|
| Quantisation params on the board | hard-coded constants | read from the compiled model's `TensorInfo` (thesis values as fallback) | They change with every recompile. |
| Thresholding | dequantise → `torch.sigmoid` → `> 0.5` | int8 compare `q > zp + logit(p)/scale` | Identical result, no torch on the board. |
| Inference scheduling | one inference per incoming row/patch, 4 worker threads × 4 AIPU instances, one ZMQ PUB port per worker | one instance; inference every `infer_stride` rows (zoom) or every row (sweep); a single PUB socket | The demo needs latency, not throughput. A single ordered stream is simpler for viewers. |
| RTL PSD | `matplotlib.mlab.psd(samples, NFFT=512)`, 16 frames | `dsp.psd_rows`, the same maths without matplotlib; 48 frames by default | fewer dependencies; ~98 instead of ~290 rows/s (configurable) |
| RTL level offset | fixed 112 dB | auto-level in both modes: noise floor at 61 dB, the LOFAR training data's; 112 dB as the fixed alternative (adjustable live) | robust to gain, antenna and dongle; sweep levels differ (max-rebinning) |
| Dataset replay | jumps 512 rows (a whole spectrogram) per update | scrolls row by row at `--replay-rate`; each spectrogram is still classified whole, sent one ahead | looks like a live stream; a window spanning two observations would flag their join |
| Message format | fixed numpy struct (`row_id`, int8 input, bool output, y_mask) | multipart: JSON header (frequencies, mode, epoch, stats) + uint8 power + packed masks | viewers need frequency/mode metadata; ~2× fewer bytes per row (576 vs 1032) |
| Start of stream / retune | model sees zeros (empty buffer) | buffer filled by repeating the rows received so far | avoids an artificial edge that the model flags |
| Training device/paths | `.cuda()`, fixed paths, always `torch.compile` | `--device`, `--data`, `--out`, `--no-compile`, `--resume`, ... | runs anywhere |
| Eval checkpoint keys | strips `module.` only (so it relies on `torch.compile` on load) | strips `module.` and `_orig_mod.` | loads without compiling |

## Bugs fixed

- `np.bool` (removed in NumPy 1.24) in `inference_axelera.py` → `bool`.
- `subs_bin.py` set `zmq.CONFLATE` after `connect()`, where it has no effect, and CONFLATE does
  not support multipart messages anyway. Now `RCVHWM` is set before `connect`.
- `subs_bin.py` decoded the bool mask as int8 and scaled the int8 input by min/max per frame.
  Now the display uses the fixed 43–90 dB window.
- The `RTL` source ran `np.roll` on a 512-row structured array for every row (O(512) copies per
  row). Rows are now produced in blocks.
