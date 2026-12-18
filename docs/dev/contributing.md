# Contributing / developer guide

## Repository layout

```
rfi/                      the board application (Python package, numpy + pyzmq core)
  preprocess.py           dB window, normalisation, (de)quantisation  ← shared with training
  config.py               all defaults (Settings, SdrParams, ModeParams), ports
  dsp.py                  PSD, DC fix, sweep stitching, level control
  sdr_source.py           sources + SdrWorker process + hardware-check/record CLI
  segmenter.py            back-ends (cnn on metis|cpu, baseline, null), --device resolution, compare CLI
  protocol.py             message formats
  pipeline.py             processing process (python -m rfi.pipeline)
  server.py               web server (python -m rfi.server)
  demo.py                 pipeline + server in one command (python -m rfi.demo)
  static/                 web UI
training/                 training kit: prepare.sh (no GPU) + train_job.sh (GPU) = run_all.sh; slurm/ job script
compile/                  Voyager SDK compile script, Docker image
viewer/cv_viewer.py       stand-alone OpenCV viewer (numpy, pyzmq, opencv only)
deploy/                   install_rtlsdr.sh, board_setup.sh, deploy.sh, systemd units
tests/                    pytest, no hardware needed
docs/user, docs/dev       documentation
models/                   artefacts (git-ignored): mobilenet_final.onnx, rfi_unet/, *.npz
```

Dependency rule: `rfi/` must run with **numpy + pyzmq** (plus pyrtlsdr / axelera / fastapi
where needed, imported lazily). No torch, matplotlib or OpenCV on the board.

## Development environment

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m rfi.demo --source synthetic --backend baseline
```

For training-code changes without a GPU, a CPU smoke test runs in a couple of minutes:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -e ".[train]"
python - <<'EOF'                     # tiny fake dataset
import numpy as np, pickle
r = np.random.default_rng(0)
def mk(n):
    db = 55 + r.normal(0, 1, (n, 512, 512, 1)); y = np.zeros(db.shape, bool)
    db[:, :, 100] += 15; y[:, :, 100] = True
    return (10 ** (db / 10)).astype(np.float32), y
pickle.dump((*mk(16), *mk(8)), open("/tmp/fake.pkl", "wb"))
EOF
python training/train.py --data /tmp/fake.pkl --out /tmp/ck --epochs 1 --warmup-epochs 1 \
    --batch-size 4 --workers 0 --no-compile --no-pretrained
python training/export_onnx.py --checkpoint /tmp/ck/best.pth --out /tmp/m.onnx
```

## Tests

| File | Covers |
|---|---|
| `tests/test_dsp.py` | PSD equals the mlab definition, bin placement, DC fix, hop tiling, max/mean stitching, auto-level |
| `tests/test_preprocess.py` | normalisation, display mapping, quantisation (incl. saturation) |
| `tests/test_protocol.py` | ZMQ round trip, websocket framing, browser bit order |
| `tests/test_segmenter.py` | MetisSegmenter with a fake `axelera.runtime`: padding, quantisation, thresholds; baseline |
| `tests/test_pipeline.py` | RollingBuffer; full pipeline (synthetic source) over real ZMQ sockets incl. control; server 503/422 |

On the board, the hardware checks are `python -m rfi.sdr_source` and `python -m rfi.segmenter`.

## Code style

- Python ≥ 3.10, type hints, `from __future__ import annotations`.
- Module docstrings say what a module is for and link to the docs. Public functions have
  docstrings, and non-obvious DSP or quantisation maths gets a comment explaining why.
- Every CLI has `--help` with defaults shown. Keep the user docs' commands in sync.

## Extending

### A new data source

1. Subclass `Source` in `rfi/sdr_source.py`. Implement `read()`, which returns `Rows` with
   model-domain dB values, or `None` if nothing is ready yet. Optionally implement
   `command()` and `state()`, and set `modes`.
2. Increment `self.epoch` (`_bump_epoch`) whenever the frequency grid changes.
3. Register it in `make_source()` and in the `--source` choices of `rfi/pipeline.py`.
4. Put `"tunable": True` in `state()` if `tune` makes sense.

### A new inference back-end

1. Subclass `Segmenter` in `rfi/segmenter.py`. `predict(x: float32[512,512] in [-1,1]) →
   bool[512,512]`, and `set_threshold(p)`.
2. Register it in `make_segmenter()` / `BACKENDS` (a new way of flagging) or `DEVICES` (a new
   place to run the CNN, e.g. another accelerator).
3. Compare it with the others: `python -m rfi.segmenter --backends yours,baseline`.

### A new control parameter

Add it to `PIPELINE_PARAMS` (if the pipeline handles it) or to the source's `command()`, then
to the `allowed` set in `server.py::api_params`, to the UI, and to [protocol.md](protocol.md).

## Ideas

- **Fine-tune on RTL-SDR data**: record IQ (`rfi.sdr_source --record`), label it with the
  baseline flagger or by hand, or use the synthetic scene's exact ground truth, then fine-tune
  from `best.pth` with a low learning rate.
- **Look-ahead masks**: publish row *r* only once *k* newer rows exist, for better context
  (see [architecture](architecture.md#data-flow-of-one-row)).
- **Multiple instances**: round-robin across 4 AIPU instances for a higher inference rate
  (`--aipu-cores 4`, needs pipelined `run` calls).
- **Persist live settings** to a file so a restart keeps the presenter's levels.
