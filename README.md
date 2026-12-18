# Real-time RFI flagging on the Axelera Metis

A live demonstrator of machine-learning RFI (radio-frequency interference) mitigation for
[LOFAR](https://www.astron.nl/telescopes/lofar/). An **RTL-SDR** radio samples the 24–240 MHz band.
The spectrum is shown as a scrolling time–frequency waterfall in a web browser. A **U-Net
(MobileNetV2 encoder) on an Axelera Metis AIPU** segments every pixel as *RFI* or *clean*, live.
The model is trained on LOFAR observations.

![Web UI: side-by-side view of spectrogram, RFI mask, ground truth and their comparison](docs/img/ui-split.png)

*Web UI in dev mode (replay of LOFAR test data, CNN on the CPU): spectrogram · CNN mask · expert ground truth · comparison (green: true positive, blue: false positive, red: false negative).*

```
RTL-SDR ─USB─► Metis Dev System (Arduino Portenta X8 + Metis AIPU)
                 rfi.pipeline: FFT → 512×512 window → U-Net on Metis → ZMQ
                 rfi.server:   web UI (http://<board>:8000)  ◄── browser
                                                             ◄── OpenCV viewer (optional)
```

## Quick start without any hardware (5 minutes)

```bash
git clone <this repo> && cd metis-demo
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m rfi.demo --source synthetic --backend baseline
# open http://localhost:8000
```

This runs a simulated radio environment and a classical threshold flagger. When you have a
trained model, run the CNN on your CPU with `--device cpu`. On the board it runs on the Metis
with `--device metis`. A real RTL-SDR also works on a PC: `--source rtl`. See
[running on a PC](docs/user/06-dev-mode.md).

## Documentation

**Running the demo** (user documentation)

| Step | Guide |
|---|---|
| 1. Set up the board, SDR driver and network | [docs/user/01-hardware-setup.md](docs/user/01-hardware-setup.md) |
| 2. Train the model on a GPU machine | [docs/user/02-training.md](docs/user/02-training.md) |
| 3. Compile it for the Metis | [docs/user/03-compiling.md](docs/user/03-compiling.md) |
| 4. Deploy to the board | [docs/user/04-deploying.md](docs/user/04-deploying.md) |
| 5. Run and present the demo | [docs/user/05-running-the-demo.md](docs/user/05-running-the-demo.md) |
| Run everything on a PC (CPU instead of Metis) | [docs/user/06-dev-mode.md](docs/user/06-dev-mode.md) |
| Something doesn't work | [docs/user/troubleshooting.md](docs/user/troubleshooting.md) |

**How it works** (developer documentation)

| Topic | |
|---|---|
| Processes, data flow, threading | [docs/dev/architecture.md](docs/dev/architecture.md) |
| FFT, sweep stitching, level calibration | [docs/dev/signal-processing.md](docs/dev/signal-processing.md) |
| Model, dataset, training, quantisation | [docs/dev/model.md](docs/dev/model.md) |
| Compiling for and running on the Metis | [docs/dev/metis-integration.md](docs/dev/metis-integration.md) |
| ZMQ / websocket / REST message formats | [docs/dev/protocol.md](docs/dev/protocol.md) |
| Web front-end internals | [docs/dev/frontend.md](docs/dev/frontend.md) |
| Where the thesis code went | [docs/dev/thesis-provenance.md](docs/dev/thesis-provenance.md) |
| Repo layout, tests, extending | [docs/dev/contributing.md](docs/dev/contributing.md) |

## Repository layout

```
rfi/         Python package that runs on the board: sources, DSP, inference, pipeline, web server, UI
training/    train / evaluate / export the model (run on a machine with an NVIDIA GPU)
compile/     quantise + compile the ONNX model for the Metis (Voyager SDK)
viewer/      stand-alone OpenCV viewer
deploy/      board setup, deploy script, systemd services
models/      trained / compiled model files (not in git)
tests/       pytest suite (no hardware needed)
docs/        user and developer documentation
```

## Credits and license

- The model, training recipe and the first Metis inference pipeline come from Nick Boom's LIACS
  BSc thesis code, <https://gitlab.com/nboom/bachelor-thesis> (MIT). It is fully incorporated
  and refactored here; see [thesis-provenance](docs/dev/thesis-provenance.md).
- Training data: Mesarcik, M., Boonstra, A.-J., van Nieuwpoort, R., & Ranguelova, E. (2022).
  *Learning to detect RFI in radio astronomy without seeing it* [Data set]. Zenodo.
  <https://doi.org/10.5281/zenodo.6724065> (CC BY 4.0).
- Released under the MIT License, see [LICENSE](LICENSE).
