# Running on a normal PC: CPU instead of Metis

Everything that runs on the board also runs on an ordinary computer: the SDR, the model, the
web UI and the OpenCV viewer. No GPU is needed, because the CNN is small enough for a CPU.
Use this to develop, to test, to rehearse a presentation, or as a fallback.

**One switch selects where the model runs:**

```bash
--device cpu      # the CNN on the CPU (onnxruntime) - any machine, incl. the board's own A53 cores
--device metis    # the compiled CNN on the Metis AIPU
--device auto     # (default) metis if the Axelera runtime and compiled model are present, else cpu
```

At start-up the pipeline logs which device it uses, and the UI badge shows *CNN on CPU* or
*CNN on Metis*.

What the CPU version needs:

| Device | Model file | Software |
|---|---|---|
| `cpu` | `models/mobilenet_final.onnx` (from [training](02-training.md)) | `onnxruntime` (in the `[pc]` / `[dev]` extras) |
| `metis` | `models/rfi_unet/model.json` (from [compiling](03-compiling.md)) | Voyager SDK runtime + a Metis |

Speed of the CNN on the CPU: about 0.1–0.2 s per 512×512 window on a laptop, and a few
seconds on the board's A53 cores. The pipeline runs inference in the background and picks up
all rows that arrived in the meantime, so the waterfall stays real-time. A slower device only
means the masks arrive in bigger, less frequent chunks.

## Install

Python 3.10 or newer:

```bash
python3 -m venv .venv && source .venv/bin/activate     # Ubuntu: apt install python3-venv if this fails
pip install -e ".[dev]"        # or ".[pc]" without the test tools and OpenCV viewer
```

## Run

One command starts the pipeline and the web server. Open <http://localhost:8000> and press
Ctrl-C to stop.

```bash
# no hardware, no model: simulated radio + classical flagger
python -m rfi.demo --source synthetic --backend baseline

# the trained CNN on the CPU
python -m rfi.demo --source synthetic --device cpu --mode zoom --center 98e6
python -m rfi.demo --source replay --device cpu                 # LOFAR test data + ground truth

# a real RTL-SDR on this PC (see below), CNN on the CPU
python -m rfi.demo --source rtl --device cpu
```

Data sources (`--source`):

| Source | Needs | What you see |
|---|---|---|
| `rtl` | an RTL-SDR on this machine | live radio, sweep and zoom |
| `synthetic` | nothing | simulated 24–240 MHz scene (FM, DAB, airband, carriers, bursts) with exact ground truth |
| `replay` | `models/replay_test.npz` | real LOFAR spectrograms with expert ground truth |
| `iq` | an IQ recording (see below) | real RTL-SDR data played back through the zoom DSP |

What flags the data (`--backend`):

| Backend | |
|---|---|
| `cnn` (default) | the trained model, on `--device` |
| `baseline` | classical median/MAD threshold flagger, needs no model |
| `null` | flags nothing |

All options except `--port` are passed to `rfi.pipeline` (`python -m rfi.pipeline --help`).
For example, `--cpu-threads 2` limits onnxruntime to 2 cores.

The two processes can also be started separately, as on the board:

```bash
python -m rfi.pipeline --source synthetic --device cpu     # terminal 1
python -m rfi.server --port 8000                           # terminal 2
python viewer/cv_viewer.py                                 # terminal 3 (optional)
```

## Using a real SDR on a PC

The SDR code is the same on the board and on a PC. It only needs the RTL-SDR Blog driver:

```bash
bash deploy/install_rtlsdr.sh          # Ubuntu/Debian: builds the V4-capable librtlsdr
# log out/in, re-plug the dongle
rtl_test -t                            # "RTL-SDR Blog V4 Detected"
python -m rfi.sdr_source --mode zoom --fc 100e6 --seconds 5
python -m rfi.demo --source rtl --device cpu
```

**WSL2:** Windows owns the USB port, so attach the dongle to WSL with
[usbipd-win](https://github.com/dorssel/usbipd-win). In an *administrator* PowerShell on
Windows:

```powershell
winget install usbipd                  # once
usbipd list                            # find the BUSID of "RTL2838UHIDIR" / "Bulk-In, Interface"
usbipd bind --busid <BUSID>            # once
usbipd attach --wsl --busid <BUSID>    # after every re-plug / reboot
```

Then `lsusb` in WSL shows `0bda:2838`. If `rtl_test` reports permission errors under WSL
(udev may not run there), use `sudo rtl_test -t` once to confirm the device works, then
`sudo chmod a+rw /dev/bus/usb/<bus>/<dev>` (see `lsusb`), or start WSL with systemd enabled
so the udev rules apply.

**On the board's CPU:** the board can run the CNN on its own A53 cores instead of the Metis,
for comparison or as a fallback. `deploy.sh` copies the ONNX model and `board_setup.sh`
installs onnxruntime:

```bash
python -m rfi.demo --source rtl --device cpu --cpu-threads 3     # leave one core for the SDR
```

## Recording real data for offline use

Record 10 s of IQ wherever the dongle is (on the board, stop the service first so the dongle
is free):

```bash
sudo systemctl stop rfi-pipeline                                      # board only
python -m rfi.sdr_source --record recordings/fm.npy --fc 98e6 --seconds 10   # ~190 MB
```

Play it back in a loop on any machine:

```bash
python -m rfi.demo --source iq --replay-path recordings/fm.npy --center 98e6 --device cpu
```

`--center` only labels the frequency axis. It cannot retune a recording.

## Comparing CPU and Metis

On the board, run both devices on the same LOFAR test spectrograms:

```bash
python -m rfi.segmenter --backends metis,cpu,baseline --data models/replay_test.npz
```

## Tests

```bash
pytest            # ~15 s, no hardware needed (fakes the Axelera runtime)
```

See [contributing](../dev/contributing.md) for the code layout.
