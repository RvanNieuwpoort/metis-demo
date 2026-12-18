# Troubleshooting

First steps for anything on the board:

```bash
sudo systemctl status rfi-pipeline rfi-web
journalctl -u rfi-pipeline -n 100 --no-pager
```

The web UI shows pipeline errors in a red banner under the header.

## SDR

| Symptom | Cause / fix |
|---|---|
| `usb_claim_interface error -6` / `cannot open source 'rtl'` | The DVB-T kernel driver has the dongle. Run `sudo modprobe -r dvb_usb_rtl28xxu` and check that `/etc/modprobe.d/blacklist-rtlsdr.conf` exists ([install_rtlsdr.sh](../../deploy/install_rtlsdr.sh)). Another process may also hold the dongle, for example a running `rfi-pipeline` while you test by hand: `sudo systemctl stop rfi-pipeline`. |
| `No supported devices found` | Re-plug the dongle and check `lsusb` (`0bda:2838`). Check the USB power: try a powered hub. |
| `rtl_test` says *R820T* instead of *R828D / Blog V4*, or frequencies are wrong | Stock librtlsdr is installed. Re-run `deploy/install_rtlsdr.sh`, which builds the rtl-sdr-blog fork and removes the distro package. Check `ldconfig -p \| grep rtlsdr`: only `/usr/local/lib` should be listed. |
| `ImportError: ... librtlsdr` in Python | `sudo ldconfig`, and make sure pyrtlsdr is installed in the Voyager venv. |
| Permission denied | Log out and in after `install_rtlsdr.sh` (plugdev group). The udev rules come with the driver install. Under WSL, see [using a real SDR on a PC](06-dev-mode.md#using-a-real-sdr-on-a-pc). |
| Rows/s much lower than ~100 in zoom | CPU overloaded. Raise the averaging (`--zoom-avg 64`) or `--infer-stride`. Check `top`. |
| Sweep takes much longer than ~5 s | Normal values depend on USB latency. Fewer hops: narrow the range (`--sweep-start/--sweep-stop`). |

## Levels / model output

| Symptom | Cause / fix |
|---|---|
| **Everything flagged** | The noise floor is far from where the model expects it (61 dB): too high, or too low with very smooth noise. Turn *Auto-level* back on. If it is on, the receiver may be overloaded: lower the tuner gain, especially near strong FM transmitters. |
| **FM stations not flagged** (zoom) | Expected: LOFAR doesn't observe 88–108 MHz, so the model has never seen FM stations. It marks their edges only. Zoom into the airband or 2 m band instead, see [running the demo](05-running-the-demo.md#a-5-minute-demo-script). |
| **Nothing flagged**, waterfall almost black | Levels too low: raise the offset or the gain. The waterfall colour is exactly the model input; noise should be visible as dark blue, not black. |
| Whole rows flagged when retuning | The first rows after a retune contain settling transients. They scroll away. |
| Model flags the centre of the zoom window | DC spike of the tuner. `dc_fix` is on by default, see [signal-processing](../dev/signal-processing.md#dc-spike). |
| Flags look shifted or garbage on Metis but fine with `--device cpu` | Wrong quantisation or padding parameters. Check the `Metis model ...` start-up log line against `axmodeltool`, and see [metis-integration](../dev/metis-integration.md). |

## Metis

| Symptom | Cause / fix |
|---|---|
| `--device metis: Axelera runtime not available` | The service is not using the Voyager venv: set `VOYAGER_VENV` when running `deploy.sh`. On a PC there is no Metis: use `--device cpu`. |
| `device not found` / `axdevice` shows nothing | Driver/firmware issue: reboot, see Axelera's documentation. |
| Error loading `model.json` (version) | Compiled with a different Voyager SDK version than the board's runtime. Recompile with the matching version ([step 3](03-compiling.md)). |
| `models/rfi_unet/model.json` missing | Compile first, then re-run `deploy.sh`. Meanwhile run the CNN on the board's CPU (`--device cpu`), or use `--backend baseline` without any model. |

## Web UI

| Symptom | Cause / fix |
|---|---|
| Page does not load | `rfi-web` not running, or a firewall blocks port 8000. |
| `pipeline not responding` (503) | `rfi-pipeline` not running or still starting. Check its log. |
| Pill says `disconnected` | Websocket lost. The page reconnects by itself every 1.5 s. |
| `ONNX model ... not found` | `--device cpu` (or `auto` without a Metis) needs `models/mobilenet_final.onnx` from [training](02-training.md). Without it, use `--backend baseline`. |
| Masks arrive in big chunks / `Inference` shows seconds | The CNN is running on a slow CPU (e.g. the board's A53 with `--device cpu`). This is expected. Use `--device metis` on the board. |
| UI lags with several viewers | Each browser gets every row. Use fewer clients, or raise `--zoom-avg` to reduce rows/s. |

## Training

| Symptom | Cause / fix |
|---|---|
| `torch ... not installed in this Python` | You ran a training script outside the training environment. Run `training/setup_env.sh` once, then `source .venv-train/bin/activate`, or use `training/run_all.sh`. |
| `Python.h: No such file or directory` (from Triton / `torch.compile`) | The Python behind `.venv-train` has no development headers. Training now notices this and continues without `torch.compile`, which is a bit slower but gives the same result. To get compilation back, install `python3-devel` (RHEL) / `python3-dev` (Debian), or install [uv](https://docs.astral.sh/uv/), whose Pythons include the headers (`curl -LsSf https://astral.sh/uv/install.sh \| sh`), and re-create the environment (`rm -rf .venv-train`). |
| `torch.compile failed` warning | Compilation failed for another reason (often no C compiler on the GPU node: `module load GCC` in the job script). Training continues without it. |
| `not enough free RAM` | Only with `--in-memory`. Leave it out: the dataset is memory-mapped by default and needs little RAM. |
| `cannot memory-map this dataset` | The pickle is not a protocol 3–5 pickle of numpy arrays. Use `--in-memory` on a machine with ≥ 16 GB free. |
| Training is slow and the disk is busy all the time | The dataset is read from disk on demand. Put it on a local SSD (under WSL: in the Linux file system, not `/mnt/c`), or use `--in-memory` if you have ≥ 16 GB free. |
| CUDA out of memory | Lower the batch size: `BATCH=16 training/run_all.sh`. |
| `torch.compile` errors | `EXTRA="--no-compile" training/run_all.sh`. |
| Download interrupted | Run `training/download_dataset.sh` again: it resumes. |
| `CUDA available: False` after setup | The PyTorch build does not match the driver. `setup_env.sh` picks it from the *CUDA Version* that `nvidia-smi` reports; force another one with `rm -rf .venv-train && CUDA=cu118 training/setup_env.sh` (old drivers) or `CUDA=cu126`. |
| `setup_env.sh` stops with `no PyTorch build in index ...` | That combination of CUDA index and Python version does not exist. Use `PYTHON=python3.12` (or install [uv](https://docs.astral.sh/uv/), which fetches 3.12 itself), or another `CUDA=` index. |
| `torch ... not installed` although you ran `setup_env.sh` | An earlier setup stopped halfway. `git pull`, `rm -rf .venv-train`, run `training/setup_env.sh` again and read the first `ERROR:` line. |
