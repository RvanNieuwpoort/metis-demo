# 4. Deploying to the board

From your PC, in the repository:

```bash
deploy/deploy.sh <user>@<board-ip>
```

This:

1. copies `rfi/`, `viewer/` and `deploy/` to `/opt/rfi-demo` on the board, together with
   `models/rfi_unet/`, `models/mobilenet_final.onnx` (for `--device cpu`) and
   `models/replay_test.npz` if they exist;
2. installs two systemd services and enables them, so they start at boot:
   - **rfi-pipeline** reads the SDR, runs the model on the Metis and publishes results;
   - **rfi-web** serves the web UI on port 8000;
3. restarts both services and shows their status.

At the end it prints the URL: **http://\<board-ip\>:8000**.

Run it again after every code or model change. It only copies what changed.

| Variable | Default | |
|---|---|---|
| `REMOTE_DIR` | `/opt/rfi-demo` | install directory |
| `VOYAGER_VENV` | `~/voyager-sdk/venv` (of the board user) | Python environment the services use |
| `NO_RESTART=1` | | copy files only |

## Managing the services (on the board)

```bash
sudo systemctl status rfi-pipeline rfi-web       # running?
sudo systemctl restart rfi-pipeline              # e.g. after changing options
sudo systemctl stop rfi-pipeline rfi-web         # free the SDR / Metis for other work
journalctl -u rfi-pipeline -f                    # live log (model info, errors)
```

## Changing options

The pipeline options are set in `/etc/default/rfi-demo`, which you create on the board and
which takes precedence over the defaults in the service files. For example:

```bash
sudo tee /etc/default/rfi-demo <<'EOF'
# start in zoom mode on the FM band, run the model every 16 rows
RFI_PIPELINE_ARGS=--source rtl --device metis --mode zoom --center 98.0e6 --infer-stride 16
RFI_WEB_ARGS=--port 8000
EOF
sudo systemctl restart rfi-pipeline rfi-web
```

All options are listed by `python -m rfi.pipeline --help`. Useful ones:

| Option | Default | |
|---|---|---|
| `--source` | `rtl` | `rtl` live, `replay` LOFAR test data, `synthetic` simulated scene, `iq` recorded IQ file |
| `--mode` | `sweep` | start in `sweep` (24–240 MHz) or `zoom` |
| `--center` | `100e6` | zoom centre frequency (Hz) |
| `--gain` | `10` | tuner gain in dB, or `auto` |
| `--level-target` | `61` | auto-level: noise floor in the model's dB domain, as in the LOFAR training data ([why](../dev/signal-processing.md#level-calibration)) |
| `--no-zoom-auto-level` | off | use the fixed `--zoom-offset` (default `112`) instead of auto-level |
| `--threshold` | `0.5` | flagging probability |
| `--infer-stride` | `32` | zoom: run the model every N new rows |
| `--device` | `metis` (service) | where the CNN runs: `metis`, `cpu` (the board's A53 cores, slow), `auto` |
| `--backend` | `cnn` | `cnn` (trained model), `baseline` (classical, no model), `null` |

**Fallback demo without an antenna or SDR:** set `--source replay` (LOFAR data with expert
ground truth) or `--source synthetic`.

Next: [running the demo](05-running-the-demo.md).
