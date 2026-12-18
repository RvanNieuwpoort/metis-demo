# 3. Compiling the model for the Metis

The Voyager SDK compiler turns `models/mobilenet_final.onnx` into an int8 model for the Metis
AIPU. It runs on an **x86-64 Linux PC** (Ubuntu 22.04/24.04, or WSL2), not on the board.

> **Use the same Voyager SDK version as on the board** (see [step 1.1](01-hardware-setup.md#11-bring-up-the-board)).
> Compiled models are tied to the SDK version.

Prerequisites: `models/mobilenet_final.onnx` and `models/calib_subset.npz` from
[training](02-training.md).

## Option A: Voyager SDK installed natively

Install the SDK once, following Axelera's install guide:

```bash
git clone -b release/<version> https://github.com/axelera-ai-hub/voyager-sdk.git ~/voyager-sdk
cd ~/voyager-sdk && ./install.sh --all       # see ./install.sh --help
```

Then compile, from this repository:

```bash
source ~/voyager-sdk/venv/bin/activate
compile/compile.sh
```

## Option B: in Docker

Use this if your OS is newer than the SDK supports (for example Ubuntu 26.04 or Python 3.14).
It needs Docker:

```bash
VOYAGER_VERSION=v1.5 compile/compile.sh --docker     # use your board's version
```

The first run builds the image `voyager-compiler:<version>` from
[compile/Dockerfile](../../compile/Dockerfile), which takes a while. Later runs start right away.
If the SDK installer of your version uses different flags, adjust the `install.sh` line in the
Dockerfile (`./install.sh --help`).

## Result

Quantisation with 200 calibration images plus compilation take several minutes. The result
is `models/rfi_unet/` containing `model.json` and the compiled binaries.

Options (`python compile/compile.py --help`):

| Option | Default | Meaning |
|---|---|---|
| `--num-calib` | 200 | calibration images |
| `--aipu-cores` | 1 | AIPU cores per model instance |
| `--resources` | 0.25 | fraction of AIPU resources (thesis setting) |
| `--out` | `models/rfi_unet` | output directory |

## Checking the compiled model on the board

After [deploying](04-deploying.md), compare the Metis model with the classical baseline and the
ground truth on real LOFAR test data:

```bash
ssh <user>@<board-ip>
cd /opt/rfi-demo && source ~/voyager-sdk/venv/bin/activate
python -m rfi.segmenter --backends metis,baseline --data models/replay_test.npz
```

For a direct comparison of the quantised Metis model with the float model on the CPU, use
`--backends metis,cpu`. `deploy.sh` copies `mobilenet_final.onnx`, and `board_setup.sh`
installs onnxruntime. The agreement IoU should be at least about 0.9.

Example output:

```
metis     latency mean    4.10 ms  p99    4.60 ms  ( 244.0 /s)  IoU vs ground truth 0.61  flagged 3.2%
cpu       latency mean 2950.00 ms  ...
agreement metis vs cpu: mean IoU 0.93
```

(The numbers are illustrative. Your model's numbers will differ.)

The Metis back-end reads the quantisation scale, zero point and padding from the compiled model
and logs them at start-up. If you see `runtime gives no ... quantisation info`, check them with
`axmodeltool` (see [metis-integration](../dev/metis-integration.md)).

Next: [deploy](04-deploying.md).
