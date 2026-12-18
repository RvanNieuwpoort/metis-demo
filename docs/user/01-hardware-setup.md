# 1. Hardware setup

This page takes the hardware from "in the box" to "board on the network with a working SDR".
It takes about an hour, most of it spent waiting for the Voyager SDK installation.

## What you need

| Item | Notes |
|---|---|
| Axelera **Metis Dev System with Arduino Portenta X8** (AXE-SACAR010) | i.MX 8M Mini (4× Cortex-A53), Metis AIPU on the carrier board |
| **RTL-SDR Blog V4** dongle | Other RTL2832U dongles work too, but this guide assumes the V4 |
| Antenna | Anything wideband for 24–240 MHz. The telescopic dipole that comes with the V4 is fine for FM, airband and DAB. |
| Ethernet (or Wi-Fi) | The board and the presenting laptop must be on the same network |
| A PC/laptop | Linux, macOS or Windows with WSL2, for deploying and showing the UI |

## 1.1 Bring up the board

1. Follow Axelera's getting-started guide for the *Metis Dev System with Arduino Portenta X8*.
   It flashes or boots Ubuntu 22.04 and installs the **Voyager SDK** runtime and Metis driver.
2. Check that the Metis is detected (on the board, inside the Voyager SDK venv):

   ```bash
   source ~/voyager-sdk/venv/bin/activate   # path may differ on your image
   axdevice
   ```

   This should list one Metis device.
3. **Write down the Voyager SDK version**, for example `git -C ~/voyager-sdk describe --tags`
   or the release branch you installed. You need the same version to compile the model
   ([step 3](03-compiling.md)).
4. Find the board's IP address (`ip addr`) and set up key-based SSH from your PC:

   ```bash
   ssh-copy-id <user>@<board-ip>
   ssh <user>@<board-ip> true      # must not ask for a password
   ```

   The deploy script uses `sudo` on the board. Either allow passwordless sudo for your user, or
   be ready to type the password.

## 1.2 Install the SDR driver and Python packages

The RTL-SDR Blog V4 uses an R828D tuner. Ubuntu's stock `librtlsdr` does not tune it
correctly, so we build the RTL-SDR Blog fork. From your PC, in this repository:

```bash
scp deploy/board_setup.sh deploy/install_rtlsdr.sh <user>@<board-ip>:
ssh -t <user>@<board-ip> 'VOYAGER_VENV=~/voyager-sdk/venv bash board_setup.sh'
```

The script ([deploy/board_setup.sh](../../deploy/board_setup.sh)) does three things:

- runs [deploy/install_rtlsdr.sh](../../deploy/install_rtlsdr.sh), which builds and installs
  `librtlsdr` from <https://github.com/rtlsdrblog/rtl-sdr-blog> with udev rules, and
  blacklists the `dvb_usb_rtl28xxu` DVB-T kernel driver that would otherwise claim the dongle.
  The same script sets up an SDR on a normal PC;
- installs `pyrtlsdr pyzmq fastapi uvicorn numpy` into the Voyager venv;
- installs `onnxruntime`, so the CNN can also run on the board's CPU (`--device cpu`).

Then **log out and back in**, which picks up the new `plugdev` group, and re-plug the dongle.

## 1.3 Check the SDR

Plug the V4 into the carrier board's USB port and attach the antenna. On the board:

```bash
rtl_test -t
```

Expected output includes `RTL-SDR Blog V4 Detected` and `Found Rafael Micro R828D tuner`.

Now test the full SDR path of the demo. On the board, inside `/opt/rfi-demo` after
[deploying](04-deploying.md), or from a copy of the repository:

```bash
source ~/voyager-sdk/venv/bin/activate
python -m rfi.sdr_source --mode zoom --fc 100e6 --seconds 5
```

Expected output looks like this: about 100 rows/s and the strongest channels near local FM
stations.

```
mode=zoom rows=490 in 5.0 s -> 98.0 rows/s
model-domain dB: median 61.0, max 89.7, offset 120.7 (model window is 43..90 dB)
  channel 211    99.6680 MHz   80.4 dB
  ...
```

Auto-level is on by default, so the median always comes out near 61 dB, where the model
expects the noise floor. The offset shows how far the levels had to be shifted to get there.

Also try `--mode sweep --seconds 10`. One sweep of 24–240 MHz should take a few seconds.

If anything fails, see [troubleshooting](troubleshooting.md#sdr).

## 1.4 Network

The demo uses these TCP ports on the board:

| Port | What | Needed by |
|---|---|---|
| 8000 | web UI (HTTP + websocket) | browsers |
| 5080 | ZMQ data stream | OpenCV viewer on another machine |
| 5081 | ZMQ control | OpenCV viewer on another machine |

If `ufw` is active on the board: `sudo ufw allow 8000,5080,5081/tcp`.

Next: [train the model](02-training.md).
