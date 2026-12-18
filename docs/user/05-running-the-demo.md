# 5. Running and presenting the demo

Open **http://\<board-ip\>:8000** in a browser on any device on the same network. A laptop
connected to a projector works well. The board starts the demo at boot.

![Web UI in overlay view, zoomed into the FM band](../img/ui-zoom.png)

*(Screenshot in dev mode with simulated data. Sweep view: [ui-sweep.png](../img/ui-sweep.png).)*

## The screen

**Header.** The badges show:

- the connection state (`live` / `disconnected`);
- the data source (`rtl`, `replay`, `synthetic`, `iq`);
- where the flagging runs: `CNN on Metis` on the board, `CNN on CPU` with `--device cpu`
  ([running on a PC](06-dev-mode.md)), or `classical baseline`.

**Waterfall** (main area). Frequency runs left to right and time runs top to bottom, with the
newest data on top.

- Colour encodes power in the model's input window: dark = 43 dB (noise), light = 90 dB
  (strong). This is exactly what the model sees.
- **Orange** pixels are flagged as RFI by the model.
- Hover over the waterfall to read frequency, time, level and model verdict.
- **Click** to zoom in on that frequency.
- **Pause** (or the Space bar) freezes the picture, so you can point at something and hover over
  it. The source and the model keep running; **Resume** continues with live data, so the rows
  that came in meanwhile are skipped. Pausing only affects your own browser.

**Views**

| View | Shows |
|---|---|
| Overlay | spectrogram with the RFI mask drawn on top (adjustable opacity) |
| Side by side | spectrogram · RFI mask. With the replay and synthetic sources: spectrogram · ground truth · RFI mask · the errors of the mask against the ground truth: **yellow** = false positive (flagged, but not RFI), **red** = false negative (RFI that was missed). Correctly flagged pixels are left out so the errors stand out. Its title shows the F1 score over the rows on screen; hovering a pixel names its outcome. |

**Modes**

| Mode | Covers | Resolution | Speed |
|---|---|---|---|
| Sweep | 24–240 MHz in ~120 tuner hops | 512 channels of 0.42 MHz | one row every few seconds |
| Zoom | 2.4 MHz around a centre frequency | 512 channels of 4.7 kHz | ~100 rows/s, real time |

In sweep mode the known bands are marked above the waterfall: FM broadcast, airband, 2 m
amateur, DAB, and the LOFAR LBA and HBA ranges.

**Controls**

| Control | Effect |
|---|---|
| Sweep / Zoom, Centre + Tune | switch mode; tune the zoom window |
| Overlay opacity | display only |
| Pause / Resume (Space) | freeze the picture in this browser; display only |
| On the spectrogram: Off / Truth / Model / Errors (F cycles) | overlay view: draw nothing, the ground truth (pink), the model's flags (orange), or the model's errors as in the side-by-side errors panel (false positives yellow, false negatives red) on the spectrogram. In Errors, correctly flagged pixels are painted with the background level of their row, as if the RFI were removed, so bright RFI the model did find doesn't distract. Errors are always drawn fully opaque, so the opacity slider doesn't affect them. Truth and Errors need ground truth (replay and synthetic sources). Pause and switch between them to compare the same picture. Display only. |
| Flagging threshold | probability above which a pixel counts as RFI (default 0.5). Lower values flag more. |
| Tuner gain | RTL-SDR gain. Too high overloads the receiver, which makes the whole band look like RFI. |
| Auto-level | shifts the levels so the noise floor sits at 61 dB, where it is in the LOFAR training data (on by default). Turn it off only to experiment. |
| Level offset | manual version of the above: dB added to the receiver levels (turns auto-level off) |

**Live statistics**: rows per second, inference time per 512×512 window (a few ms on the
Metis; 0.1–0.2 s on a PC CPU and seconds on the board's CPU, for comparison),
inferences per second, the percentage flagged now and over time, and dropped rows (non-zero
means something can't keep up).

## A 5-minute demo script

1. **The problem (sweep mode).** "This is the radio spectrum from 24 to 240 MHz, which includes
   LOFAR's high band. The bright vertical lines are man-made transmitters: FM radio, aircraft,
   digital radio. For a radio telescope, all of it is interference that drowns out signals that
   are millions of times weaker."
2. **The detection.** Point at the orange overlay. "A neural network trained on real LOFAR
   observations marks every pixel that contains interference. It runs on the Axelera Metis
   chip on this small board, at a few watts."
3. **Zoom in.** Click the airband (118–137 MHz) or the 2 m amateur band (144–146 MHz), where
   short transmissions come and go. "Now we look at 2.4 MHz in real time, about 100 spectra
   per second. Each 512×512 window is classified in a few milliseconds." Point at the
   inference time.
4. **Side by side.** Switch to *Side by side*. "Left the data, then what the network flags.
   Everything flagged is removed before calibration and imaging." With the replay or
   synthetic source, point at the errors panel on the right: red is interference the network
   missed, yellow is clean data it flagged by mistake. The F1 score above it summarises both.
5. **The trade-off.** Drag the threshold. "Flag too little and interference leaks into the
   science data. Flag too much and you throw away good data."
6. **Ground truth (optional).** Restart with `--source replay` (see
   [deploying](04-deploying.md#changing-options)) to show real LOFAR data next to the expert
   labels.

**Avoid zooming into FM (88–108 MHz)** unless you want to make this point: LOFAR doesn't
observe the FM band, so the network has never seen an FM station. It marks the edges of each
station but not the inside. "A network only knows what it was trained on" is a good story,
but not as the first thing you show.

Talking points: LOFAR produces terabits per second, so flagging has to happen in real time,
close to the antenna. Classical flaggers such as AOFlagger use thresholds. A learned model can
recognise the *shape* of interference. Edge accelerators like the Metis make this feasible at
the station.

## The OpenCV viewer (optional)

A lightweight alternative to the browser, useful for bring-up and debugging. It runs on any
machine that can reach the board:

```bash
pip install pyzmq numpy opencv-python
python viewer/cv_viewer.py --host <board-ip> --scale 1.5
```

| Key | Action |
|---|---|
| `q` / Esc | quit |
| `s` / `z` | sweep / zoom mode |
| `a` / `d` or ← / → | retune the zoom window by −/+1 MHz |
| `+` / `-` | level offset ±2 dB |
| `o` | toggle the overlay panel |
| `t` | cycle the threshold 0.5 → 0.7 → 0.3 |

The browser and the viewer can be used at the same time. Changes made in one show up in the
other.
