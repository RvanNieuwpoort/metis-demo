# Architecture

## Overview

```mermaid
flowchart LR
    subgraph board["Metis Dev System (Portenta X8, 4× A53, 2 GB)"]
        direction LR
        SDR[(RTL-SDR V4)] -- USB IQ 2.4 MS/s --> W
        subgraph P["rfi-pipeline (systemd)"]
            W["SdrWorker process<br/>rfi.sdr_source<br/>USB read, FFT, sweep stitching, levels"]
            M["main process<br/>rfi.pipeline<br/>rolling 512×512 buffer → segmenter"]
            W -- "mp.Queue: Rows (dB)" --> M
            M -- "mp.Queue: commands" --> W
            M <--> AIPU[[Metis AIPU<br/>rfi.segmenter]]
        end
        M -- "ZMQ PUB :5080<br/>batches" --> S
        S -- "ZMQ REQ :5081<br/>control" --> M
        S["rfi-web (systemd)<br/>rfi.server (FastAPI)"]
    end
    S -- "websocket /ws (binary)" --> B[Browser UI<br/>rfi/static]
    B -- "REST /api/*" --> S
    M -- "ZMQ PUB :5080" --> V[OpenCV viewer<br/>viewer/cv_viewer.py]
    V -- "ZMQ REQ :5081" --> M
```

There are three OS processes on the board:

| Process | Code | Does | Why separate |
|---|---|---|---|
| SdrWorker | `rfi/sdr_source.py` (`worker_main`) | owns the dongle; reads IQ; computes PSD rows; applies level offsets; obeys mode/tune/gain commands | Blocking USB reads and FFTs must not stall inference, and vice versa. A separate process (not a thread) avoids the GIL on the 4 small cores. |
| pipeline main | `rfi/pipeline.py` | rolling buffer, inference, publishing, control server | owns the Metis device |
| web server | `rfi/server.py` | serves the UI, relays the stream, forwards REST to control | can be restarted, crash or be absent without touching the SDR/Metis; several clients |

The pipeline does not know about its viewers. It publishes on ZMQ PUB and answers control
requests on ZMQ REP. The web server and the OpenCV viewer are equal clients, and any number of
them may be connected (or none).

## Data flow of one row

1. **SdrWorker**, zoom mode: `read_samples(512 × 48 × k)` → `dsp.psd_rows` (Hann, 512-point
   FFT, mean of 48 frames per row) → `dsp.fix_dc` → `power_to_db` → `LevelControl.apply`
   (+112 dB offset) → `Rows(db, mode, f_start, f_step, epoch, ts)` → `out_q.put_nowait`.
   Sweep mode: 8 hops per `read()` call, one `Rows` per complete sweep
   ([signal-processing](signal-processing.md)).
2. **Pipeline** `on_rows`: on a new `epoch` (retune or mode switch), reset the buffer;
   `normalize_db` → `RollingBuffer.push`; keep `db_to_display` (uint8) and the ground truth
   for publishing.
3. **Pipeline** `maybe_infer`: when ≥ `infer_stride` new rows are pending (always in sweep
   mode, or after 0.5 s), run the segmenter on the full 512×512 window, take the mask of
   the new rows (the bottom of the window), and publish them as one batch.
4. **Server** relays the batch unchanged (re-framed) to every websocket client.
5. **Browser** scrolls its canvases down by n rows and paints the new rows at the top.

Each pixel is classified once, at the moment it is the newest. Its mask is computed with 511
older rows of context, but without any *future* context. The training patches were full
512×512 spectrograms, so the newest rows of the window are the hardest case for the model.
A causal latency/quality trade-off is possible: publish row *r* only after it has *k* rows of
future context. This is not implemented, but would be a small change in `maybe_infer`.

**Replay is different.** Its spectrograms are separate observations played one after the
other. A sliding window would span the join of two of them, and the level jump there looks
like broadband RFI to the model (it flagged 2.7% of the clean pixels near joins, against 0.2%
elsewhere). So `ReplaySource` sends each spectrogram whole in `Rows.patches`, one ahead of
playback, and tags its rows with `segment`/`segment_row`. The pipeline classifies each whole
spectrogram once (`_infer_segments`), exactly like training and `evaluate.py`, and publishes
the rows with the matching slice of that mask. A threshold change re-classifies the current
and next spectrogram. `tests/test_pipeline.py::test_replay_classifies_whole_spectrograms`
checks that the model never gets a mixed window.

## Threading and back-pressure

Nothing in the pipeline blocks on a slow consumer:

| Link | Mechanism | When full |
|---|---|---|
| SdrWorker → pipeline | `mp.Queue(maxsize=64)`, `put_nowait` | rows dropped in the worker (logged) |
| pipeline pending rows | capped at 512 | oldest dropped, counted in `stats.dropped` |
| pipeline → subscribers | ZMQ PUB, `SNDHWM=50` | ZMQ drops for that subscriber |
| server → browser | per-client `asyncio.Queue(20)` | the client's oldest batch is dropped |

The pipeline main loop polls the control socket and the queue every 20 ms. Inference runs in
a single background thread (`ThreadPoolExecutor(max_workers=1)`), at most one job at a time:

1. `maybe_infer()` (main thread): when enough rows are pending and no job is running, it
   snapshots the 512×512 window, moves the pending rows into the job, and submits
   `segmenter.predict`.
2. `collect()` (main thread): when the job is done, it publishes the batch. ZMQ sockets are
   not thread-safe, so all sends stay in the main thread. A result whose epoch is outdated
   (because of a retune while the model ran) is discarded.

On the Metis a job takes a few ms. With the CNN on a CPU (`--device cpu`) it takes 0.1–0.2 s
on a PC and seconds on the board's A53 cores. Rows that arrive meanwhile pile up as pending
and go into the next job, so the stride adapts to the device speed. Control requests and
row intake are never blocked (`tests/test_pipeline.py::test_slow_model_does_not_block_control`).
numpy and onnxruntime release the GIL during inference.

## Choosing the device

`rfi.segmenter.make_segmenter()` combines two settings:

| `--backend` | `--device` | Segmenter |
|---|---|---|
| `cnn` | `metis` | `MetisSegmenter`: compiled int8 model, `axelera.runtime` |
| `cnn` | `cpu` | `CpuSegmenter`: float ONNX model, onnxruntime `CPUExecutionProvider` |
| `cnn` | `auto` | `metis` if `axelera.runtime` imports and `--model` exists, else `cpu` (logged) |
| `baseline` | (ignored) | `BaselineSegmenter` |
| `null` | (ignored) | `NullSegmenter` |

The SDR side has no device dependency: `rfi.sdr_source` only needs pyrtlsdr and the
rtl-sdr-blog `librtlsdr`, so `--source rtl` works on any Linux machine. The service on the
board passes `--device metis` explicitly, so a broken Metis setup fails loudly instead of
silently falling back to the much slower CPU. The model is loaded before the SDR worker
starts, and a missing model or runtime ends the pipeline with exit code 2 and a one-line
explanation.

## Epochs

Every retune or mode switch increments the source's `epoch`. Everything downstream (pipeline
buffer, browser canvases, OpenCV viewer) clears its history when the epoch changes, so rows
from different frequencies are never mixed in one model input or one picture.

## Start-up and failure handling

- If the dongle is missing or fails, the worker reports `("error", msg)`, which ends up in
  `/api/state` and the UI banner. It retries opening it every 2 s. USB read errors close and
  reopen the device.
- If the worker process dies, the pipeline logs and reports it. systemd restarts the service
  on failure (`Restart=on-failure`).
- The web server starts without the pipeline. `/api/*` returns 503 and the websocket waits for
  data.
- SIGTERM/SIGINT stop the pipeline cleanly: the worker gets a `quit` command, and the sockets
  and Metis context are closed.

## Configuration

`rfi/config.py` holds all defaults (`Settings`, `SdrParams`, `ModeParams`), overridable with
the `rfi.pipeline` CLI. "Live" parameters (gain, offset, auto-level, averaging, threshold,
stride) can be changed at runtime through the control channel ([protocol](protocol.md)).
Live changes are not persisted. A restart goes back to the CLI/`/etc/default/rfi-demo`
settings.

## Resource budget (board)

| Item | Approx. |
|---|---|
| USB + FFT, zoom 2.4 MS/s | one A53 core, mostly numpy FFT: 4,700 FFTs/s of 512 points |
| Normalise + quantise + pad per inference | a few ms (numpy on 512×576 int8) |
| Metis inference, 1 core, 25% resources | a few ms per window (thesis model) |
| Data to browsers | ~60 KB/s per client at 100 rows/s |
| RAM | < 300 MB in total |

If the A53 cannot keep up, raise `zoom_avg` (fewer rows/s) or lower the sample rate (see
[signal-processing](signal-processing.md)).
