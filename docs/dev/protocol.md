# Protocols

Implemented in `rfi/protocol.py` (Python) and `rfi/static/app.js` (browser). The OpenCV viewer
has its own small copy of the decoder, so it stays stand-alone.

## Ports

| Port | Socket (pipeline side) | Purpose |
|---|---|---|
| 5080 | ZMQ `PUB` (bind) | data stream |
| 5081 | ZMQ `REP` (bind) | control |
| 8000 | HTTP (`rfi.server`) | UI, websocket `/ws`, REST `/api/*` |

## Data stream (ZMQ PUB :5080)

One **multipart** message per batch of newly segmented rows:

| Frame | Content |
|---|---|
| 0 | header, UTF-8 JSON |
| 1 | power: `uint8[n_rows × width]`, row-major, oldest row first; `0..255` ≙ `43..90` dB |
| 2 | mask: `np.packbits(bool[n_rows × width])`, MSB first; 1 = RFI |
| 3 | *(only if `has_gt`)* ground-truth mask, same encoding |

Header:

```json
{
  "v": 1,
  "row_id": 123456,          // id of the first row in this batch (ids are consecutive)
  "n_rows": 32,
  "width": 512,
  "mode": "zoom",            // "sweep" | "zoom" | "replay"
  "f_start": 98800000.0,     // Hz, lower edge of channel 0 (0 for replay: unknown)
  "f_step": 4687.5,          // Hz per channel (0 for replay)
  "epoch": 3,                // changes on retune/mode switch: clear your history
  "ts": 1766063400.12,       // unix time of the newest row
  "has_gt": false,
  "stats": {
    "rows_per_s": 97.8, "infer_ms": 4.1, "infer_per_s": 3.0, "dropped": 0,
    "flagged_pct": 2.7, "source": "rtl", "db_offset": 112.0,
    "backend": "metis",      // metis | cpu (the CNN on that device) | baseline | null
    "filled": 512            // rows of real history in the model window (<512 just after a retune)
  }
}
```

The centre frequency of channel `c` is `f_start + (c + 0.5)·f_step`. Subscribers should set
socket options before `connect` and must tolerate gaps in `row_id` (dropped batches).

## Websocket (`/ws`, server → browser)

One binary message per batch: the ZMQ frames concatenated, with a length-prefixed header:

```
uint32 little-endian  header length L
L bytes               header JSON (as above, plus "sizes": [len(power), len(mask), len(gt) or 0])
sizes[0] bytes        power
sizes[1] bytes        mask (packbits)
sizes[2] bytes        ground truth (packbits), if present
```

The browser does not send anything on the websocket. Control uses REST.

## Control (ZMQ REP :5081)

Request and reply are JSON. Every reply has `"ok": true|false` and, on failure, `"error"`.

| Request | Effect |
|---|---|
| `{"cmd": "state"}` (also `ping`, `stats`) | returns `source`, `backend` (`metis`, `cpu`, `baseline` or `null`), `busy` (inference running), `threshold`, `infer_stride`, `source_state`, `stats`, `error` |
| `{"cmd": "mode", "mode": "sweep"\|"zoom"}` | switch mode (only modes listed in `source_state.modes`) |
| `{"cmd": "tune", "center_hz": 98.0e6}` | tune the zoom window and switch to zoom (24–1766 MHz; only if `source_state.tunable`) |
| `{"cmd": "params", ...}` | any subset of the parameters below |

Parameters:

| Key | Handled by | |
|---|---|---|
| `threshold` | pipeline | flagging probability, 0.01–0.99 |
| `infer_stride` | pipeline | 1–512 rows |
| `gain` | source | dB or `"auto"` |
| `db_offset` | source | dB, current mode |
| `auto_level` | source | bool, current mode |
| `auto_target_db` | source | dB, current mode |
| `zoom_avg` | source | FFT frames per zoom row |

`source_state` example (RTL source):

```json
{"mode": "zoom", "modes": ["sweep", "zoom"], "epoch": 3, "tunable": true, "center_hz": 98.0e6,
 "gain": 10.0, "db_offset": 112.0, "auto_level": false, "auto_target_db": 55.0,
 "sweep_start_hz": 24e6, "sweep_stop_hz": 240e6, "zoom_avg": 48}
```

Commands are forwarded to the SdrWorker asynchronously. The reply confirms acceptance, and the
new state shows up in the next `state` reply and in the data stream (new `epoch`).

Use a fresh REQ socket per request, or recreate it after a timeout: a REQ socket that missed a
reply is stuck.

## REST API (`rfi.server`)

| Method | Path | Body | → |
|---|---|---|---|
| GET | `/api/state` | | control `state` reply + `web_clients` |
| POST | `/api/mode` | `{"mode": "zoom"}` | `{"ok": true}` |
| POST | `/api/tune` | `{"center_hz": 98e6}` | `{"ok": true}` |
| POST | `/api/params` | `{"db_offset": 110, "auto_level": false}` | `{"ok": true}` |

Errors: 400 (rejected by the pipeline, with `detail`), 422 (bad request), 503 (pipeline not
responding). Interactive docs at `http://<board>:8000/docs` (FastAPI).

```bash
curl -s http://<board>:8000/api/state | python -m json.tool
curl -s -XPOST http://<board>:8000/api/tune -H 'content-type: application/json' -d '{"center_hz": 121.5e6}'
```
