# Web front-end

`rfi/static/index.html`, `style.css`, `app.js`: plain HTML/CSS/JS, no framework and no build
step. The server serves them from `/` and `/static/`.

## Rendering pipeline

```
websocket batch ─► onBatch()
                    ├─ unpack power / mask / gt (packbits → bytes)
                    ├─ shift history arrays (S.pow, S.mask, S.gt, S.rowTime) down by n
                    └─ for each offscreen layer canvas (512 × 512):
                         scroll down by n  (drawImage onto itself, globalCompositeOperation = "copy")
                         putImageData(new rows) at the top
render() [requestAnimationFrame, only when dirty]
                    └─ draw layers scaled into panels (imageSmoothing off), axes, bands, crosshair
```

Offscreen layers, each 512×512, one pixel per channel/row:

| Layer | Content |
|---|---|
| `pow` | power through the colour LUT (opaque) |
| `mask` | RFI pixels orange, others transparent |
| `gt` | ground-truth pixels pink, others transparent |
| `diff` | errors against the ground truth: false positive yellow, false negative red; agreement (true positive and negative) transparent |

The *overlay* view draws `pow`, then `mask` with `globalAlpha = opacity`. *Side by side* draws
`pow | mask` as separate panels, or `pow | gt | mask | diff` when the batches carry ground truth. The `diff`
panel title shows the F1 over the visible rows (`scoreVisible()`, recomputed per batch). True positives
are not drawn, because in RFI-dense scenes they hide the errors; the hover tooltip still names
every pixel's outcome.

Gotcha: scrolling a canvas by drawing it onto itself must use the `"copy"` composite
operation. With the default `source-over`, transparent pixels of the shifted image leave the
old pixels underneath in place, and flags smear into stripes.

Newest data is at the top. `S.rowTime[r]` holds the estimated timestamp of display row `r`
(the batch timestamp minus `k / rows_per_s`), which the time axis and tooltip use. In sweep
mode only the newest 128 rows are displayed (`displayRows()`), because a sweep row takes
seconds.

When the batch header's `epoch`, `mode`, `width` or frequency grid changes, all history is
cleared (`resetHistory`).

## Colour

Colour roles were chosen with a data-visualisation checklist:

- **Power**: a single-hue sequential ramp (blue, dark → light), `RAMP_STOPS` in `app.js`.
  Low power recedes into the dark surface and strong signals are light. A multi-hue map such as
  viridis would make its yellow highs compete with the overlay colour.
- **RFI flags**: orange `#e76624`, a hue far from the blue ramp so the overlay stays readable
  at any power.
- **Ground truth**: pink `#d95bbf`, a different identity from the model's flags. It is also drawn
  over the spectrogram in the overlay view, so it needs a hue far from the blue ramp (an earlier
  violet was barely visible there).
- Text uses the text colours, never the series colours. Status (connection, errors) uses an
  icon/shape plus a label, not colour alone.
- A legend shows the ramp with its dB range and the meaning of orange/pink.
  `legend-rfi` names the active back-end ("RFI flagged by CNN on Metis").

The ramp is mirrored in `viewer/cv_viewer.py::blue_lut` so both viewers look the same.

## Interaction

- **Hover**: crosshair on all panels plus a tooltip with frequency, time, level (dB, decoded
  from the uint8), model verdict and ground truth.
- **Click** (when `source_state.tunable`): `POST /api/tune` at the clicked frequency.
- **On the spectrogram: Off / Truth / Model / Errors** (buttons or F, overlay view only):
  `S.flags` (`"off"`, `"gt"`, `"mask"`, `"diff"`) decides which layer `render()` draws over
  `pow`. *Truth* and *Errors* are disabled without ground truth. *Errors* first draws the `tp`
  layer (always opaque): true positives painted with their row's background level, the mean of
  the pixels that neither mask nor ground truth flags (per row, because replayed spectrograms
  differ in level). Bright RFI the model found then looks removed instead of resembling the
  yellow false positives. The side-by-side errors panel doesn't need it (dark background). The errors themselves are
  also drawn opaque, ignoring the opacity slider: blended at 60% the red turned purple on the
  blue ramp and was hard to see. Rendering works from the kept layers, so it also works while
  paused. The legend shows only the colours on screen.
- **Pause** (button or Space): `ws.onmessage` drops batches while `S.paused`, so the history,
  stats and tooltip stay consistent with the frozen picture. Nothing is sent to the server. Mouse
  clicks blur buttons, so Space pauses instead of pressing the last clicked button again.
- **Controls** send `POST /api/mode|tune|params`. Sliders are debounced (200–250 ms).
- `pollState()` (every 2 s, `GET /api/state`) updates badges, the error banner, enabled
  modes and control values. Controls the user touched in the last 3 s are not overwritten.
- The websocket reconnects every 1.5 s after a disconnect.

## Adding a view

1. Add an offscreen layer in `layers` and fill it in `onBatch` (per-pixel loop).
2. Add an entry to `panels()` for the *split* view, or composite it in the overlay branch of
   `render()`.
3. Add a legend entry in `index.html` if it introduces a new colour role.

## Performance

Per batch the JS loop touches `n × 512` pixels per layer. At 100 rows/s that is ~200k pixel
writes per second, which is trivial. Rendering only happens on `requestAnimationFrame` when
something changed, scaled by the GPU via `drawImage`.
