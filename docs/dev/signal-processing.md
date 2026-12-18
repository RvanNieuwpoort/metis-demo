# Signal processing

All of this lives in `rfi/dsp.py`, `rfi/preprocess.py` and the sources in `rfi/sdr_source.py`.

## From IQ samples to a spectrogram row

The RTL-SDR delivers complex baseband samples (IQ) at `fs = 2.4 MS/s`, centred on the tuned
frequency `fc`. A row of the spectrogram is a power spectral density (PSD) estimate with
`N = 512` frequency channels: the model's input width.

**Welch PSD** (`dsp.psd`, `dsp.psd_rows`): split `K·N` samples into `K` non-overlapping
segments, apply a Hann window `w`, FFT, and average:

```
P[k] = 1/(K · Fs · Σ w²) · Σ_seg |FFT(w · x_seg)[k]|² ,   Fs = 2
```

then `fftshift`, so channel 0 is `fc − fs/2` and channel 511 is just below `fc + fs/2`.

This is *exactly* `matplotlib.mlab.psd(x, NFFT=512)` as used in the thesis, including the
peculiar normalisation `Fs = 2` (mlab's default when no sample rate is passed). We keep it
because the thesis level offset (below) was calibrated against it. A unit test checks the
equivalence.

| Parameter | Zoom | Sweep | |
|---|---|---|---|
| `fs` | 2.4 MS/s | 2.4 MS/s | RTL-SDR's highest rate without dropping samples |
| `N` | 512 | 512 per hop | model width |
| channel width `fs/N` | 4.69 kHz | 4.69 kHz per hop, rebinned to 421.9 kHz | |
| frames per row `K` | `zoom_avg = 48` | `sweep_avg = 16` | |
| time per row | `N·K/fs` = 10.2 ms (~98 rows/s) | one sweep | |

Choosing `K`: averaging K frames reduces the noise standard deviation in dB by about
`4.34/√K` dB. The thesis used `K = 16` (~290 rows/s, about 1.1 dB noise). We default to 48 for
the zoom mode (~98 rows/s, about 0.6 dB). That gives fewer rows/s, which suits the A53, the
browsers and the human eye, and smoother noise. Since the LOFAR training data is heavily
integrated (smooth), lower noise also narrows the domain gap. It can be changed live
(`zoom_avg` parameter).

## DC spike

Zero-IF receivers like the RTL-SDR show an artefact at exactly `fc` (DC offset, LO leakage).
`dsp.fix_dc` replaces the centre channel (±`width`) by the mean of its neighbours. Without it,
the model would correctly flag a constant carrier in the centre of every zoom window.
Disable it with `SdrParams.dc_fix = False`.

## Sweep mode

LOFAR's view of the world is wide-band, but the RTL-SDR only sees 2.4 MHz at a time. Sweep
mode hops the tuner across `[sweep_start_hz, sweep_stop_hz] = [24, 240] MHz`:

1. `dsp.hop_centers`: hop spacing `keep · fs = 0.75 · 2.4 = 1.8 MHz`, giving 120 hops. Only the
   central 75% of each hop's band is used, because the edges suffer from the anti-alias filter
   roll-off.
2. For each hop: set `center_freq`, discard `sweep_settle_samples = 16384` samples (~7 ms,
   PLL settling plus samples still buffered from the previous frequency), then read
   `N·sweep_avg` samples and compute the PSD.
3. `dsp.stitch_sweep`: map all kept fine channels (120 × 384 = 46,080 at 4.69 kHz) onto 512
   output channels of `(240−24)/512 = 421.9 kHz` by **max** (default) or **mean**.

**Why max?** A typical narrowband transmitter (an 8 kHz airband channel, or a CW carrier)
occupies 1–2 of the ~90 fine channels that go into one output channel. A mean dilutes it by
~17 dB, often into the noise. Max keeps it at its true per-channel level, which is what an
observer (and the model) should see. The price is a higher noise floor: the max of ~90
noise samples is a few dB above their mean. Auto-level compensates for that. With `mean`,
noise statistics match the zoom mode better but weak narrowband RFI disappears.

To keep the control channel responsive, `RtlSource._read_sweep` processes 8 hops per call,
so commands are handled at least every ~0.2 s even during a sweep.

The time per sweep is dominated by USB round trips and settling, not by the FFTs. Expect
1–3 s per row on the Portenta. A 512-row sweep window therefore spans 10–25 minutes. The UI
shows the last 128 rows in sweep mode, and the model still gets 512 rows, padded by repeating
the rows received so far (`RollingBuffer.view`).

## Level calibration

The model input maps **43–90 dB** to [−1, 1] (`preprocess.normalize_db`). This window covers
more than 99% of the LOFAR training data's values. RTL-SDR PSD values in dB are around −60,
so an additive offset is needed:

```
model_dB = 10·log10(P) + db_offset
```

- **Default (zoom and sweep): auto-level.** `dsp.LevelControl` estimates the noise floor as
  the median of each row (RFI occupies a minority of channels), smooths it with an exponential
  moving average (α = 0.05), snaps on jumps larger than 10 dB (retune or gain change), and
  sets `db_offset = auto_target_db − floor`. The target is `LOFAR_NOISE_FLOOR_DB = 61`: the
  median of the RFI-free pixels in the LOFAR test split is 60.8 dB. `--level-target` changes
  it; `--no-zoom-auto-level` / `--no-sweep-auto-level` switch to a fixed offset.
- **Fixed offset**: `db_offset = 112` (`RTL_LOFAR_DB_OFFSET`, from the thesis, determined for
  tuner gain 10 dB). The right value depends on gain, antenna and environment. Check with
  `python -m rfi.sdr_source`, which prints the median (noise floor) in the model domain: it
  should be close to 61 dB.

Why the floor matters so much: with the floor at 52 dB, the smooth noise of heavily averaged
zoom rows (about 0.6 dB spread, against about 2 dB in LOFAR data) looks unlike anything in the
training data, and the model flags most of the background. On the synthetic airband scene
that gives F1 0.05; with the floor at 61 dB, F1 1.0.

Both are adjustable live from the UI. Changing the **gain** changes the RTL levels by about
that many dB, so with a fixed offset the model input shifts too. That is why the UI shows the
offset in use.

The **display** colour (`preprocess.db_to_display`) uses the same 43–90 dB window, so the
waterfall shows exactly what the model gets: a black waterfall means the model sees "nothing",
and a white one means everything is saturated.

## Domain gap

The model was trained on LOFAR dynamic spectra (see [model](model.md#data)). RTL-SDR data
differs from them in noise statistics (integration time per pixel), absolute levels, ADC
dynamic range (8 bit), channel width (especially in sweep mode), and the kind of RFI. Expect:

- good behaviour on narrowband carriers and broadband bursts (shape-wise similar);
- sensitivity to the level offset. Keep the noise floor near 61 dB (auto-level does this).
  Far above it, everything looks like RFI; far below it, the model either misses everything or
  (with very smooth noise) flags the background;
- **FM broadcast (88–108 MHz) is mostly missed in zoom mode.** LOFAR does not observe this band
  (LBA 10–90 MHz, HBA 110–240 MHz, FM filtered out), so the training data has no FM stations.
  In a 2.4 MHz zoom window an FM station is a ~40-channel block that is always on; the model
  marks its edges but not its interior (synthetic scene: precision 1.0, recall 0.25). Narrow
  or intermittent signals (airband, 2 m, carriers) are found almost perfectly. Fixing FM would
  need fine-tuning on FM-like data;
- coarser and more "everything" flagging in sweep mode, where 0.42 MHz channels are much
  wider than LOFAR's.

The proper fix is fine-tuning on labelled RTL-SDR data. The `synthetic` source (with exact
ground truth) or the classical `baseline` flagger could provide labels; see
[contributing](contributing.md#ideas).

## Synthetic scene

`SyntheticSource` simulates emitters in Hz: FM stations (180 kHz), DAB blocks (1.536 MHz),
intermittent airband (8 kHz) and 2 m channels (12 kHz) with Markov on/off behaviour, CW
carriers, drifting carriers, and broadband impulses. A row is rendered for any frequency grid,
so sweep and zoom views are consistent. Noise is Gamma(K, 1/K)-distributed: the distribution
of an average of K exponential |FFT|² values. Emitter levels are per-channel SNRs. Ground
truth is "injected power > −3 dB relative to the noise floor".
