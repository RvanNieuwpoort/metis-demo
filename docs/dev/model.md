# Model, data and training

## Task

Pixel-wise binary segmentation of a 512 (time) × 512 (frequency) spectrogram into RFI / clean.

## Network

`training/model.py::build_model` uses `segmentation_models_pytorch.Unet(encoder_name="mobilenet_v2", in_channels=1, classes=1)`:

- Encoder: MobileNetV2 (inverted residuals, depthwise convolutions), initialised from ImageNet.
  smp adapts the first convolution to 1 input channel.
- Decoder: the standard smp U-Net decoder with skip connections.
- Output: one **logit** per pixel. RFI if `sigmoid(logit) > threshold`, i.e. `logit > logit(threshold)`.
- About 6.6 M parameters. It is small and made of int8-friendly operators, which is why it
  was chosen for the Metis. The thesis also tried Swin-UMamba, which did not map well to the
  hardware.

## Data

Zenodo record [6724065](https://doi.org/10.5281/zenodo.6724065),
`LOFAR_Full_RFI_dataset.pkl` (9.97 GB, MD5 `8d830ae478c1fd9c90b527b0de5e54e6`), from
Mesarcik et al. 2022, *Learning to detect RFI in radio astronomy without seeing it*.

```
(X_train, y_train, X_test, y_test)
X: float32 (N, 512, 512, 1)   linear power (LOFAR HBA dynamic spectra)
y: bool    (N, 512, 512, 1)   RFI mask
```

- Training masks come from **AOFlagger** (the LOFAR production flagger), so they are noisy
  labels.
- Test masks are **hand-labelled by experts**. The thesis splits the test set 50/50
  (`random_state=42`) into a **validation** half (model selection, early stopping) and a **test**
  half (final numbers). `training/dataset.py::split_test` reproduces that split.

`training/inspect_dataset.py` prints shapes, the RFI fraction and the dB distribution.

### Loading without 13 GB of RAM (memory mapping)

`pickle.load` of the 10 GB file needs all of it in RAM, and more when DataLoader workers get
copies. Under Python 3.14's default `forkserver` start method, each worker would receive a full
copy. So by default `training/dataset.py::load_dataset` uses `training/lazy_pickle.py`:

1. It walks the pickle with Python's pure-Python unpickler (`pickle._Unpickler`). In protocols
   3–5, numpy writes each array's data as one contiguous raw-bytes opcode (`BINBYTES`,
   `BINBYTES8`, `BYTEARRAY8`). Large ones (≥ 1 MiB) are not read: the loader records the file
   offset and seeks past them.
2. numpy's reconstruction functions (`_reconstruct` + `__setstate__` for protocol ≤ 4,
   `_frombuffer` for protocol 5) are replaced by stubs that collect shape, dtype and order.
3. Each stub becomes a `MappedArray`: a lazily opened, read-only `np.memmap` into the pickle
   file. It pickles as `(path, offset, shape, dtype)`, so workers re-open the map rather than
   receive the data.
4. Splits (`split_test`) and `--limit` are `IndexView`s: index arrays over the base, not copies.
   `split_test` splits `np.arange(n)` with the thesis' `train_test_split` call, which gives
   exactly the same halves.

Only `numpy.*` classes may appear in the pickle; anything else raises `LazyLoadError`. Protocol
0–2 pickles store bytes as latin-1 text and cannot be mapped. For those, and for the old
behaviour, pass `--in-memory`. The data is then read from disk on demand, and the OS page cache
keeps whatever fits in free RAM. Keep the file on a local SSD: under WSL, use the Linux file
system, not `/mnt/c`. Tests: `tests/test_lazy_pickle.py`.

## Preprocessing

The same steps run in training (torch, `training/dataset.py`) and on the board (numpy,
`rfi/preprocess.py`):

```
x = 10·log10(power + 1e-8)          # dB
x = clip(x, 43, 90)                  # >99% of the data
x = (x − 43) / 47 · 2 − 1            # → [−1, 1]
```

Input layout: NCHW `(1, 1, 512, 512)` for PyTorch/ONNX; NHWC int8 on the Metis.

## Loss and optimisation (thesis recipe, unchanged)

| | |
|---|---|
| loss | `0.6 · BCEWithLogits(pos_weight = 9) + 0.4 · (1 − soft Dice)` |
| optimiser | AdamW, lr 1e-3, weight decay 0.04 |
| schedule | 10 epochs linear warm-up (from 1e-6) → cosine annealing over 100 epochs to 1e-6 |
| batch | 96 (`--batch-size`) |
| precision | fp16 autocast + GradScaler; `torch.compile` |
| model selection | composite `0.2·AUROC + 0.4·AUPRC + 0.4·F1` on validation; early stop after 5 epochs without improvement (`--patience`, `PATIENCE=` in the scripts; 0 = off) |

`pos_weight = 9` compensates for class imbalance: RFI is a few percent of the pixels. Dice
optimises overlap directly.

## Quantisation-aware training (fake quant)

The Metis runs int8. During training (`fake_quant=True`, the default) the input passes through
`torch.fake_quantize_per_tensor_affine(x, scale, zero_point, −128, 127)`, so the network learns
on exactly the values the AIPU will see. The thesis used the input scale and zero point of its
own compiled model (`scale = 0.0075422`, `zp = 5`, read with `axmodeltool`), stored in
`rfi/preprocess.py` as `THESIS_QUANT_*`.

**Note on saturation.** With those parameters the largest representable input is
`(127 − 5) · 0.0075422 ≈ 0.92`, which is about 87.3 dB. The top ~3 dB of the window clip. This
follows from the calibration data: very few pixels are that bright, and it hardly matters for
flagging, since such pixels are RFI anyway. A test documents it
(`tests/test_preprocess.py::test_quantize_roundtrip`).

A retrained and recompiled model gets its own input quantisation parameters. The board reads
the real ones from the compiled model ([metis-integration](metis-integration.md)). For training
you can optionally fine-tune a few epochs with them: pass the values to `RFIDataset(...,
quant_scale=, quant_zero=)`.

## Metrics

Pixel-wise, over the whole split (torchmetrics):

- **AUROC**: threshold-free ranking quality. It is inflated by the many easy negatives.
- **AUPRC** (average precision): more informative under class imbalance.
- **F1** at threshold 0.5.

Exact AUROC/AUPRC keep every validation pixel's prediction and label, about 3 MB per
512×512 image. `--metric-bins N` (in `train.py` and `evaluate.py`) computes both on N
probability bins in constant memory. The values are close but not identical, so use the
same setting when you compare runs.

`training/evaluate.py` writes them to `metrics.json` and saves example PNGs. On the board,
`python -m rfi.segmenter` reports the IoU against the ground truth, plus the agreement between
back-ends.

## ONNX export

`training/export_onnx.py`: legacy TorchScript exporter (`dynamo=False`), opset 17, fixed shape
`(1, 1, 512, 512)`, input `input`, output `output` (logits), constant folding. After export it
runs `onnx.checker` and compares onnxruntime with PyTorch (max |Δ| < 1e-3). Checkpoints from
`torch.compile` / DataParallel have `_orig_mod.` / `module.` key prefixes, which
`clean_state_dict` strips.
