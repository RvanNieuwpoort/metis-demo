"""Real-time RFI flagging demo: RTL-SDR spectrograms segmented by a U-Net on an Axelera Metis AIPU.

Package layout (see docs/dev/architecture.md):

- :mod:`rfi.preprocess`  -- dB/normalisation/quantisation maths shared with training
- :mod:`rfi.dsp`         -- PSD estimation, sweep stitching and rebinning
- :mod:`rfi.sdr_source`  -- data sources (RTL-SDR zoom/sweep, synthetic, dataset/IQ replay)
- :mod:`rfi.segmenter`   -- inference back-ends (Metis, ONNX, baseline, null)
- :mod:`rfi.protocol`    -- ZMQ / websocket message format
- :mod:`rfi.pipeline`    -- the processing process (source -> segmenter -> ZMQ PUB)
- :mod:`rfi.server`      -- web server (ZMQ SUB -> websocket, REST -> ZMQ control)
"""

__version__ = "0.1.0"
