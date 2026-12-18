"""Fail with instructions, not a traceback, when run outside the training environment.

The demo's own environment (.venv) deliberately has no PyTorch; training uses .venv-train.
"""

import importlib.util
import sys

_missing = [m for m in ("torch", "segmentation_models_pytorch", "sklearn")
            if importlib.util.find_spec(m) is None]
if _missing:
    sys.exit(
        f"{', '.join(_missing)} not installed in this Python ({sys.executable}).\n"
        "The training scripts need the training environment. Create it once and activate it:\n"
        "    training/setup_env.sh\n"
        "    source .venv-train/bin/activate\n"
        "(or run everything with training/run_all.sh, which does both)")
