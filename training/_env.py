"""Fail with instructions, not a traceback, when run outside the training environment.

The demo's own environment (.venv) deliberately has no PyTorch; training uses .venv-train.
"""

import importlib.util
import sys

_missing = [m for m in ("torch", "segmentation_models_pytorch", "sklearn")
            if importlib.util.find_spec(m) is None]
if _missing:
    from pathlib import Path

    venv = Path(__file__).resolve().parent.parent / ".venv-train"
    inside = Path(sys.prefix).resolve() == venv.resolve()
    if inside:
        hint = ("You are in .venv-train, but its setup did not finish. Run training/setup_env.sh "
                "again and check its output for the first ERROR.")
    elif (venv / "bin" / "python").exists():
        hint = ("The training environment exists but is not active. Activate it first:\n"
                "    source .venv-train/bin/activate")
    else:
        hint = ("Create the training environment once, then activate it:\n"
                "    training/setup_env.sh\n"
                "    source .venv-train/bin/activate\n"
                "(or run everything with training/run_all.sh, which does both)")
    sys.exit(f"{', '.join(_missing)} not installed in this Python ({sys.executable}).\n{hint}")
