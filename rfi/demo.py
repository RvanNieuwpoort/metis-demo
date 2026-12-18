"""One-command launcher: starts ``rfi.pipeline`` and ``rfi.server`` together.

Convenient for development and for running the demo by hand::

    python -m rfi.demo --source synthetic --backend baseline      # no hardware, no model
    python -m rfi.demo --source synthetic --device cpu            # trained CNN on this CPU
    python -m rfi.demo --source rtl --device cpu                  # RTL-SDR on a PC
    python -m rfi.demo --source rtl --device metis                # on the board

All options except ``--port`` are passed to ``rfi.pipeline`` (see
``python -m rfi.pipeline --help``). On the board the systemd services in
``deploy/`` run the two processes separately instead.
"""

from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import time


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m rfi.demo",
        description="Start pipeline + web server. Unknown options go to rfi.pipeline.")
    ap.add_argument("--port", type=int, default=8000, help="web UI port")
    a, pipeline_args = ap.parse_known_args(argv)

    procs = [
        subprocess.Popen([sys.executable, "-m", "rfi.pipeline", *pipeline_args]),
        subprocess.Popen([sys.executable, "-m", "rfi.server", "--port", str(a.port)]),
    ]
    print(f"\n  RFI demo: open http://localhost:{a.port}  (Ctrl-C to stop)\n", flush=True)

    def stop(*_):
        for p in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)

    signal.signal(signal.SIGTERM, stop)
    try:
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        stop()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
    sys.exit(max((p.returncode or 0) for p in procs))


if __name__ == "__main__":
    main()
