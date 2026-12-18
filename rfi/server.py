"""Web server: serves the UI, relays the ZMQ data stream to websockets and REST calls to control.

    browser <--websocket /ws-- server <--ZMQ SUB-- pipeline :5080
    browser --REST /api/*--> server --ZMQ REQ--> pipeline :5081

Run with ``python -m rfi.server`` (see ``--help``) or ``uvicorn rfi.server:app``
(then configure with the environment variables ``RFI_PIPELINE_HOST``,
``RFI_DATA_PORT``, ``RFI_CONTROL_PORT``). API reference: docs/dev/protocol.md.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
from pathlib import Path

import zmq
import zmq.asyncio
from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import protocol
from .config import CONTROL_PORT, DATA_PORT, WEB_PORT

LOG = logging.getLogger("rfi.server")
STATIC = Path(__file__).parent / "static"


class Hub:
    """Owns the ZMQ sockets and the set of connected websocket clients."""

    def __init__(self, host: str, data_port: int, control_port: int):
        self.host, self.data_port, self.control_port = host, data_port, control_port
        self.ctx = zmq.asyncio.Context.instance()
        self.clients: dict[WebSocket, asyncio.Queue] = {}
        self.req_lock = asyncio.Lock()
        self.req: zmq.asyncio.Socket | None = None
        self.task: asyncio.Task | None = None
        self.batches = 0

    async def start(self) -> None:
        self.task = asyncio.create_task(self._relay())

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.task

    async def _relay(self) -> None:
        sub = self.ctx.socket(zmq.SUB)
        # options BEFORE connect (the thesis viewer set CONFLATE after connect, which is ignored)
        sub.setsockopt(zmq.RCVHWM, 100)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.connect(f"tcp://{self.host}:{self.data_port}")
        LOG.info("subscribed to tcp://%s:%d", self.host, self.data_port)
        try:
            while True:
                frames = await sub.recv_multipart()
                self.batches += 1
                if not self.clients:
                    continue
                msg = protocol.frames_to_ws(frames)
                for q in self.clients.values():
                    if q.full():  # slow client: drop its oldest batch, never block the relay
                        with contextlib.suppress(asyncio.QueueEmpty):
                            q.get_nowait()
                    q.put_nowait(msg)
        finally:
            sub.close(0)

    def _new_req(self) -> zmq.asyncio.Socket:
        s = self.ctx.socket(zmq.REQ)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(f"tcp://{self.host}:{self.control_port}")
        return s

    async def control(self, req: dict, timeout: float = 2.0) -> dict:
        """Send one control request to the pipeline and wait for the reply."""
        async with self.req_lock:
            if self.req is None:
                self.req = self._new_req()
            await self.req.send(json.dumps(req).encode())
            if await self.req.poll(int(timeout * 1000)):
                return json.loads(await self.req.recv())
            # REQ sockets are stuck after a lost reply: recreate
            self.req.close(0)
            self.req = None
            raise HTTPException(503, "pipeline not responding (is rfi.pipeline running?)")


hub = Hub(os.environ.get("RFI_PIPELINE_HOST", "127.0.0.1"),
          int(os.environ.get("RFI_DATA_PORT", DATA_PORT)),
          int(os.environ.get("RFI_CONTROL_PORT", CONTROL_PORT)))


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    await hub.start()
    yield
    await hub.stop()


app = FastAPI(title="RFI demo", lifespan=lifespan)


@app.middleware("http")
async def revalidate(request, call_next):
    """Let browsers keep the page and its files, but check with the server on every load
    (cheap: unchanged files get a 304). Without this, a browser may keep running an old
    app.js after an update until the cache is cleared by hand."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.websocket("/ws")
async def ws(websocket: WebSocket) -> None:
    await websocket.accept()
    q: asyncio.Queue = asyncio.Queue(maxsize=20)
    hub.clients[websocket] = q
    LOG.info("client connected (%d total)", len(hub.clients))
    try:
        while True:
            await websocket.send_bytes(await q.get())
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        hub.clients.pop(websocket, None)
        LOG.info("client disconnected (%d left)", len(hub.clients))


@app.get("/api/state")
async def api_state() -> dict:
    """Current settings, source state, statistics and last error of the pipeline."""
    return {**(await hub.control({"cmd": "state"})), "web_clients": len(hub.clients)}


@app.post("/api/mode")
async def api_mode(body: dict = Body(..., examples=[{"mode": "zoom"}])) -> dict:
    """Switch between "sweep" and "zoom"."""
    return _check(await hub.control({"cmd": "mode", "mode": body.get("mode")}))


@app.post("/api/tune")
async def api_tune(body: dict = Body(..., examples=[{"center_hz": 100e6}])) -> dict:
    """Tune the zoom window (switches to zoom mode)."""
    if "center_hz" not in body:
        raise HTTPException(422, "center_hz required")
    return _check(await hub.control({"cmd": "tune", "center_hz": body["center_hz"]}))


@app.post("/api/params")
async def api_params(body: dict = Body(..., examples=[{"db_offset": 112, "threshold": 0.5}])) -> dict:
    """Change gain, db_offset, auto_level, auto_target_db, zoom_avg, threshold, infer_stride."""
    allowed = {"gain", "db_offset", "auto_level", "auto_target_db", "zoom_avg", "threshold",
               "infer_stride"}
    unknown = set(body) - allowed
    if unknown:
        raise HTTPException(422, f"unknown parameters {sorted(unknown)}; allowed {sorted(allowed)}")
    return _check(await hub.control({"cmd": "params", **body}))


def _check(reply: dict) -> dict:
    if not reply.get("ok"):
        raise HTTPException(400, reply.get("error", "rejected"))
    return reply


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    ap = argparse.ArgumentParser(prog="python -m rfi.server", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0", help="HTTP listen address")
    ap.add_argument("--port", type=int, default=WEB_PORT, help="HTTP port")
    ap.add_argument("--pipeline", default=hub.host, help="host running rfi.pipeline")
    ap.add_argument("--data-port", type=int, default=hub.data_port)
    ap.add_argument("--control-port", type=int, default=hub.control_port)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    hub.host, hub.data_port, hub.control_port = a.pipeline, a.data_port, a.control_port
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
