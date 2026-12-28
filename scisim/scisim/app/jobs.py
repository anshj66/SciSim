"""Background jobs: run tools in threads, report progress, cancel, export."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..core.expr import ExpressionError
from ..core.parameters import ParameterError
from ..core.results import SimulationResult, clean_json
from ..solvers.ode import SolverError, SolverNotApplicable

#: Errors whose message is written for the user.
EXPECTED = (
    ParameterError,
    ExpressionError,
    SolverError,
    SolverNotApplicable,
    ValueError,
    FloatingPointError,
    MemoryError,
)


class Cancelled(Exception):
    pass


class Job:
    def __init__(self, tool, request):
        self.id = uuid.uuid4().hex[:16]
        self.tool, self.request = tool, request
        self.state, self.progress, self.message = "queued", 0.0, ""
        self.payload = self.error = None
        self.result: SimulationResult | None = None
        self.started = time.time()
        self.seconds = 0.0
        self._stop = threading.Event()
        self.done = threading.Event()

    def report(self, fraction, total=None, message=""):
        """Progress callback given to tools; also the point where cancellation takes effect."""
        if self._stop.is_set():
            raise Cancelled
        self.progress = float(max(self.progress, min(1.0, fraction)))
        if message:
            self.message = message

    def cancel(self):
        self._stop.set()

    def run(self):
        self.state = "running"
        t0 = time.perf_counter()
        try:
            self.report(0.0)
            payload = self.tool.execute(self.request, self.report)
            self.result = payload.pop("_result", None)
            self.payload = clean_json(payload)
            self.state = "done"
        except Cancelled:
            self.state = "cancelled"
        except EXPECTED as exc:
            self.state, self.error = "failed", str(exc) or type(exc).__name__
        except Exception as exc:  # a defect: show where, so that it can be reported
            traceback.print_exc()
            self.state, self.error = "failed", f"internal error ({type(exc).__name__}: {exc})"
        finally:
            self.seconds = time.perf_counter() - t0
            self.done.set()

    def status(self) -> dict:
        out = {
            "id": self.id,
            "tool": self.tool.id,
            "state": self.state,
            "progress": self.progress,
            "message": self.message,
            "seconds": self.seconds if self.done.is_set() else time.time() - self.started,
            "error": self.error,
        }
        if self.state == "done":
            out["result"] = self.payload
        return out


class JobManager:
    """Keeps the most recent jobs in memory."""

    def __init__(self, workers=2, keep=24):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="scisim")
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._keep, self._lock = keep, threading.Lock()

    def submit(self, tool, request) -> Job:
        job = Job(tool, request)
        with self._lock:
            active = sum(not j.done.is_set() for j in self._jobs.values())
            if active >= 12:
                raise ValueError("too many runs are waiting; let some finish or cancel them")
            self._jobs[job.id] = job
            while len(self._jobs) > self._keep:
                oldest = next((k for k, j in self._jobs.items() if j.done.is_set()), None)
                if oldest is None:
                    break
                del self._jobs[oldest]
        self._pool.submit(job.run)
        return job

    def get(self, job_id) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise KeyError("this run is no longer in memory; run it again") from None

    def shutdown(self):
        for job in list(self._jobs.values()):
            job.cancel()
        self._pool.shutdown(wait=False, cancel_futures=True)


# -- export ----------------------------------------------------------------------------------------


def _unpack(node):
    """Turn packed arrays back into nested lists."""
    import base64

    if isinstance(node, dict):
        if "b64" in node and "shape" in node:
            raw = np.frombuffer(
                base64.b64decode(node["b64"]), dtype=np.float32 if node["dtype"] == "f4" else np.uint8
            ).reshape(node["shape"])
            if node["dtype"] == "u1":
                raw = node["low"] + raw.astype(float) / 255 * (node["high"] - node["low"])
            return raw
        return {k: _unpack(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_unpack(v) for v in node]
    return node


def export(job: Job, fmt: str) -> tuple[bytes, str, str]:
    """``(content, media type, file name)`` of a finished run as csv, json or npz."""
    if job.state != "done":
        raise ValueError("the run has not finished")
    if fmt not in ("csv", "json", "npz"):
        raise ValueError("choose csv, json or npz")
    media = {"csv": "text/csv; charset=utf-8", "json": "application/json", "npz": "application/octet-stream"}[fmt]
    name = f"scisim-{job.tool.id}.{fmt}"
    if job.result is not None:
        with tempfile.TemporaryDirectory() as folder:
            return job.result.export(Path(folder) / f"run.{fmt}").read_bytes(), media, name
    data = _unpack(job.payload)
    lines = [
        (p["title"], s["name"], s["x"], s["y"]) for p in data["panels"] if p["type"] == "line" for s in p["series"]
    ]
    if fmt == "json":
        return json.dumps(clean_json({"tool": job.tool.id, "request": job.request, **data})).encode(), media, name
    if fmt == "csv":
        rows = ["plot,curve,x,y"]
        quote = lambda s: '"' + str(s).replace('"', '""') + '"'  # noqa: E731
        for title, curve, x, y in lines:
            rows += [
                f"{quote(title)},{quote(curve)},{float(a)!r},{float(b)!r}" for a, b in zip(np.ravel(x), np.ravel(y))
            ]
        return ("\n".join(rows) + "\n").encode(), media, name
    arrays = {}
    for k, p in enumerate(data["panels"]):
        for key, value in p.items():
            if isinstance(value, np.ndarray):
                arrays[f"panel{k}_{key}"] = value
        for j, s in enumerate(p.get("series", [])):
            for key, value in s.items():
                if isinstance(value, np.ndarray):
                    arrays[f"panel{k}_series{j}_{key}"] = value
    buf = io.BytesIO()
    np.savez_compressed(buf, request=json.dumps(clean_json(job.request)), **arrays)
    return buf.getvalue(), media, name
