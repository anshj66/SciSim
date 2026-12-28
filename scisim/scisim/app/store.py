"""Saved experiments: one readable JSON file each."""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path

from .. import __version__
from ..core.results import clean_json, environment

_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")


class ExperimentStore:
    def __init__(self, folder: Path):
        self.folder = Path(folder)

    def _path(self, eid: str) -> Path:
        if not _ID.match(eid):
            raise KeyError("no such experiment")
        return self.folder / f"{eid}.json"

    def save(self, name, tool, request, summary, note="") -> dict:
        name = str(name).strip()[:120]
        if not name:
            raise ValueError("give the experiment a name")
        eid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        record = {
            "id": eid,
            "name": name,
            "note": str(note).strip()[:2000],
            "tool": tool.id,
            "title": tool.title,
            "lab": tool.lab,
            "saved": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "scisim": __version__,
            "environment": environment(),
            "request": request,
            "summary": summary,
        }
        self.folder.mkdir(parents=True, exist_ok=True)
        self._path(eid).write_text(json.dumps(clean_json(record), indent=2, ensure_ascii=False), encoding="utf-8")
        return record

    def list(self) -> list[dict]:
        out = []
        if self.folder.is_dir():
            for path in sorted(self.folder.glob("*.json"), reverse=True):
                try:
                    out.append(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    continue  # a damaged file must not hide the others
        return out

    def get(self, eid) -> dict:
        path = self._path(eid)
        if not path.is_file():
            raise KeyError("no such experiment")
        return json.loads(path.read_text(encoding="utf-8"))

    def delete(self, eid) -> None:
        path = self._path(eid)
        if not path.is_file():
            raise KeyError("no such experiment")
        path.unlink()
