"""FastAPI dashboard server. Reads a run directory written by the pipeline (works live or for replay).

Endpoints
  GET  /                 single-page dashboard
  GET  /api/state        latest analytics state (counts, queues, speeds, signals, recommendation)
  GET  /api/events       recent events (?type=red_light&limit=100)
  POST /api/signal       manual signal state {"group": "main", "state": "red"} (manual mode)
  GET  /live.jpg         latest annotated frame
  GET  /snapshots/{f}    violation snapshot
  GET  /healthz          liveness
"""
from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, field_validator

DASHBOARD = Path(__file__).resolve().parent / "dashboard" / "index.html"


class SignalUpdate(BaseModel):
    group: str
    state: str

    @field_validator("state")
    @classmethod
    def _valid(cls, v: str) -> str:
        if v not in {"red", "yellow", "green", "unknown"}:
            raise ValueError("state must be red | yellow | green | unknown")
        return v


def create_app(run_dir: str | Path) -> FastAPI:
    rd = Path(run_dir).resolve()
    app = FastAPI(title="TrafficEye", version="0.1.0")

    def _state() -> dict[str, Any]:
        p = rd / "state.json"
        if not p.exists():
            return {"status": "waiting for pipeline", "run_dir": rd.name}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            return {"status": "state being written"}

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(DASHBOARD.read_text(encoding="utf-8"))

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"ok": True, "run_dir": rd.name, "state": (rd / "state.json").exists()}

    @app.get("/api/state")
    def state() -> JSONResponse:
        return JSONResponse(_state(), headers={"Cache-Control": "no-store"})

    @app.get("/api/events")
    def events(type: str | None = None, limit: int = Query(100, ge=1, le=5000)) -> list[dict[str, Any]]:
        p = rd / "events.jsonl"
        if not p.exists():
            return []
        out: deque[dict[str, Any]] = deque(maxlen=limit)
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue  # partially written last line
                if type is None or rec.get("type") == type:
                    out.append(rec)
        return list(reversed(out))

    @app.post("/api/signal")
    def set_signal(upd: SignalUpdate) -> dict[str, Any]:
        st = _state()
        groups = st.get("signal_groups")
        if groups is not None and upd.group not in groups:
            raise HTTPException(404, f"unknown signal group {upd.group!r}")
        if st.get("signal_mode") not in (None, "manual"):
            raise HTTPException(409, f"signal mode is {st.get('signal_mode')!r}; manual updates are ignored")
        p = rd / "signal_override.json"
        cur: dict[str, str] = {}
        if p.exists():
            try:
                cur = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                cur = {}
        cur[upd.group] = upd.state
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(cur), encoding="utf-8")
        os.replace(tmp, p)
        return {"ok": True, "override": cur}

    @app.get("/live.jpg")
    def live() -> FileResponse:
        p = rd / "live.jpg"
        if not p.exists():
            raise HTTPException(404, "no frame yet")
        return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/snapshots/{name}")
    def snapshot(name: str) -> FileResponse:
        if "/" in name or "\\" in name or ".." in name or not name.endswith(".jpg"):
            raise HTTPException(400, "bad name")
        p = rd / "snapshots" / name
        if not p.exists():
            raise HTTPException(404, "not found")
        return FileResponse(p, media_type="image/jpeg")

    return app
