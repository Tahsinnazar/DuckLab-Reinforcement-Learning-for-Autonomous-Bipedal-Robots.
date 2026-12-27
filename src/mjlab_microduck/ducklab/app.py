"""FastAPI application for DuckLab."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from mjlab_microduck.ducklab.analysis import (
    catalog,
    compare_runs,
    export_run,
    laziness_page,
    learning,
    live_payload,
    overview,
    physical_page,
    recovery_page,
)
from mjlab_microduck.ducklab.hardware import sample_hardware
from mjlab_microduck.ducklab.launcher import (
    launcher_status,
    pause_training,
    resume_training,
    start_training,
    stop_training,
    validate_launch,
)
from mjlab_microduck.ducklab.paths import FRONTEND_DIST
from mjlab_microduck.ducklab.store import init_db
from mjlab_microduck.ducklab.wandb_io import discover_wandb_runs, wandb_status

app = FastAPI(title="DuckLab", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    init_db()
    sample_hardware()  # prime psutil cpu_percent


class LaunchRequest(BaseModel):
    num_envs: int = Field(..., ge=1)
    display_envs: int = Field(..., ge=1)
    max_iterations: int = Field(..., ge=1)
    episode_length_s: float = Field(..., gt=0)
    recovery_timeout_s: float = Field(..., gt=0)
    experiment: str = "B"
    task: str = "standup"
    live: bool = True
    seed: int = 0
    resume: str | None = None


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "app": "DuckLab", "gpu_memory_policy": "dashboard stays on CPU"}


@app.post("/api/train/validate")
def api_train_validate(req: LaunchRequest) -> dict:
    return validate_launch(req.model_dump())


@app.post("/api/train/start")
def api_train_start(req: LaunchRequest) -> dict:
    result = start_training(req.model_dump())
    if not result.get("ok"):
        raise HTTPException(400, result)
    return result


@app.post("/api/train/pause")
def api_train_pause() -> dict:
    result = pause_training()
    if not result.get("ok"):
        raise HTTPException(400, result)
    return result


@app.post("/api/train/resume")
def api_train_resume() -> dict:
    result = resume_training()
    if not result.get("ok"):
        raise HTTPException(400, result)
    return result


@app.post("/api/train/stop")
def api_train_stop() -> dict:
    return stop_training()


@app.get("/api/train/status")
def api_train_status() -> dict:
    return launcher_status()


@app.get("/api/catalog")
def api_catalog() -> dict:
    return catalog()


@app.get("/api/overview")
def api_overview(run_id: str | None = None) -> dict:
    try:
        return overview(run_id)
    except FileNotFoundError:
        raise HTTPException(404, "run not found")


@app.get("/api/live")
def api_live(run_id: str | None = None) -> dict:
    try:
        return live_payload(run_id)
    except FileNotFoundError:
        raise HTTPException(404, "run not found")


@app.get("/api/learning")
def api_learning(run_id: str, smooth: int = 1, tags: str | None = None) -> dict:
    tag_list = [t for t in tags.split(",") if t] if tags else None
    try:
        return learning(run_id, smooth=smooth, tags=tag_list)
    except FileNotFoundError:
        raise HTTPException(404, "run not found")


@app.get("/api/physical")
def api_physical(run_id: str) -> dict:
    try:
        return physical_page(run_id)
    except FileNotFoundError:
        raise HTTPException(404, "run not found")


@app.get("/api/recovery")
def api_recovery(run_id: str) -> dict:
    try:
        return recovery_page(run_id)
    except FileNotFoundError:
        raise HTTPException(404, "run not found")


@app.get("/api/laziness")
def api_laziness(run_id: str) -> dict:
    try:
        return laziness_page(run_id)
    except FileNotFoundError:
        raise HTTPException(404, "run not found")


@app.get("/api/hardware")
def api_hardware() -> dict:
    return sample_hardware()


@app.get("/api/compare")
def api_compare(ids: str = Query(..., description="comma-separated run ids")) -> dict:
    run_ids = [x for x in ids.split(",") if x]
    try:
        return compare_runs(run_ids)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))


@app.get("/api/wandb")
def api_wandb() -> dict:
    return {"status": wandb_status(), "runs": discover_wandb_runs()}


@app.get("/api/export")
def api_export(run_id: str, fmt: str = "json"):
    if fmt not in {"json", "csv"}:
        raise HTTPException(400, "fmt must be json or csv")
    try:
        body, media, filename = export_run(run_id, fmt)
    except FileNotFoundError:
        raise HTTPException(404, "run not found")
    return Response(content=body, media_type=media, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket) -> None:
    await ws.accept()
    run_id = ws.query_params.get("run_id")
    try:
        while True:
            payload = {
                "overview": overview(run_id),
                "live": live_payload(run_id),
                "hardware": sample_hardware(),
            }
            await ws.send_json(payload)
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        return
    except Exception:
        try:
            await ws.close()
        except Exception:
            return


if FRONTEND_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        index = FRONTEND_DIST / "index.html"
        if index.is_file():
            return FileResponse(index)
        raise HTTPException(404, "frontend not built")
else:

    @app.get("/")
    def missing_frontend() -> dict:
        return {
            "ok": False,
            "reason": "frontend dist missing",
            "hint": "run scripts/start_ducklab.sh",
        }
