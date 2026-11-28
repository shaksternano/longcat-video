"""FastAPI app: job API, file serving, and the static page."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile

from .jobs import Job, JobStore, Worker, new_job_id
from .spec import Mode, ValidationError, validate

STATIC = Path(__file__).parent / "static"
JOB_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")


def create_app(store: JobStore, worker: Worker, modes: list[Mode]) -> FastAPI:
    app = FastAPI(title="LongCat-Video Studio")
    by_id = {m.id: m for m in modes}
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def job_json(job: Job) -> dict:
        d = job.to_json()
        d["queue_position"] = worker.queue_position(job.id) if job.status == "queued" else None
        d["mode_label"] = by_id[job.mode].label if job.mode in by_id else job.mode
        return d

    def get_job(job_id: str) -> Job:
        job = store.get(job_id) if JOB_ID.match(job_id) else None
        if job is None:
            raise HTTPException(404, "No such job")
        return job

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/modes")
    def get_modes():
        return {"modes": [m.to_json() for m in modes]}

    @app.get("/api/status")
    def status():
        jobs = store.list()
        return {**worker.backend.status(),
                "running": worker.current,
                "queued": sum(1 for j in jobs if j.status == "queued"),
                "unload_after_min": worker.unload_after / 60 or None}

    @app.post("/api/settings")
    async def update_settings(request: Request):
        try:
            body = await request.json()
            minutes = float(body["unload_after_min"])
        except (ValueError, KeyError, TypeError):
            raise HTTPException(400, "Expected {\"unload_after_min\": number}")
        if not 0 <= minutes <= 24 * 60:
            raise HTTPException(422, "unload_after_min must be between 0 and 1440")
        worker.unload_after = minutes * 60
        store.save_settings(unload_after_min=minutes)
        return {"unload_after_min": minutes or None}

    @app.post("/api/unload")
    def unload():
        if worker.busy():
            raise HTTPException(409, "A job is running or queued; the model is unloaded once the queue is empty")
        worker.request_unload()
        return {"ok": True}

    @app.get("/api/jobs")
    def list_jobs():
        return {"jobs": [job_json(j) for j in store.list()]}

    @app.get("/api/jobs/{job_id}")
    def read_job(job_id: str):
        return job_json(get_job(job_id))

    @app.post("/api/jobs")
    async def create_job(request: Request):
        form = await request.form()
        mode = by_id.get(str(form.get("mode", "")))
        if mode is None:
            raise HTTPException(400, "Unknown mode")
        try:
            raw = json.loads(str(form.get("params") or "{}"))
        except json.JSONDecodeError:
            raise HTTPException(400, "params must be JSON")
        if not isinstance(raw, dict):
            raise HTTPException(400, "params must be a JSON object")

        uploads: dict[str, UploadFile] = {}
        for key, value in form.multi_items():
            if isinstance(value, UploadFile) and value.filename:
                uploads[key] = value
        # Files from an earlier job ("reuse settings") fill any field not uploaded again.
        reused: dict[str, Path] = {}
        reuse_id = str(form.get("reuse_from") or "")
        if reuse_id:
            src = get_job(reuse_id)
            for name, fn in src.inputs.items():
                if name not in uploads:
                    reused[name] = store.dir(src.id) / "inputs" / fn
        names = {k: v.filename for k, v in uploads.items()}
        names.update({k: p.name for k, p in reused.items() if p.is_file()})

        try:
            params, keep = validate(mode, raw, names)
        except ValidationError as e:
            return JSONResponse({"detail": str(e)}, status_code=422)

        job = Job(id=new_job_id(), mode=mode.id, params=params, inputs={})
        inputs_dir = store.dir(job.id) / "inputs"
        inputs_dir.mkdir(parents=True)
        for name in keep:
            ext = os.path.splitext(names[name])[1].lower()
            dest = inputs_dir / f"{name}{ext}"
            if name in uploads:
                with dest.open("wb") as f:
                    shutil.copyfileobj(uploads[name].file, f, length=1 << 20)
            else:
                shutil.copyfile(reused[name], dest)
            job.inputs[name] = dest.name
        worker.submit(job)
        return job_json(job)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        job = get_job(job_id)
        if job.status == "queued":
            job.status = "cancelled"
            store.save(job)
        elif job.status == "running":
            job.cancel_requested = True
        return job_json(job)

    @app.delete("/api/jobs/{job_id}")
    def delete(job_id: str):
        job = get_job(job_id)
        if job.status == "running":
            raise HTTPException(409, "Cancel the job before deleting it")
        if job.status == "queued":
            job.status = "cancelled"
        store.delete(job.id)
        return {"ok": True}

    @app.get("/files/{job_id}/{name:path}")
    def files(job_id: str, name: str, download: int = 0):
        job = get_job(job_id)
        root = store.dir(job.id).resolve()
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.name in ("job.json",):
            raise HTTPException(404, "No such file")
        headers = {"Cache-Control": "no-cache"}
        if download:
            return FileResponse(path, filename=f"longcat-{job.mode}-{job.id}-{path.name}", headers=headers)
        return FileResponse(path, headers=headers)

    return app

