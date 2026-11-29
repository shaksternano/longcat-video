"""FastAPI app: job API, file serving, and the static page."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from .estimate import remaining_for, running_estimate
from .jobs import SECRET_KEYS, Job, JobStore, Worker, new_job_id
from .media import audio_duration
from .plans import model_id, plan, resolve_length
from .spec import Mode, ValidationError, validate

STATIC = Path(__file__).parent / "static"
JOB_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")


def create_app(store: JobStore, worker: Worker, modes: list[Mode]) -> FastAPI:
    app = FastAPI(title="LongCat-Video Studio")
    by_id = {m.id: m for m in modes}
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def estimates() -> dict[str, dict]:
        """Seconds left for the running job, and start time and duration for each queued one."""
        out: dict[str, dict] = {}
        t = worker.timings
        loaded = worker.backend.loaded_id()
        until_free: float | None = 0.0
        running = store.get(worker.current) if worker.current else None
        if running is not None:
            mid = model_id(running.mode, running.params)
            stage_left, until_free = running_estimate(running.progress, t, skip_load=mid == loaded)
            out[running.id] = {"eta": until_free, "stage_eta": stage_left}
            loaded = mid
        queued = sorted((j for j in store.jobs.values() if j.status == "queued"), key=lambda j: j.created_at)
        for job in queued:
            try:
                mid = model_id(job.mode, job.params)
                duration = remaining_for(plan(job.mode, job.params), t, skip_load=mid == loaded)
            except (KeyError, ValueError, TypeError):
                mid, duration = None, None
            out[job.id] = {"start_in": until_free, "eta": None if until_free is None or duration is None
                           else until_free + duration, "duration": duration}
            until_free = out[job.id]["eta"]
            loaded = mid
        return out

    def job_json(job: Job, est: dict | None = None) -> dict:
        d = job.to_json()
        d["queue_position"] = worker.queue_position(job.id) if job.status == "queued" else None
        d["mode_label"] = by_id[job.mode].label if job.mode in by_id else job.mode
        if job.status in ("queued", "running"):
            e = (est if est is not None else estimates()).get(job.id, {})
            d["eta_seconds"] = e.get("eta")
            d["stage_eta_seconds"] = e.get("stage_eta")
            d["start_in_seconds"] = e.get("start_in")
            d["duration_seconds"] = e.get("duration")
            started = job.progress.get("stage_started")
            d["stage_elapsed_seconds"] = max(0.0, time.time() - started) if started else None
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

    def public_settings() -> dict:
        saved = store.llm_settings()
        return {
            "unload_after_min": (worker.unload_after / 60) or None,
            "llm_url": saved.get("llm_url", ""),
            "llm_model": saved.get("llm_model", ""),
            "llm_has_key": bool(saved.get("llm_api_key")),  # the key itself is never sent back
            "llm_key_from_env": bool(os.environ.get("LONGCAT_LLM_API_KEY")) and not saved.get("llm_api_key"),
        }

    @app.get("/api/settings")
    def get_settings():
        return public_settings()

    @app.post("/api/settings")
    async def update_settings(request: Request):
        """Update any of: unload_after_min, llm_url, llm_model, llm_api_key ("" clears the key)."""
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "Expected a JSON object")
        if not isinstance(body, dict):
            raise HTTPException(400, "Expected a JSON object")
        known = {"unload_after_min", "llm_url", "llm_model", "llm_api_key"}
        if not known & body.keys():
            raise HTTPException(400, f"Expected one of: {', '.join(sorted(known))}")
        changes: dict = {}
        if "unload_after_min" in body:
            try:
                minutes = float(body["unload_after_min"])
            except (TypeError, ValueError):
                raise HTTPException(400, "unload_after_min must be a number")
            if not 0 <= minutes <= 24 * 60:
                raise HTTPException(422, "unload_after_min must be between 0 and 1440")
            changes["unload_after_min"] = minutes
        for key in ("llm_url", "llm_model", "llm_api_key"):
            if key in body:
                if not isinstance(body[key], str):
                    raise HTTPException(400, f"{key} must be a string")
                changes[key] = body[key].strip()
        url = changes.get("llm_url")
        if url and not re.match(r"^https?://", url):
            raise HTTPException(422, "The API URL must start with http:// or https://")
        if "unload_after_min" in changes:
            worker.unload_after = changes["unload_after_min"] * 60
        secret = {k: changes.pop(k) for k in SECRET_KEYS if k in changes}
        if secret:
            store.save_secrets(**secret)
        if changes:
            store.save_settings(**changes)
        return public_settings()

    @app.post("/api/llm/models")
    async def llm_models(request: Request):
        """List the models at a URL (the one typed in Settings, before it's saved). Uses the saved key
        unless a new one is given."""
        from .prompt_enhance import EnhanceError, LLMConfig, config_from_settings, list_models

        body = await request.json()
        saved = config_from_settings(store.llm_settings())
        key = body.get("api_key")
        cfg = LLMConfig(url=str(body.get("url") or saved.url).strip().rstrip("/"), model="",
                        api_key=key if isinstance(key, str) and key else saved.api_key)
        try:
            return {"models": await run_in_threadpool(list_models, cfg, worker.llm_transport)}
        except EnhanceError as e:
            raise HTTPException(502, str(e))

    @app.post("/api/unload")
    def unload():
        if worker.busy():
            raise HTTPException(409, "A job is running or queued; the model is unloaded once the queue is empty")
        worker.request_unload()
        return {"ok": True}

    @app.get("/api/jobs")
    def list_jobs():
        est = estimates()
        return {"jobs": [job_json(j, est) for j in store.list()]}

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
        if mode.prompt_from_media and not params.get("prompt"):
            from .prompt_enhance import config_from_settings

            if not config_from_settings(store.llm_settings()).configured:
                return JSONResponse({"detail": "Prompt is required: no LLM is set up in Settings to write one"},
                                    status_code=422)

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
        try:
            durations = {}
            for n, fn in job.inputs.items():
                if n.startswith("audio"):
                    try:
                        durations[n] = audio_duration(inputs_dir / fn)
                    except ValueError:
                        if params.get("length_mode") == "audio":
                            raise
            if durations:
                params["audio_durations"] = durations  # for the time estimate
            resolve_length(mode.id, params, durations)
        except (ValueError, KeyError, OSError) as e:
            shutil.rmtree(store.dir(job.id), ignore_errors=True)
            return JSONResponse({"detail": str(e)}, status_code=422)
        worker.submit(job)
        return job_json(job)

    @app.post("/api/estimate")
    async def estimate(request: Request):
        """Expected run time for a form that hasn't been submitted, from earlier runs' timings."""
        body = await request.json()
        mode = by_id.get(str(body.get("mode", "")))
        if mode is None:
            raise HTTPException(400, "Unknown mode")
        raw = dict(body.get("params") or {})
        durations = {k: float(v) for k, v in (raw.pop("_audio_durations", None) or {}).items()
                     if isinstance(v, (int, float)) and v > 0}
        # Prompt text doesn't change the timing, so an empty prompt still gets an estimate.
        for f in mode.fields:
            if f.required and f.type in ("text", "textarea") and not str(raw.get(f.name) or "").strip():
                raw[f.name] = "x\nx" if f.name == "prompts" else "x"
        # Files don't change the timing either; pretend required ones are present.
        files = {f.name: "x" + (f.accept[0] if f.accept else "") for f in mode.fields if f.type == "file"}
        try:
            params, _ = validate(mode, raw, files)
        except ValidationError as e:
            return {"seconds": None, "reason": str(e)}
        extra: dict = {}
        if params.get("length_mode") == "audio":
            try:
                resolve_length(mode.id, params, durations)
            except KeyError:
                return {"seconds": None, "note": "Add the audio to get a time estimate."}
            except ValueError as e:
                return {"seconds": None, "note": str(e)}
            extra = {"segments": params["num_segments"], "audio_seconds": params["audio_seconds"]}
        elif mode.id == "long":
            extra = {"segments": params["num_segments"]}
        shown = {f.name for f in mode.fields if f.type == "file"}
        params["audio_durations"] = {k: v for k, v in durations.items() if k in shown}
        stages = plan(mode.id, params)
        t = worker.timings
        # The model this job would find loaded: whatever the last queued or running job uses.
        active = sorted((j for j in store.jobs.values() if j.status in ("queued", "running")),
                        key=lambda j: j.created_at)
        loaded = model_id(active[-1].mode, active[-1].params) if active else worker.backend.loaded_id()
        skip_load = model_id(mode.id, params) == loaded
        seconds = remaining_for(stages, t, skip_load=skip_load)
        loads = [s for s in stages if s["kind"].startswith("load:")]
        load_seconds = None if skip_load else remaining_for(loads, t)
        unknown = [s["label"] for s in stages if not (s in loads and skip_load)
                   and not s["kind"].startswith("enhance") and t.get(s["kind"]) is None]
        unknown = list(dict.fromkeys(unknown))
        # How many runs the estimate rests on: the least-timed generation stage.
        runs = min((t.get(s["kind"]) or {}).get("n", 0) for s in stages
                   if s not in loads and not s["kind"].startswith("enhance"))
        est = estimates()
        wait = 0.0
        for j in active:
            e = est.get(j.id, {}).get("eta")
            wait = None if e is None or wait is None else max(wait, e)
        return {"seconds": seconds, "includes_load": not skip_load, "load_seconds": load_seconds,
                "unknown_stages": unknown,
                "runs": runs, "queue_wait": wait if active else 0.0, **extra}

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

