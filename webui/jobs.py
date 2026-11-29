"""Job records, on-disk storage, and the single GPU worker thread."""

from __future__ import annotations

import json
import logging
import os
import queue
import secrets
import shutil
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from . import progress
from .estimate import JOB_ALPHA, Timings, blend, measure

log = logging.getLogger("webui")

ACTIVE = ("queued", "running")
SECRET_KEYS = ("llm_api_key",)


@dataclass
class Job:
    id: str
    mode: str
    params: dict
    inputs: dict[str, str]  # field name -> filename inside inputs/
    status: str = "queued"  # queued | running | done | failed | cancelled
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    outputs: list[dict] = field(default_factory=list)  # [{file, label, primary, partial}]
    progress: dict = field(default_factory=dict)
    cancel_requested: bool = False

    def to_json(self) -> dict:
        d = asdict(self)
        d.pop("cancel_requested")
        d["cancelling"] = self.cancel_requested and self.status in ACTIVE
        return d


def new_job_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)


class JobStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.jobs: dict[str, Job] = {}
        self._migrate_secrets()
        self._load()

    # -- server settings (changed from the UI, kept across restarts) -----------
    def settings(self) -> dict:
        return self._read_json("settings.json")

    def save_settings(self, **values) -> None:
        with self.lock:
            self._write_json("settings.json", {**self.settings(), **values})

    # -- secrets, in their own file that only the owner can read ----------------
    def secrets(self) -> dict:
        return self._read_json("secrets.json")

    def save_secrets(self, **values: str) -> None:
        """Save secrets; an empty value removes that secret."""
        with self.lock:
            data = {k: v for k, v in {**self.secrets(), **values}.items() if v}
            self._write_json("secrets.json", data, mode=0o600)

    def llm_settings(self) -> dict:
        return {**self.settings(), **self.secrets()}

    def _migrate_secrets(self) -> None:
        """Move secrets that older versions kept in settings.json."""
        data = self.settings()
        found = {k: data.pop(k) for k in SECRET_KEYS if k in data}
        if not found:
            return
        kept = {k: v for k, v in found.items() if v}
        if kept:
            self.save_secrets(**kept)  # written before it's removed from the other file
        self._write_json("settings.json", data)

    def _read_json(self, name: str) -> dict:
        try:
            return json.loads((self.root / name).read_text())
        except (OSError, ValueError):
            return {}

    def _write_json(self, name: str, data: dict, mode: int = 0o666) -> None:
        tmp = self.root / f"{name}.tmp"
        tmp.unlink(missing_ok=True)  # a leftover file would keep its old permissions
        with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode), "w") as f:
            f.write(json.dumps(data, indent=2))
        os.replace(tmp, self.root / name)

    def _load(self) -> None:
        for d in sorted(self.root.iterdir()):
            meta = d / "job.json"
            if not meta.is_file():
                continue
            try:
                data = json.loads(meta.read_text())
                data.pop("cancelling", None)
                job = Job(**data)
            except Exception as e:  # corrupt or foreign file: skip it
                log.warning("skipping %s: %s", meta, e)
                continue
            if job.status in ACTIVE:
                job.status = "failed"
                job.error = "Interrupted: the server stopped before this job finished."
                job.finished_at = job.finished_at or time.time()
                job.progress = {}
                for o in job.outputs:
                    o["partial"] = False
                self._write(job)
            self.jobs[job.id] = job

    def dir(self, job_id: str) -> Path:
        return self.root / job_id

    def _write(self, job: Job) -> None:
        d = self.dir(job.id)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "job.json.tmp"
        tmp.write_text(json.dumps(job.to_json(), indent=2))
        os.replace(tmp, d / "job.json")

    def save(self, job: Job) -> None:
        with self.lock:
            self._write(job)

    def add(self, job: Job) -> None:
        with self.lock:
            self.jobs[job.id] = job
            self._write(job)

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def list(self) -> list[Job]:
        with self.lock:
            return sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)

    def delete(self, job_id: str) -> None:
        with self.lock:
            self.jobs.pop(job_id, None)
            shutil.rmtree(self.dir(job_id), ignore_errors=True)


class JobContext:
    """What a generator sees: its parameters, input files, and progress hooks."""

    def __init__(self, job: Job, store: JobStore, timings: "Timings | None" = None):
        self.job = job
        self.store = store
        self.timings = timings
        self.dir = store.dir(job.id)
        self.params = job.params
        self._step_times: list[float] = []
        self._first_step: float | None = None

    def input(self, name: str) -> Path | None:
        fn = self.job.inputs.get(name)
        return self.dir / "inputs" / fn if fn else None

    def path(self, name: str) -> Path:
        return self.dir / name

    def tmp_dir(self) -> Path:
        d = self.dir / "tmp"
        d.mkdir(exist_ok=True)
        return d

    # -- progress -----------------------------------------------------------
    def set_stages(self, plan: list[dict]) -> list[str]:
        """Start progress tracking from a plan (see plans.py).

        Returns the labels of the generator's own stages, without the prompt-enhance stage the
        worker runs first. Calling it again with the same plan keeps the progress so far.
        """
        from .plans import ENHANCE

        labels = [s["label"] for s in plan]
        if self.job.progress.get("stages") != labels:
            self.job.progress = {"stages": labels, "plan": plan, "stage": -1, "step": 0, "steps": 0,
                                 "stage_started": time.time(), "sec_per_step": None, "detail": ""}
        return [label for label in labels if label != ENHANCE]

    def stage(self, label: str, detail: str = "") -> None:
        self.check_cancel()
        self.finish_stage()
        p = self.job.progress
        stages = p.setdefault("stages", [])
        if label not in stages:
            stages.append(label)
            p.setdefault("plan", []).append({"label": label, "kind": "", "steps": 0})
        p.update(stage=stages.index(label), step=0, steps=0, stage_started=time.time(),
                 sec_per_step=None, detail=detail)
        self._step_times = []
        self._first_step = None
        log.info("[%s] %s %s", self.job.id, label, detail)

    def finish_stage(self) -> None:
        """Record how long the current stage took, for later time estimates."""
        p = self.job.progress
        idx = p.get("stage", -1)
        plan = p.get("plan") or []
        if self.timings is None or not 0 <= idx < len(plan) or not plan[idx]["kind"]:
            return
        kind = plan[idx]["kind"]
        duration = time.time() - p["stage_started"]
        if kind.startswith("load:") and duration < 3:
            return  # the model was already loaded; don't drag the load average down
        steps = p.get("steps") or 0
        sps = None
        if steps and self._first_step is not None and len(self._step_times) >= 2:
            sps = (self._step_times[-1] - self._first_step) / max(1, p.get("step", 0))
        self.timings.record(kind, duration, steps, sps, planned_steps=plan[idx]["steps"])
        new = measure(duration, steps, sps, plan[idx]["steps"])
        measured = p.get("measured") or {}
        p["measured"] = {**measured, kind: blend(measured.get(kind), new, JOB_ALPHA)}

    def detail(self, text: str) -> None:
        self.job.progress["detail"] = text

    def on_step(self, done: int, total: int) -> None:
        p = self.job.progress
        now = time.time()
        if done == 0:
            self._step_times = [now]
            self._first_step = now
        else:
            self._step_times.append(now)
            ts = self._step_times[-10:]
            if len(ts) >= 2:
                p["sec_per_step"] = (ts[-1] - ts[0]) / (len(ts) - 1)
        p["step"], p["steps"], p["step_at"] = done, total, now
        self.check_cancel()

    def check_cancel(self) -> None:
        if self.job.cancel_requested:
            raise progress.Cancelled()

    def interruptible(self):
        """Make Cancel work inside calls that never reach check_cancel()."""
        return progress.interruptible(lambda: self.job.cancel_requested)

    def run_abandonable(self, fn: Callable[[Callable[[int, int], None]], None]) -> None:
        """Run ``fn`` on its own thread and return when it's done, or raise Cancelled and leave it behind.

        For waits that can't be interrupted, such as an LLM reply. ``fn`` gets a progress callback,
        which also stops it at its next step after a cancel.
        """
        error: list[BaseException] = []

        def on_step(done: int, total: int) -> None:
            self.check_cancel()  # before touching the progress of a job that may be over
            self.on_step(done, total)

        def target():
            try:
                fn(on_step)
            except BaseException as e:
                error.append(e)

        thread = threading.Thread(target=target, daemon=True, name="abandonable")
        thread.start()
        while thread.is_alive():
            self.check_cancel()
            thread.join(0.05)
        if error:
            raise error[0]

    # -- outputs ------------------------------------------------------------
    def output(self, file: str, label: str, primary: bool = False, partial: bool = False) -> None:
        """Register (or update) an output file so the UI can show it."""
        with self.store.lock:
            outs = self.job.outputs
            for o in outs:
                if o["file"] == file:
                    o.update(label=label, partial=partial, version=o.get("version", 0) + 1)
                    break
            else:
                if primary:
                    for o in outs:
                        o["primary"] = False
                outs.append({"file": file, "label": label, "primary": primary, "partial": partial, "version": 1})
            self.store.save(self.job)


class Backend(Protocol):
    def run(self, ctx: JobContext) -> None: ...
    def status(self) -> dict: ...
    def unload(self) -> bool: ...  # True if a model was loaded
    def free_unused(self) -> None: ...
    def loaded_id(self) -> str | None: ...  # plans.model_id() of the loaded model


UNLOAD = "__unload__"


class Worker(threading.Thread):
    """Runs jobs one at a time. All GPU work, including unloading, happens on this thread."""

    def __init__(self, store: JobStore, backend: Backend, unload_after: float = 0):
        super().__init__(daemon=True, name="gpu-worker")
        self.store = store
        self.timings = Timings(store.root / "timings.json")
        self.backend = backend
        self.unload_after = unload_after  # seconds idle before unloading; 0 keeps the model loaded
        self.queue: "queue.Queue[str]" = queue.Queue()
        self.current: str | None = None
        self.idle_since = time.time()
        self.llm_transport = None  # tests swap in a fake LLM

    def busy(self) -> bool:
        return self.current is not None or any(j.status == "queued" for j in self.store.jobs.values())

    def request_unload(self) -> None:
        self.queue.put(UNLOAD)

    def submit(self, job: Job) -> None:
        self.store.add(job)
        self.queue.put(job.id)

    def queue_position(self, job_id: str) -> int | None:
        ids = [j.id for j in sorted(self.store.jobs.values(), key=lambda j: j.created_at)
               if j.status == "queued"]
        return ids.index(job_id) + 1 if job_id in ids else None

    def run(self) -> None:
        while True:
            try:
                job_id = self.queue.get(timeout=5)
            except queue.Empty:
                if self.unload_after and time.time() - self.idle_since >= self.unload_after:
                    if self.backend.unload():
                        log.info("unloaded the model after %.0f min idle", self.unload_after / 60)
                continue
            if job_id == UNLOAD:
                if not self.busy():
                    self.backend.unload()
                continue
            job = self.store.get(job_id)
            if job is None or job.status != "queued":
                continue
            self._run_job(job)
            self.idle_since = time.time()

    def _enhance(self, ctx: JobContext) -> None:
        """Rewrite the prompt with the configured LLM. On failure, carry on with the original."""
        from . import prompt_enhance as pe
        from .plans import ENHANCE, plan

        job = ctx.job
        ctx.set_stages(plan(job.mode, job.params))
        ctx.stage(ENHANCE)
        cfg = pe.config_from_settings(self.store.llm_settings())
        empty = "prompt" in job.params and not job.params["prompt"].strip()
        if not cfg.configured:
            if empty:
                raise pe.EnhanceError("No prompt was given and no LLM is set up in Settings to write one")
            job.params["enhance_status"] = "skipped: no LLM is set up in Settings"
        else:
            ctx.detail(cfg.model)
            try:
                params = dict(job.params)

                def on_attempt(n: int) -> None:
                    ctx.check_cancel()
                    ctx.detail(f"{cfg.model}, retry {n}/{len(pe.RETRY_DELAYS)}" if n else cfg.model)

                ctx.run_abandonable(lambda on_prompt: pe.enhance_job(
                    cfg, job.mode, params, ctx.input, transport=self.llm_transport, on_prompt=on_prompt,
                    on_attempt=on_attempt))
                job.params.update(params)
                job.params["enhance_status"] = (f"written by {cfg.model}" if empty else f"enhanced by {cfg.model}")
            except pe.EnhanceError as e:
                if empty:
                    raise pe.EnhanceError(f"No prompt was given and the LLM couldn't write one: {e}") from e
                job.params["enhance_status"] = f"failed, used your prompt: {e}"
                log.warning("[%s] prompt enhancement failed: %s", job.id, e)
        self.store.save(job)
        ctx.check_cancel()

    def _run_job(self, job: Job) -> None:
        ctx = JobContext(job, self.store, self.timings)
        self.current = job.id
        job.status = "running"
        job.started_at = time.time()
        self.store.save(job)
        progress.set_listener(ctx.on_step)
        try:
            if job.params.get("enhance_prompt"):
                self._enhance(ctx)
            with ctx.interruptible():
                self.backend.run(ctx)
            ctx.finish_stage()
            job.status = "done"
        except progress.Cancelled:
            job.status = "cancelled"
        except Exception as e:
            job.status = "failed"
            job.error = f"{type(e).__name__}: {e}"
            (ctx.dir / "error.log").write_text(traceback.format_exc())
            log.exception("job %s failed", job.id)
        finally:
            progress.set_listener(None)
            self.current = None
            job.finished_at = time.time()
            for o in job.outputs:
                o["partial"] = False
            job.progress = {}
            shutil.rmtree(ctx.dir / "tmp", ignore_errors=True)
            self.store.save(job)
            if job.status != "done":
                self.backend.free_unused()  # e.g. a half-loaded model

