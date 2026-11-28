"""Backends that run a job: the real GPU one, and a fake one for UI work and tests."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .jobs import JobContext
from .media import save_mp4


class GpuBackend:
    def __init__(self, base_ckpt: Path, avatar_ckpts: dict[str, Path], tmp_dir: Path):
        from . import progress
        from .generate_avatar import RUNNERS as AVATAR
        from .generate_base import RUNNERS as BASE
        from .models import ModelManager

        from .models import configure_triton_ptxas

        progress.install()
        configure_triton_ptxas()
        self.models = ModelManager(base_ckpt, avatar_ckpts, tmp_dir)
        self.runners = {**BASE, **AVATAR}

    def run(self, ctx: JobContext) -> None:
        self.runners[ctx.job.mode](ctx, self.models)

    def free_unused(self) -> None:
        """Drop what an unfinished job left on the GPU: a half-loaded model, or a loaded one's caches."""
        from .models import torch_gc

        pipe = self.models.pipe
        if pipe is not None:
            pipe.kv_cache_dict = None
            pipe.vae.clear_cache()
        torch_gc()

    def loaded_id(self) -> str | None:
        """The loaded model in plans.model_id() form, so the estimate knows when a load is skipped."""
        from dataclasses import asdict

        key = self.models.key
        if key is None or key == "base":
            return key
        return "avatar:" + ",".join(f"{k}={v}" for k, v in asdict(key).items())

    def unload(self) -> bool:
        loaded = self.models.key is not None
        self.models.unload()
        return loaded

    def status(self) -> dict:
        from .models import gpu_info

        return {"loaded_model": self.models.describe(), "gpu": gpu_info(), "fake": False}


class FakeBackend:
    """Walks through plausible stages and writes a synthetic clip. No GPU or weights needed."""

    def __init__(self, step_delay: float = 0.05, steps: int = 8):
        self.step_delay = step_delay
        self.steps = steps
        self.loaded: str | None = None

    def run(self, ctx: JobContext) -> None:
        from .plans import model_id, plan

        stages = [dict(s, steps=self.steps if s["steps"] else 0) for s in plan(ctx.job.mode, ctx.params)]
        ctx.set_stages(stages)
        frames = []
        for i, s in enumerate(stages):
            if s["kind"].startswith("enhance"):
                continue  # the worker already ran it
            ctx.stage(s["label"])
            if s["kind"].startswith("load:"):
                want = model_id(ctx.job.mode, ctx.params)
                if self.loaded != want:
                    self.loaded = None
                    _wait(self.step_delay * 4)
                    self.loaded = want
                continue
            if not s["steps"]:
                _wait(self.step_delay)
                continue
            for step in range(s["steps"] + 1):
                ctx.on_step(step, s["steps"])
                _wait(self.step_delay)
            frames.extend(_test_frames(i, 24))
            save_mp4(np.stack(frames), ctx.path("result.mp4"), 24)
            ctx.output("result.mp4", "Result", primary=True, partial=i < len(stages) - 1)

    def free_unused(self) -> None:
        pass

    def loaded_id(self) -> str | None:
        return self.loaded

    def unload(self) -> bool:
        loaded, self.loaded = self.loaded is not None, None
        return loaded

    def status(self) -> dict:
        return {"loaded_model": self.loaded and self.loaded.split(":")[0].replace("base", "fake-base")
                .replace("avatar", "fake-avatar"), "gpu": {"name": "fake"}, "fake": True}


def _wait(seconds: float) -> None:
    end = time.time() + seconds
    while time.time() < end:
        _nap()


def _nap() -> None:
    time.sleep(0.02)


def _test_frames(seed: int, n: int) -> list[np.ndarray]:
    h, w = 240, 416
    rng = np.random.default_rng(seed)
    color = rng.integers(40, 220, size=3)
    out = []
    for t in range(n):
        f = np.zeros((h, w, 3), dtype=np.uint8)
        f[:] = color // 3
        x = int((w - 60) * t / max(1, n - 1))
        f[90:150, x:x + 60] = color
        out.append(f)
    return out
