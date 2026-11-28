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
        p = ctx.params
        segments = int(p.get("num_segments", 1)) if ctx.job.mode != "interactive" else len(p["prompt_list"])
        stages = ["Load model"] + [f"Segment {i + 1}/{segments}" for i in range(segments)]
        ctx.set_stages(stages)
        ctx.stage("Load model")
        time.sleep(self.step_delay * 4)
        self.loaded = "fake-" + ("avatar" if ctx.job.mode.startswith("avatar") else "base")
        frames = []
        for i in range(segments):
            ctx.stage(stages[i + 1])
            for s in range(self.steps + 1):
                ctx.on_step(s, self.steps)
                time.sleep(self.step_delay)
            frames.extend(_test_frames(i, 24))
            save_mp4(np.stack(frames), ctx.path("result.mp4"), 24)
            ctx.output("result.mp4", "Result", primary=True, partial=i < segments - 1)

    def unload(self) -> bool:
        loaded, self.loaded = self.loaded is not None, None
        return loaded

    def status(self) -> dict:
        return {"loaded_model": self.loaded, "gpu": {"name": "fake"}, "fake": True}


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
