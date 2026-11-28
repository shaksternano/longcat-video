"""Time-left estimates from measured stage timings.

Every finished stage records how long it took per step, plus the fixed time
around the steps (text encoding, VAE decode, saving), keyed by the stage's
kind. These averages are saved next to the jobs, so later estimates use them.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

ALPHA = 0.3  # weight of the newest measurement in the running average


class Timings:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.Lock()
        try:
            self.data: dict[str, dict] = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.data = {}

    def record(self, kind: str, duration: float, steps: int, sec_per_step: float | None,
               planned_steps: int = 0) -> None:
        """``steps`` is what the denoising loop really ran; ``planned_steps`` is what the plan asked for.

        They differ for the 720p refine, which skips the noisier half of the schedule.
        """
        if duration <= 0:
            return
        sps = sec_per_step if steps and sec_per_step else (duration / steps if steps else 0.0)
        overhead = max(0.0, duration - sps * steps)
        ratio = steps / planned_steps if steps and planned_steps else 1.0
        with self.lock:
            old = self.data.get(kind)
            if old:
                sps = old["sps"] + ALPHA * (sps - old["sps"])
                overhead = old["overhead"] + ALPHA * (overhead - old["overhead"])
                ratio = old.get("ratio", 1.0) + ALPHA * (ratio - old.get("ratio", 1.0))
            self.data[kind] = {"sps": sps, "overhead": overhead, "ratio": ratio, "n": (old or {}).get("n", 0) + 1}
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=2))
            os.replace(tmp, self.path)

    def get(self, kind: str) -> dict | None:
        return self.data.get(kind)

    def stage(self, kind: str, steps: int) -> float | None:
        """Expected duration of a whole stage, or None if this kind was never timed."""
        t = self.get(kind)
        if t is None:
            # An LLM call is short next to video generation; don't block the estimate on it.
            if kind == "enhance":
                return 15.0 * max(1, steps)
            if kind.startswith("load:"):  # a model never loaded here: assume it's like the ones that were
                loads = [v["overhead"] for k, v in list(self.data.items()) if k.startswith("load:")]
                return sum(loads) / len(loads) if loads else None
            return None
        return t["sps"] * steps * t.get("ratio", 1.0) + t["overhead"]


def running_remaining(progress: dict, timings: Timings, now: float | None = None) -> float | None:
    """Seconds left for a running job, from its progress dict. None while unknown."""
    return running_estimate(progress, timings, now)[1]


def running_estimate(progress: dict, timings: Timings, now: float | None = None,
                     skip_load: bool = False) -> tuple[float | None, float | None]:
    """(seconds left in the current stage, seconds left for the whole job). Either may be None.

    ``skip_load`` says the job's model is already loaded, so a load stage takes no time.
    """
    now = now or time.time()
    plan = progress.get("plan") or []
    idx = progress.get("stage", 0)
    if idx < 0:  # set up but no stage started yet
        return None, remaining_for(plan, timings, skip_load)
    if not plan or idx >= len(plan):
        return None, None
    cur = plan[idx]
    elapsed = now - progress.get("stage_started", now)
    step, steps, sps = progress.get("step", 0), progress.get("steps", 0), progress.get("sec_per_step")
    t = timings.get(cur["kind"])
    if steps and sps:
        # Live speed for the steps left, plus the usual time after the last step (decode, save).
        left = (steps - step) * sps + (t["overhead"] * 0.5 if t else 0.0)
    else:
        whole = 0.0 if skip_load and cur["kind"].startswith("load:") else timings.stage(cur["kind"], cur["steps"])
        if whole is None:
            return None, None
        left = max(whole - elapsed, 0.0)
    rest = remaining_for(plan[idx + 1:], timings, skip_load)
    return left, None if rest is None else left + rest


def remaining_for(stages: list[dict], timings: Timings, skip_load: bool = False) -> float | None:
    total = 0.0
    for s in stages:
        if s["kind"].startswith("load:") and skip_load:
            continue
        est = timings.stage(s["kind"], s["steps"])
        if est is None:
            return None
        total += est
    return total
