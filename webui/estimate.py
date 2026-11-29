"""Time-left estimates from measured stage timings.

Every finished stage records how long it took per step, plus the fixed time
around the steps (text encoding, VAE decode, saving), keyed by the stage's
kind. These averages are saved next to the jobs, so later estimates use them.
A kind that was never timed gets a rough default instead, see ``default_timing``.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

ALPHA = 0.3  # weight of the newest measurement in the running average
JOB_ALPHA = 0.5  # the same, within one job


# Rough seconds per denoising step for a 93-frame 832x480 pass, and for the fixed work around the steps.
BASE_STEP, BASE_OVERHEAD = 50.0, 50.0
# kind prefix -> (seconds per step, fixed seconds, share of the planned steps that run)
DEFAULTS = {
    "enhance:multi": (15.0, 0.0, 1.0),
    "enhance": (0.0, 15.0, 1.0),
    "load:base": (0.0, 40.0, 1.0),
    "load:": (0.0, 240.0, 1.0),
    "vocals": (1.5, 10.0, 1.0),
    "encode_audio:": (0.0, 8.0, 1.0),
    "refine:": (225.0, 240.0, 0.5),  # starts at t_thresh 0.5
}


def is_generation(kind: str) -> bool:
    return kind.startswith(("t2v:", "i2v:", "vc:", "avatar:", "refine:"))


def default_timing(kind: str) -> dict:
    """A guess for a kind that was never timed, from run times on a DGX Spark."""
    for prefix, (sps, overhead, ratio) in DEFAULTS.items():
        if kind.startswith(prefix):
            return {"sps": sps, "overhead": overhead, "ratio": ratio, "n": 0}
    pixels = 832 * 480
    if m := re.search(r"(\d+)x(\d+)", kind):
        pixels = int(m[1]) * int(m[2])
    elif "720p" in kind:
        pixels = 1280 * 768
    size = pixels / (832 * 480)
    # Without distillation each step runs the model two (text) or three (text and audio) times.
    passes = 1 if ":distill" in kind else 3 if kind.startswith("avatar:") else 2
    return {"sps": BASE_STEP * size ** 1.3 * passes, "overhead": BASE_OVERHEAD * size, "ratio": 1.0, "n": 0}


def measure(duration: float, steps: int, sec_per_step: float | None, planned_steps: int = 0) -> dict:
    """Timing of one finished stage, see Timings.record()."""
    sps = sec_per_step if steps and sec_per_step else (duration / steps if steps else 0.0)
    return {"sps": sps, "overhead": max(0.0, duration - sps * steps),
            "ratio": steps / planned_steps if steps and planned_steps else 1.0}


def blend(old: dict | None, new: dict, alpha: float) -> dict:
    """Running average of two timings. ``new`` alone if there is no old one."""
    if not old:
        return dict(new)
    return {k: old.get(k, 1.0) + alpha * (v - old.get(k, 1.0)) for k, v in new.items()}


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
        new = measure(duration, steps, sec_per_step, planned_steps)
        with self.lock:
            old = self.data.get(kind)
            self.data[kind] = {**blend(old, new, ALPHA), "n": (old or {}).get("n", 0) + 1}
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=2))
            os.replace(tmp, self.path)

    def get(self, kind: str) -> dict | None:
        return self.data.get(kind)

    def lookup(self, kind: str) -> dict:
        """Measured timing of this kind, or a rough guess for one that was never timed."""
        t = self.get(kind)
        if t is not None:
            return t
        t = default_timing(kind)
        known = dict(self.data)
        if kind.startswith("load:"):  # scale the guess by how fast other models loaded here
            loads = [v["overhead"] / default_timing(k)["overhead"] for k, v in known.items() if k.startswith("load:")]
            if loads:
                t["overhead"] *= sum(loads) / len(loads)
        elif is_generation(kind):  # scale the guess by how fast this machine ran other kinds
            speeds = [v["sps"] / default_timing(k)["sps"] for k, v in known.items() if is_generation(k) and v["sps"]]
            if speeds:
                scale = sum(speeds) / len(speeds)
                t["sps"] *= scale
                t["overhead"] *= scale
        return t

    def stage(self, kind: str, steps: int) -> float:
        """Expected duration of a whole stage."""
        if not kind:
            return 0.0
        t = self.lookup(kind)
        return t["sps"] * steps * t.get("ratio", 1.0) + t["overhead"]

    def for_job(self, progress: dict) -> "JobTimings":
        return JobTimings(self, progress)


class JobTimings:
    """The timings as one running job sees them: what it measured itself counts before the saved averages.

    So the estimate is right even if this run is much faster or slower than earlier ones.
    """

    stage = Timings.stage

    def __init__(self, timings: Timings, progress: dict):
        self.timings = timings
        self.own = dict(progress.get("measured") or {})
        plan, idx = progress.get("plan") or [], progress.get("stage", -1)
        kind = plan[idx]["kind"] if 0 <= idx < len(plan) else ""
        # The first stage of a kind has nothing finished to go by, but has a live speed after a few steps.
        # The first step doesn't count: it may be slow, for example while compiling.
        if kind and kind not in self.own and progress.get("step", 0) >= 2 and progress.get("sec_per_step"):
            self.own[kind] = {**timings.lookup(kind), "sps": progress["sec_per_step"]}

    def lookup(self, kind: str) -> dict:
        return self.own.get(kind) or self.timings.lookup(kind)


def running_remaining(progress: dict, timings: Timings, now: float | None = None) -> float | None:
    """Seconds left for a running job, from its progress dict. None while unknown."""
    return running_estimate(progress, timings, now)[1]


def running_estimate(progress: dict, timings: Timings, now: float | None = None,
                     skip_load: bool = False) -> tuple[float | None, float | None]:
    """(seconds left in the current stage, seconds left for the whole job). Either may be None.

    ``skip_load`` says the job's model is already loaded, so a load stage takes no time.
    """
    now = now or time.time()
    timings = timings.for_job(progress)
    plan = progress.get("plan") or []
    idx = progress.get("stage", 0)
    if idx < 0:  # set up but no stage started yet
        return None, remaining_for(plan, timings, skip_load)
    if not plan or idx >= len(plan):
        return None, None
    cur = plan[idx]
    elapsed = now - progress.get("stage_started", now)
    step, steps, sps = progress.get("step", 0), progress.get("steps", 0), progress.get("sec_per_step")
    if steps and sps:
        # Live speed for the steps left, plus the usual time after the last step (decode, save).
        since = max(0.0, now - progress.get("step_at", now))
        after = timings.lookup(cur["kind"])["overhead"] * 0.5 if cur["kind"] else 0.0
        if step < steps:
            left = (steps - step - 1) * sps + max(sps - since, 0.0) + after
        else:
            left = max(after - since, 0.0)
    else:
        whole = 0.0 if skip_load and cur["kind"].startswith("load:") else timings.stage(cur["kind"], cur["steps"])
        left = max(whole - elapsed, 0.0)
    return left, left + remaining_for(plan[idx + 1:], timings, skip_load)


def remaining_for(stages: list[dict], timings: "Timings | JobTimings", skip_load: bool = False) -> float:
    return sum(timings.stage(s["kind"], s["steps"]) for s in stages
               if not (skip_load and s["kind"].startswith("load:")))
