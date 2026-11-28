"""The stages each job will go through, worked out from its parameters before it runs.

Generators use these labels for progress, and the time estimate uses the
``kind`` and ``steps`` of each stage. A kind groups stages that take about the
same time per step, such as 480p distilled generation or one 720p refine pass.
This module doesn't import torch, so the server can plan queued jobs cheaply.
"""

from __future__ import annotations

import math

LOAD = "Load model"
ENHANCE = "Enhance prompt"
ENCODE_AUDIO = "Encode audio"
NUM_FRAMES, COND_FRAMES = 93, 13  # every segment is 93 frames; each continuation reuses 13
MAX_AUTO_SEGMENTS = 150


def segments_for_seconds(seconds: float, fps: float) -> int:
    """Fewest segments whose video covers ``seconds`` (the first gives 93 frames, each later one 80)."""
    extra = max(0.0, seconds * fps - NUM_FRAMES)
    return 1 + math.ceil(extra / (NUM_FRAMES - COND_FRAMES) - 1e-9)


def avatar_fps(version: str) -> int:
    return 16 if version == "avatar-v1.0" else 25


def avatar_audio_seconds(mode: str, p: dict, durations: dict[str, float]) -> float:
    """Length of the audio the avatar video is driven by, from the uploaded clips' durations."""
    if mode == "avatar_single":
        return durations["audio"]
    present = [durations[k] for k in ("audio1", "audio2") if k in durations]
    if not present:
        raise KeyError("audio1")
    if p.get("audio_type") == "add":
        return sum(present)  # person 1 speaks, then person 2
    return min(present)  # mixed together, cut to the shorter clip


def resolve_length(mode: str, p: dict, durations: dict[str, float]) -> None:
    """Fill in num_segments for "match the audio length". Raises ValueError if the audio is too long."""
    if not mode.startswith("avatar") or p.get("length_mode", "segments") != "audio":
        return
    seconds = avatar_audio_seconds(mode, p, durations)
    n = segments_for_seconds(seconds, avatar_fps(p["model_version"]))
    if n > MAX_AUTO_SEGMENTS:
        raise ValueError(f"The audio is {seconds:.0f} s long, which needs {n} segments; the limit is "
                         f"{MAX_AUTO_SEGMENTS}. Trim the audio or set a number of segments.")
    p["num_segments"] = n
    p["audio_seconds"] = round(seconds, 2)


def avatar_seconds(p: dict) -> float:
    """Seconds of audio an avatar job uses: the video's length plus a second of margin."""
    segments = max(1, int(p.get("num_segments", 1)))
    return (NUM_FRAMES + (segments - 1) * (NUM_FRAMES - COND_FRAMES)) / avatar_fps(p["model_version"]) + 1.0


def vocal_labels(mode: str, p: dict) -> dict[str, str]:
    """Stage label for separating the vocals of each uploaded audio file."""
    if mode == "avatar_single":
        return {"audio": "Separate vocals"}
    known = p.get("audio_durations") or {}
    names = [n for n in ("audio1", "audio2") if n in known] or ["audio1", "audio2"]
    return {n: f"Separate vocals (person {n[-1]})" for n in names}


# Kim_Vocal_2, the vocal separation model: samples per chunk, chunk stride and edge trim at 44.1 kHz.
_VOCAL_RATE, _VOCAL_CHUNK, _VOCAL_STRIDE, _VOCAL_TRIM = 44100, 261120, 195840, 3840


def vocal_chunks(seconds: float, wanted: float) -> int:
    """Chunks run for ``seconds`` of audio of which ``wanted`` are used (see vocal_separator.py)."""
    n = min(seconds * _VOCAL_RATE, math.ceil(wanted * _VOCAL_RATE) + _VOCAL_CHUNK)
    gen = _VOCAL_CHUNK - 2 * _VOCAL_TRIM
    padded = n + gen + 2 * _VOCAL_TRIM - n % gen
    return math.ceil(padded / _VOCAL_STRIDE)


REFINE_720 = "Refine to 720p"


def _stage(label: str, kind: str, steps: int = 0) -> dict:
    return {"label": label, "kind": kind, "steps": int(steps)}


def _base_steps(p: dict) -> int:
    return p.get("distill_steps", 16) if p.get("use_distill") else p.get("num_inference_steps", 50)


def _cfg(p: dict) -> str:
    return "distill" if p.get("use_distill") else "cfg"


def _fast(p: dict, label: str) -> str:
    return f"{label} (fast)" if p.get("use_distill") else label


def avatar_settings(p: dict) -> dict:
    """Steps and per-segment numbers the avatar generator uses (mirrors the demo scripts)."""
    version = p["model_version"]
    distill = bool(p.get("use_distill"))
    steps = int(p.get("num_inference_steps", 50))
    if distill and version in ("avatar-v1.5", "avatar-v1.6"):
        steps = 8
    return {"version": version, "distill": distill, "steps": steps, "segments": max(1, int(p.get("num_segments", 1)))}


def avatar_key_fields(p: dict, variant: str) -> dict:
    """Everything that decides which avatar weights are loaded. Equal fields mean no reload."""
    version = p["model_version"]
    distill = bool(p.get("use_distill"))
    mix = int(p.get("mix_steps", 0)) if distill else 0
    lora_path = (p.get("lora_path") or "").strip() or (
        "loraB/lora.safetensors" if version == "avatar-v1.6" else "lora/dmd_lora.safetensors")
    return {
        "version": version,
        "variant": variant if version == "avatar-v1.0" else "",
        "use_distill": distill,
        "mix_steps": mix,
        "mix_alpha": float(p.get("mix_alpha", 0.0)) if mix else 0.0,
        "lora_path": lora_path if distill and not mix else "",
        "lora_multiplier": float(p.get("lora_multiplier", 0.8)) if distill and not mix else 0.0,
        "use_int8": bool(p.get("use_int8")) and version != "avatar-v1.0",
    }


def model_id(mode: str, p: dict) -> str:
    if mode.startswith("avatar"):
        fields = avatar_key_fields(p, "single" if mode == "avatar_single" else "multi")
        return "avatar:" + ",".join(f"{k}={v}" for k, v in fields.items())
    return "base"


def load_kind(mode: str, p: dict) -> str:
    """Timing key for loading a model. Checkpoints of different sizes are timed separately."""
    if not mode.startswith("avatar"):
        return "load:base"
    kind = f"load:{p['model_version']}"
    return kind + ":int8" if p.get("use_int8") and p["model_version"] != "avatar-v1.0" else kind


def plan(mode: str, p: dict) -> list[dict]:
    stages = _plan(mode, p)
    if p.get("enhance_prompt"):
        n = len(p.get("prompt_list") or [1]) if mode == "interactive" else 1
        # One LLM call per prompt, counted as steps.
        stages.insert(0, _stage(ENHANCE, "enhance" if n == 1 else "enhance:multi", n))
    return stages


def _plan(mode: str, p: dict) -> list[dict]:
    if mode.startswith("avatar"):
        s = avatar_settings(p)
        cfg = "distill" if s["distill"] else "cfg"
        res = p.get("resolution", "480p")
        stages = [_stage(LOAD, load_kind(mode, p))]
        wanted = avatar_seconds(p)
        known = p.get("audio_durations") or {}
        for name, label in vocal_labels(mode, p).items():
            stages.append(_stage(label, "vocals", vocal_chunks(known.get(name, wanted), wanted)))
        stages.append(_stage(ENCODE_AUDIO, f"encode_audio:{s['version']}"))
        for i in range(s["segments"]):
            part = "first" if i == 0 else "cont"
            stages.append(_stage(f"Segment {i + 1}/{s['segments']}",
                                 f"avatar:{s['version']}:{res}:{cfg}:{part}", s["steps"]))
        return stages

    steps, cfg = _base_steps(p), _cfg(p)
    refine = [_stage(REFINE_720, "refine:720p", p.get("refine_steps", 50))] if p.get("use_refine") else []
    load = _stage(LOAD, "load:base")
    if mode == "t2v":
        return [load, _stage(_fast(p, f"Generate {p['width']}x{p['height']}"),
                             f"t2v:{p['width']}x{p['height']}:{cfg}", steps)] + refine
    if mode == "i2v":
        return [load, _stage(_fast(p, f"Generate {p['resolution']}"), f"i2v:{p['resolution']}:{cfg}", steps)] + refine
    if mode == "vc":
        return [load, _stage(_fast(p, f"Continue at {p['resolution']}"), f"vc:{p['resolution']}:{cfg}", steps)] + refine
    if mode in ("long", "interactive"):
        n = len(p["prompt_list"]) if mode == "interactive" else int(p["num_segments"])
        clips = [_stage(f"Clip {i + 1}/{n}", f"t2v:832x480:{cfg}" if i == 0 else f"vc:480p:{cfg}", steps)
                 for i in range(n)]
        refines = [_stage(f"Refine {i + 1}/{n}", "refine:720p", p.get("refine_steps", 50))
                   for i in range(n)] if p.get("use_refine") else []
        return [load] + clips + refines
    raise ValueError(f"unknown mode {mode}")
