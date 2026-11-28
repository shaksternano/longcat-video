"""Base LongCat-Video modes: t2v, i2v, video continuation, long and interactive video.

The flows follow run_demo_*.py and run_streamlit.py: an optional distill LoRA
for stage 1, then an optional 720p refinement pass with the refinement LoRA.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from .jobs import JobContext
from .media import resize_all, save_mp4, to_pil, video_fps
from .models import DEVICE, ModelManager, torch_gc
from .spec import BASE_NEGATIVE_PROMPT

NUM_FRAMES = 93
STAGE1_FPS = 15
REFINE_FPS = 30
REFINE_COND = 13  # conditioning frames between long-video segments


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device=DEVICE).manual_seed(int(seed))


def _sampling(p: dict) -> dict:
    """kwargs for the stage-1 call: distilled (16 steps, cfg 1) or full (50 steps, cfg 4)."""
    if p["use_distill"]:
        return dict(num_inference_steps=p.get("distill_steps", 16), use_distill=True, guidance_scale=1.0)
    return dict(num_inference_steps=p.get("num_inference_steps", 50), guidance_scale=p.get("guidance_scale", 4.0),
                negative_prompt=p.get("negative_prompt") or BASE_NEGATIVE_PROMPT)


@contextmanager
def _stage1_loras(pipe, use_distill: bool):
    if use_distill:
        pipe.dit.enable_loras(["cfg_step_lora"])
    try:
        yield
    finally:
        pipe.dit.disable_all_loras()


@contextmanager
def _refine_loras(pipe):
    pipe.dit.enable_loras(["refinement_lora"])
    pipe.dit.enable_bsa()
    try:
        yield
    finally:
        pipe.dit.disable_all_loras()
        pipe.dit.disable_bsa()
        torch_gc()


def _gen_label(p: dict, what: str) -> str:
    return f"{what} (fast)" if p["use_distill"] else what


def _load(ctx: JobContext, mm: ModelManager):
    ctx.stage("Load model")
    pipe = mm.base()
    pipe._clear_cache()
    return pipe


# ---------------------------------------------------------------------------
# Single-clip modes
# ---------------------------------------------------------------------------

def run_t2v(ctx: JobContext, mm: ModelManager) -> None:
    p = ctx.params
    gen_label = _gen_label(p, f"Generate {p['width']}x{p['height']}")
    ctx.set_stages(["Load model", gen_label] + (["Refine to 720p"] if p["use_refine"] else []))
    pipe = _load(ctx, mm)
    g = _generator(p["seed"])

    ctx.stage(gen_label)
    with _stage1_loras(pipe, p["use_distill"]):
        out = pipe.generate_t2v(prompt=p["prompt"], height=p["height"], width=p["width"], num_frames=NUM_FRAMES,
                                generator=g, **_sampling(p))[0]
    stage1 = to_pil(out)
    del out
    torch_gc()
    save_mp4(stage1, ctx.path("generated.mp4"), STAGE1_FPS)
    ctx.output("generated.mp4", "480p, 15 fps" if p["use_refine"] else "Result", primary=not p["use_refine"])

    if p["use_refine"]:
        ctx.stage("Refine to 720p")
        with _refine_loras(pipe):
            out = pipe.generate_refine(prompt=p["prompt"], stage1_video=stage1,
                                       num_inference_steps=p.get("refine_steps", 50), generator=g)[0]
        save_mp4(out, ctx.path("refined.mp4"), REFINE_FPS, crf=12)
        ctx.output("refined.mp4", "Refined 720p, 30 fps", primary=True)


def run_i2v(ctx: JobContext, mm: ModelManager) -> None:
    from diffusers.utils import load_image

    p = ctx.params
    gen_label = _gen_label(p, f"Generate {p['resolution']}")
    ctx.set_stages(["Load model", gen_label] + (["Refine to 720p"] if p["use_refine"] else []))
    image = load_image(str(ctx.input("image")))
    pipe = _load(ctx, mm)
    g = _generator(p["seed"])

    ctx.stage(gen_label)
    with _stage1_loras(pipe, p["use_distill"]):
        out = pipe.generate_i2v(image=image, prompt=p["prompt"], resolution=p["resolution"],
                                num_frames=NUM_FRAMES, generator=g, **_sampling(p))[0]
    stage1 = to_pil(out)
    del out
    torch_gc()
    save_mp4(stage1, ctx.path("generated.mp4"), STAGE1_FPS)
    ctx.output("generated.mp4", f"{p['resolution']}, 15 fps" if p["use_refine"] else "Result",
               primary=not p["use_refine"])

    if p["use_refine"]:
        ctx.stage("Refine to 720p")
        with _refine_loras(pipe):
            out = pipe.generate_refine(image=image, prompt=p["prompt"], stage1_video=stage1, num_cond_frames=1,
                                       num_inference_steps=p.get("refine_steps", 50), generator=g)[0]
        save_mp4(out, ctx.path("refined.mp4"), REFINE_FPS, crf=12)
        ctx.output("refined.mp4", "Refined 720p, 30 fps", primary=True)


def run_vc(ctx: JobContext, mm: ModelManager) -> None:
    from diffusers.utils import load_video

    p = ctx.params
    gen_label = _gen_label(p, f"Continue at {p['resolution']}")
    ctx.set_stages(["Load model", gen_label] + (["Refine to 720p"] if p["use_refine"] else []))
    src = ctx.input("video")
    video = load_video(str(src))
    if not video:
        raise ValueError("Could not read any frames from the uploaded video")
    fps = video_fps(src)
    n_cond = p.get("num_cond_frames", 13)
    cond15 = video[::max(1, round(fps / STAGE1_FPS))]
    if len(cond15) < n_cond:
        raise ValueError(f"The video is too short: need at least {n_cond} frames at 15 fps, got {len(cond15)}")
    pipe = _load(ctx, mm)
    g = _generator(p["seed"])

    ctx.stage(gen_label)
    with _stage1_loras(pipe, p["use_distill"]):
        out = pipe.generate_vc(video=cond15, prompt=p["prompt"], resolution=p["resolution"], num_frames=NUM_FRAMES,
                               num_cond_frames=n_cond, generator=g, use_kv_cache=True, offload_kv_cache=False,
                               enhance_hf=not p["use_distill"], **_sampling(p))[0]
    pipe._clear_cache()
    stage1 = to_pil(out)
    del out
    torch_gc()

    def compose(cond, generated, n):
        if not p["prepend_input"]:
            return generated[n:]
        return list(cond) + resize_all(generated[n:], cond[0].size)

    save_mp4(compose(cond15, stage1, n_cond), ctx.path("generated.mp4"), STAGE1_FPS)
    ctx.output("generated.mp4", f"{p['resolution']}, 15 fps" if p["use_refine"] else "Result",
               primary=not p["use_refine"])

    if p["use_refine"]:
        ctx.stage("Refine to 720p")
        cond30 = video[::max(1, round(fps / REFINE_FPS))]
        n_cond30 = n_cond * 2
        with _refine_loras(pipe):
            out = pipe.generate_refine(video=cond30, prompt=p["prompt"], stage1_video=stage1,
                                       num_cond_frames=n_cond30, num_inference_steps=p.get("refine_steps", 50),
                                       generator=g)[0]
        save_mp4(compose(cond30, to_pil(out), n_cond30), ctx.path("refined.mp4"), REFINE_FPS, crf=12)
        ctx.output("refined.mp4", "Refined 720p, 30 fps", primary=True)


# ---------------------------------------------------------------------------
# Multi-segment modes
# ---------------------------------------------------------------------------

def _run_segments(ctx: JobContext, mm: ModelManager, prompts: list[str]) -> None:
    """Shared by long video (same prompt repeated) and interactive video (one prompt per clip)."""
    p = ctx.params
    n = len(prompts)
    seg_labels = [f"Clip {i + 1}/{n}" for i in range(n)]
    ref_labels = [f"Refine {i + 1}/{n}" for i in range(n)] if p["use_refine"] else []
    ctx.set_stages(["Load model"] + seg_labels + ref_labels)
    pipe = _load(ctx, mm)
    g = _generator(p["seed"])
    kw = _sampling(p)

    all_frames: list = []
    current = None
    target_size = None
    with _stage1_loras(pipe, p["use_distill"]):
        for i, prompt in enumerate(prompts):
            ctx.stage(seg_labels[i], detail=prompt[:120] if n > 1 else "")
            if i == 0:
                out = pipe.generate_t2v(prompt=prompt, height=480, width=832, num_frames=NUM_FRAMES,
                                        generator=g, **kw)[0]
                new = to_pil(out)
                target_size = new[0].size
                all_frames.extend(new)
            else:
                out = pipe.generate_vc(video=current, prompt=prompt, resolution="480p", num_frames=NUM_FRAMES,
                                       num_cond_frames=REFINE_COND, generator=g, use_kv_cache=True,
                                       offload_kv_cache=False, enhance_hf=not p["use_distill"], **kw)[0]
                pipe._clear_cache()
                new = resize_all(to_pil(out), target_size)
                all_frames.extend(new[REFINE_COND:])
            current = new
            del out
            torch_gc()
            last = i == n - 1
            save_mp4(all_frames, ctx.path("generated.mp4"), STAGE1_FPS)
            ctx.output("generated.mp4", "480p, 15 fps" if p["use_refine"] else "Result",
                       primary=not p["use_refine"], partial=not last)

    if not p["use_refine"]:
        return
    refined: list = []
    cond_video = None
    n_cond = 0
    start = 0
    with _refine_loras(pipe):
        for i in range(n):
            ctx.stage(ref_labels[i])
            out = pipe.generate_refine(video=cond_video, prompt="", stage1_video=all_frames[start:start + NUM_FRAMES],
                                       num_cond_frames=n_cond, num_inference_steps=p.get("refine_steps", 50),
                                       generator=g)[0]
            new = to_pil(out)
            del out
            refined.extend(new[n_cond:])
            cond_video = new
            n_cond = REFINE_COND * 2
            start += NUM_FRAMES - REFINE_COND
            torch_gc()
            save_mp4(refined, ctx.path("refined.mp4"), REFINE_FPS, crf=12)
            ctx.output("refined.mp4", "Refined 720p, 30 fps", primary=True, partial=i < n - 1)


def run_long(ctx: JobContext, mm: ModelManager) -> None:
    _run_segments(ctx, mm, [ctx.params["prompt"]] * ctx.params["num_segments"])


def run_interactive(ctx: JobContext, mm: ModelManager) -> None:
    _run_segments(ctx, mm, ctx.params["prompt_list"])


RUNNERS = {"t2v": run_t2v, "i2v": run_i2v, "vc": run_vc, "long": run_long, "interactive": run_interactive}
