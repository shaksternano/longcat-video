"""Avatar modes (one or two people driven by audio).

Follows run_demo_avatar_single_audio_to_video.py and
run_demo_avatar_multi_audio_to_video.py for a single GPU.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .jobs import JobContext
from .media import save_mp4, to_pil, to_uint8
from .models import DEVICE, AvatarKey, ModelManager, torch_gc
from .spec import AVATAR_NEGATIVE_PROMPT

NUM_FRAMES = 93
NUM_COND = 13
SAMPLE_RATE = 16000


def _model_key(p: dict, variant: str) -> AvatarKey:
    version = p["model_version"]
    distill = bool(p.get("use_distill"))
    lora_path = (p.get("lora_path") or "").strip()
    if not lora_path:
        lora_path = "loraB/lora.safetensors" if version == "avatar-v1.6" else "lora/dmd_lora.safetensors"
    return AvatarKey(
        version=version,
        variant=variant if version == "avatar-v1.0" else "",
        use_distill=distill,
        mix_steps=int(p.get("mix_steps", 0)) if distill else 0,
        mix_alpha=float(p.get("mix_alpha", 0.0)) if distill and p.get("mix_steps") else 0.0,
        lora_path=lora_path if distill and not p.get("mix_steps") else "",
        lora_multiplier=float(p.get("lora_multiplier", 0.8)) if distill and not p.get("mix_steps") else 0.0,
        use_int8=bool(p.get("use_int8")) and version != "avatar-v1.0",
    )


class _Settings:
    def __init__(self, p: dict):
        self.version = p["model_version"]
        self.model_type = "avatar-v1.5" if self.version == "avatar-v1.6" else self.version
        self.use_loudness_norm = self.version != "avatar-v1.6"
        self.use_distill = bool(p.get("use_distill"))
        self.steps = int(p.get("num_inference_steps", 50))
        self.text_cfg = float(p.get("text_guidance_scale", 4.0))
        self.audio_cfg = float(p.get("audio_guidance_scale", 4.0))
        if self.use_distill and self.model_type == "avatar-v1.5":
            self.steps, self.text_cfg, self.audio_cfg = 8, 1.0, 1.0
        self.fps, self.audio_stride = (25, 1) if self.model_type == "avatar-v1.5" else (16, 2)
        self.segments = max(1, int(p["num_segments"]))
        self.use_kv_cache = int(p.get("mix_steps", 0)) == 0
        self.duration = NUM_FRAMES / self.fps + (self.segments - 1) * (NUM_FRAMES - NUM_COND) / self.fps + 1.0
        self.height, self.width = (480, 832) if p["resolution"] == "480p" else (768, 1280)


def _window(full_emb: torch.Tensor, start: int, stride: int) -> torch.Tensor:
    """5-tap audio context window for each of the 93 frames, starting at ``start``."""
    indices = torch.arange(5) - 2
    centers = torch.arange(start, start + stride * NUM_FRAMES, stride).unsqueeze(1) + indices.unsqueeze(0)
    centers = torch.clamp(centers, min=0, max=full_emb.shape[0] - 1)
    return full_emb[centers][None, ...].to(DEVICE)


def _embed(pipe, speech: np.ndarray, s: _Settings) -> torch.Tensor:
    emb = pipe.get_audio_embedding(speech, fps=s.fps * s.audio_stride, device=DEVICE, sample_rate=SAMPLE_RATE,
                                   model_type=s.model_type, use_loudness_norm=s.use_loudness_norm)
    if torch.isnan(emb).any():
        raise ValueError("Audio embedding contains NaN values; try a different audio file")
    return emb


def _separate(separator, path, duration: float) -> np.ndarray:
    from longcat_video.audio_process.vocal_separator import separate_vocals

    speech, sr = separate_vocals(separator, str(path), duration=duration)
    if speech.size == 0:
        raise ValueError(f"No vocals detected in {path.name}")
    return speech


def _pad_to(arr: np.ndarray, duration: float) -> np.ndarray:
    extra = math.ceil((duration - len(arr) / SAMPLE_RATE) * SAMPLE_RATE)
    return np.append(arr, np.zeros(extra, dtype=arr.dtype)) if extra > 0 else arr


def _stages(s: _Settings) -> list[str]:
    return ["Load model", "Process audio"] + [f"Segment {i + 1}/{s.segments}" for i in range(s.segments)]


def _generate(ctx: JobContext, pipe, s: _Settings, embs_for, audio_track, image=None, masks=None,
              at2v: bool = False) -> None:
    """Stage 1 (ai2v or at2v) and continuation segments. ``embs_for(start)`` gives the audio embedding."""
    p = ctx.params
    neg = p.get("negative_prompt") or AVATAR_NEGATIVE_PROMPT
    g = torch.Generator(device=DEVICE).manual_seed(int(p["seed"]))
    common = dict(prompt=p["prompt"], negative_prompt=neg, num_frames=NUM_FRAMES, num_inference_steps=s.steps,
                  text_guidance_scale=s.text_cfg, audio_guidance_scale=s.audio_cfg, generator=g,
                  output_type="both", use_distill=s.use_distill)
    mask_kw = {"ref_target_masks": masks} if masks is not None else {}

    ctx.stage(f"Segment 1/{s.segments}")
    start = 0
    if at2v:
        out, latent = pipe.generate_at2v(height=s.height, width=s.width, audio_emb=embs_for(start), **common)
    else:
        out, latent = pipe.generate_ai2v(image=image, resolution=p["resolution"], audio_emb=embs_for(start),
                                         **mask_kw, **common)
    first = to_uint8(out[0])
    del out
    torch_gc()
    height, width = first.shape[1:3]
    total = len(first) + (s.segments - 1) * (NUM_FRAMES - NUM_COND)
    frames = np.empty((total, height, width, 3), dtype=np.uint8)
    frames[:len(first)] = first
    count = len(first)
    current = to_pil(first)
    ref_latent = latent[:, :, :1].clone()

    def save(partial: bool):
        save_mp4(frames[:count], ctx.path("result.mp4"), s.fps, audio=audio_track)
        ctx.output("result.mp4", f"Result, {s.fps} fps", primary=True, partial=partial)

    save(partial=s.segments > 1)
    for seg in range(1, s.segments):
        ctx.stage(f"Segment {seg + 1}/{s.segments}")
        start += s.audio_stride * (NUM_FRAMES - NUM_COND)
        out, latent = pipe.generate_avc(
            video=current, video_latent=latent, height=height, width=width, num_cond_frames=NUM_COND,
            use_kv_cache=s.use_kv_cache, offload_kv_cache=False, enhance_hf=not s.use_distill,
            audio_emb=embs_for(start), ref_latent=ref_latent, ref_img_index=p.get("ref_img_index", 10),
            mask_frame_range=p.get("mask_frame_range", 0), **mask_kw, **common)
        new = to_uint8(out[0])
        del out
        appended = new[NUM_COND:]
        frames[count:count + len(appended)] = appended
        count += len(appended)
        current = to_pil(new)
        torch_gc()
        save(partial=seg < s.segments - 1)
    pipe._clear_cache()


def run_avatar_single(ctx: JobContext, mm: ModelManager) -> None:
    p = ctx.params
    s = _Settings(p)
    ctx.set_stages(_stages(s))
    ctx.stage("Load model")
    pipe, separator = mm.avatar(_model_key(p, "single"))

    ctx.stage("Process audio", detail="Separating vocals")
    audio = ctx.input("audio")
    speech = _pad_to(_separate(separator, audio, s.duration), s.duration)
    ctx.detail("Encoding audio")
    full = _embed(pipe, speech, s)

    image = None
    at2v = p["stage_1"] == "at2v"
    if not at2v:
        from diffusers.utils import load_image

        image = load_image(str(ctx.input("image")))
    _generate(ctx, pipe, s, lambda start: _window(full, start, s.audio_stride), audio, image=image, at2v=at2v)


def _prepare_multi(left, right, left_raw_path, right_raw_path, duration, audio_type):
    """Align the two speakers' vocals and build the mixed track (from the demo's audio_prepare_multi)."""
    import librosa

    left_raw = librosa.load(str(left_raw_path), sr=SAMPLE_RATE)[0] if left is not None else None
    right_raw = librosa.load(str(right_raw_path), sr=SAMPLE_RATE)[0] if right is not None else None
    if left is None:
        left, left_raw = np.zeros_like(right), np.zeros_like(right_raw)
    if right is None:
        right, right_raw = np.zeros_like(left), np.zeros_like(left_raw)
    if audio_type == "add":
        left_ext = np.concatenate([left, np.zeros_like(right)])
        right_ext = np.concatenate([np.zeros_like(left), right])
        mix = (np.concatenate([left_raw, np.zeros_like(right_raw)])
               + np.concatenate([np.zeros_like(left_raw), right_raw]))
    else:
        n = min(len(left), len(right), len(left_raw), len(right_raw))
        if n == 0:
            raise ValueError("Cannot mix empty audio clips")
        left_ext, right_ext, mix = left[:n], right[:n], left_raw[:n] + right_raw[:n]
    return _pad_to(left_ext, duration), _pad_to(right_ext, duration), _pad_to(mix, duration)


def _masks(image_size, bbox):
    """[person1, person2, background, *others] masks in source-image pixels."""
    w, h = image_size
    m1, m2 = torch.zeros([h, w]), torch.zeros([h, w])
    others = []
    if bbox is None:
        face = 0.1
        y0, y1 = int(h * face), int(h * (1 - face))
        half = w // 2
        m1[y0:y1, int(half * face):int(half * (1 - face))] = 1
        m2[y0:y1, int(half * face + half):int(half * (1 - face) + half)] = 1
    else:
        a, b = bbox["person1"], bbox["person2"]
        m1[a[0]:a[2], a[1]:a[3]] = 1
        m2[b[0]:b[2], b[1]:b[3]] = 1
        flat = bbox.get("others") or []
        for i in range(len(flat) // 4):
            o = flat[i * 4:(i + 1) * 4]
            m = torch.zeros([h, w])
            m[o[0]:o[2], o[1]:o[3]] = 1
            others.append(m)
    background = torch.where((m1 + m2) > 0, torch.tensor(0), torch.tensor(1))
    return torch.stack([m1, m2, background, *others], dim=0).to(DEVICE), len(others) > 0


def run_avatar_multi(ctx: JobContext, mm: ModelManager) -> None:
    import soundfile as sf
    from diffusers.utils import load_image

    p = ctx.params
    s = _Settings(p)
    ctx.set_stages(_stages(s))
    image = load_image(str(ctx.input("image")))
    masks, has_others = _masks(image.size, p.get("bbox"))

    ctx.stage("Load model")
    pipe, separator = mm.avatar(_model_key(p, "multi"))

    ctx.stage("Process audio", detail="Separating vocals")
    a1, a2 = ctx.input("audio1"), ctx.input("audio2")
    left = _separate(separator, a1, s.duration) if a1 else None
    right = _separate(separator, a2, s.duration) if a2 else None
    left, right, mix = _prepare_multi(left, right, a1, a2, s.duration, p["audio_type"])
    mix_path = ctx.tmp_dir() / "mix.wav"
    sf.write(str(mix_path), mix, SAMPLE_RATE)

    ctx.detail("Encoding audio")
    left_emb, right_emb = _embed(pipe, left, s), _embed(pipe, right, s)
    embs = [left_emb, right_emb]
    if has_others:
        embs.append(_embed(pipe, np.zeros_like(left), s))

    def embs_for(start):
        return torch.cat([_window(e, start, s.audio_stride) for e in embs])

    _generate(ctx, pipe, s, embs_for, mix_path, image=image, masks=masks)


RUNNERS = {"avatar_single": run_avatar_single, "avatar_multi": run_avatar_multi}
