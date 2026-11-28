"""Generation modes, their form fields, and request validation.

The frontend renders its form from ``mode_specs()``, and the server validates
submissions with ``validate()``, so both sides read the same field list.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable

BASE_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
    "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "misshapen limbs, fused fingers, still picture, messy background, three legs, many people "
    "in the background, walking backwards"
)
AVATAR_NEGATIVE_PROMPT = "Close-up, " + BASE_NEGATIVE_PROMPT

AVATAR_VERSIONS = ["avatar-v1.6", "avatar-v1.5", "avatar-v1.0"]

IMAGE_EXT = [".png", ".jpg", ".jpeg", ".webp", ".bmp"]
AUDIO_EXT = [".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"]
VIDEO_EXT = [".mp4", ".mov", ".webm", ".mkv", ".avi"]


class ValidationError(ValueError):
    pass


@dataclass
class Field:
    name: str
    label: str
    type: str  # text | textarea | number | select | checkbox | file | bbox
    default: Any = None
    required: bool = False
    help: str = ""
    min: float | None = None
    max: float | None = None
    step: float | None = None
    integer: bool = False
    options: list[dict] = field(default_factory=list)  # [{value, label, disabled?}]
    accept: list[str] = field(default_factory=list)  # file extensions
    kind: str = ""  # file preview kind: image | audio | video
    show_if: dict[str, Any] = field(default_factory=dict)  # {field: value | [values]}
    advanced: bool = False
    rows: int = 3

    def to_json(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if v not in (None, [], {}, "")}
        d["required"] = self.required
        d["advanced"] = self.advanced
        return d


@dataclass
class Mode:
    id: str
    label: str
    model: str  # "base" | "avatar"
    description: str
    fields: list[Field]
    check: Callable[[dict, dict], None] | None = None
    enabled: bool = True
    disabled_reason: str = ""
    # The prompt may be left empty when the LLM can write it from the uploaded image or audio.
    prompt_from_media: bool = False

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "model": self.model,
            "description": self.description,
            "enabled": self.enabled,
            "disabled_reason": self.disabled_reason,
            "prompt_from_media": self.prompt_from_media,
            "fields": [f.to_json() for f in self.fields],
        }


# ---------------------------------------------------------------------------
# Shared field groups
# ---------------------------------------------------------------------------

def _prompt(default: str = "", from_media: str = "") -> Field:
    help = "Longer, more descriptive prompts give better results."
    if from_media:
        help += f" With Enhance prompt on, you can leave it empty and the LLM writes one from the {from_media}."
    return Field("prompt", "Prompt", "textarea", default=default, required=True, rows=4, help=help)


def _enhance(image: str = "", audio: bool = False) -> list[Field]:
    """Prompt-upscaler toggles. ``image`` is the label for sending the picture, if the mode has one."""
    fields = [Field("enhance_prompt", "Enhance prompt with an LLM", "checkbox", default=True,
                    help="An LLM rewrites the prompt into a more detailed one before generating. "
                         "Your original is kept. Set the LLM up in Settings.")]
    if image:
        fields.append(Field("enhance_send_image", image, "checkbox", default=True,
                            show_if={"enhance_prompt": True}, help="Needs a model that accepts images."))
    if audio:
        fields.append(Field("enhance_send_audio", "Send the audio to the LLM", "checkbox", default=False,
                            show_if={"enhance_prompt": True},
                            help="Needs a model that accepts audio input, such as Gemma 4."))
    return fields


def _seed() -> Field:
    return Field("seed", "Seed", "number", default=42, integer=True, min=0, max=2**31 - 1, advanced=True)


def _base_sampling(refine_default: bool = False) -> list[Field]:
    return [
        Field("negative_prompt", "Negative prompt", "textarea", default=BASE_NEGATIVE_PROMPT,
              show_if={"use_distill": False}, advanced=True),
        Field("use_distill", "Fast mode (distilled, 16 steps)", "checkbox", default=True,
              help="Uses the cfg/step distillation LoRA: about 6x faster, slightly lower quality."),
        Field("use_refine", "Refine to 720p (30 fps)", "checkbox", default=refine_default,
              help="Runs the refinement LoRA after generation. Roughly doubles the time."),
        Field("num_inference_steps", "Steps", "number", default=50, integer=True, min=1, max=200,
              show_if={"use_distill": False}, advanced=True),
        Field("guidance_scale", "Guidance scale", "number", default=4.0, min=0, max=20, step=0.5,
              show_if={"use_distill": False}, advanced=True),
        Field("distill_steps", "Steps (fast mode)", "number", default=16, integer=True, min=1, max=64,
              show_if={"use_distill": True}, advanced=True),
        Field("refine_steps", "Refine steps", "number", default=50, integer=True, min=1, max=200,
              show_if={"use_refine": True}, advanced=True),
        _seed(),
    ]


def _resolution() -> Field:
    return Field("resolution", "Resolution", "select", default="480p",
                 options=[{"value": "480p", "label": "480p"}, {"value": "720p", "label": "720p"}])


def _segments(default: int, label: str = "Segments", help: str = "") -> Field:
    return Field("num_segments", label, "number", default=default, integer=True, min=1, max=40, help=help,
                 show_if={"length_mode": "clips"})


def _avatar_fields(single: bool) -> list[Field]:
    fields = [
        Field("model_version", "Model version", "select", default="avatar-v1.6",
              options=[{"value": v, "label": v.replace("avatar-", "Avatar ")} for v in AVATAR_VERSIONS]),
    ]
    if single:
        fields.append(Field("stage_1", "Start from", "select", default="ai2v", options=[
            {"value": "ai2v", "label": "Reference image + audio"},
            {"value": "at2v", "label": "Audio + text only"},
        ]))
        fields.append(Field("image", "Reference image", "file", required=True, accept=IMAGE_EXT, kind="image",
                            show_if={"stage_1": "ai2v"}))
        fields.append(Field("audio", "Speech audio", "file", required=True, accept=AUDIO_EXT, kind="audio",
                            help="Vocals are separated from background music automatically."))
    else:
        fields += [
            Field("image", "Reference image", "file", required=True, accept=IMAGE_EXT, kind="image",
                  help="An image with two people. Draw a box around each person below, or leave the "
                       "boxes empty to use the left and right halves of the image."),
            Field("audio1", "Person 1 audio", "file", accept=AUDIO_EXT, kind="audio"),
            Field("audio2", "Person 2 audio", "file", accept=AUDIO_EXT, kind="audio"),
            Field("audio_type", "Audio timing", "select", default="para", options=[
                {"value": "para", "label": "Simultaneous (clips are mixed)"},
                {"value": "add", "label": "Sequential (person 1, then person 2)"},
            ]),
            Field("bbox1", "Person 1 box", "bbox", help="y_min, x_min, y_max, x_max in image pixels"),
            Field("bbox2", "Person 2 box", "bbox", help="y_min, x_min, y_max, x_max in image pixels"),
            Field("bbox_others", "Other people (silent)", "text", advanced=True,
                  help="Optional boxes for extra people who should stay silent: groups of 4 numbers, "
                       "y_min, x_min, y_max, x_max, separated by commas."),
        ]
    fields += [
        _prompt(from_media="image (and audio, if you send it)"),
        *_enhance(image="Send the reference image to the LLM", audio=True),
        Field("negative_prompt", "Negative prompt", "textarea", default=AVATAR_NEGATIVE_PROMPT, advanced=True,
              show_if={"use_distill": False}),
        _resolution(),
        Field("length_mode", "Length", "select", default="audio", options=[
            {"value": "audio", "label": "Match the audio length"},
            {"value": "segments", "label": "Fixed number of segments"},
        ], help="Matching the audio works out how many segments cover the whole clip."),
        Field("num_segments", "Segments", "number", default=1, integer=True, min=1, max=40,
              show_if={"length_mode": "segments"},
              help="The first segment is 93 frames; each extra one adds 80 (3.2 s at 25 fps, 5 s at 16 fps). "
                   "Audio beyond the video is cut off."),
        Field("use_distill", "Fast mode (distilled, 8 steps)", "checkbox", default=True,
              show_if={"model_version": ["avatar-v1.5", "avatar-v1.6"]},
              help="Uses the distillation LoRA. Steps and guidance are fixed at 8 and 1.0."),
        Field("mix_steps", "LoRA mix steps", "number", default=4, integer=True, min=0, max=8, advanced=True,
              show_if={"model_version": "avatar-v1.6", "use_distill": True},
              help="First N steps blend the DMD and OPSD LoRAs. 0 loads the single LoRA below."),
        Field("mix_alpha", "LoRA mix alpha", "number", default=1.0, min=0, max=1, step=0.05, advanced=True,
              show_if={"model_version": "avatar-v1.6", "use_distill": True},
              help="DMD weight during the mixed steps."),
        Field("lora_path", "Distillation LoRA", "text", default="", advanced=True,
              show_if={"model_version": ["avatar-v1.5", "avatar-v1.6"], "use_distill": True},
              help="Relative to the checkpoint dir. Used when mix steps is 0 (or for v1.5). "
                   "Empty = loraB/lora.safetensors for v1.6, lora/dmd_lora.safetensors otherwise."),
        Field("lora_multiplier", "LoRA multiplier", "number", default=0.8, min=0, max=2, step=0.05, advanced=True,
              show_if={"model_version": ["avatar-v1.5", "avatar-v1.6"], "use_distill": True}),
        Field("num_inference_steps", "Steps", "number", default=50, integer=True, min=1, max=200, advanced=True,
              show_if={"use_distill": False}),
        Field("text_guidance_scale", "Text guidance", "number", default=4.0, min=0, max=20, step=0.5, advanced=True,
              show_if={"use_distill": False}),
        Field("audio_guidance_scale", "Audio guidance", "number", default=4.0, min=0, max=20, step=0.5,
              advanced=True, show_if={"use_distill": False}, help="3 to 5 works best for lip sync."),
        Field("ref_img_index", "Reference frame index", "number", default=10, integer=True, min=-50, max=60,
              advanced=True, help="0 to 24 keeps identity consistent; around 30 reduces repeated motions."),
        Field("mask_frame_range", "Mask frame range", "number", default=0, integer=True, min=0, max=20,
              advanced=True, help="Larger values reduce repeated motions but can add artifacts."),
        Field("use_int8", "INT8 weights", "checkbox", default=False, advanced=True,
              show_if={"model_version": ["avatar-v1.5", "avatar-v1.6"]},
              help="Loads base_model_int8 to save memory."),
        _seed(),
    ]
    return fields


# ---------------------------------------------------------------------------
# Cross-field checks
# ---------------------------------------------------------------------------

def _check_t2v(p: dict, files: dict) -> None:
    for k in ("height", "width"):
        if p[k] % 16:
            raise ValidationError(f"{k} must be a multiple of 16")


def _check_long(p: dict, files: dict) -> None:
    if p["length_mode"] == "seconds":
        from .plans import segments_for_seconds

        p["num_segments"] = segments_for_seconds(p["duration_s"], 15)


def _check_interactive(p: dict, files: dict) -> None:
    prompts = [line.strip() for line in p["prompts"].splitlines() if line.strip()]
    if len(prompts) < 2:
        raise ValidationError("Enter at least two prompts, one per line")
    p["prompt_list"] = prompts


def _parse_bbox(value: str, name: str) -> list[int] | None:
    value = (value or "").strip()
    if not value:
        return None
    try:
        nums = [int(round(float(x))) for x in value.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        raise ValidationError(f"{name}: expected numbers separated by commas")
    return nums


def _check_avatar_common(p: dict, files: dict) -> None:
    if p["model_version"] == "avatar-v1.0":
        p["use_distill"] = False
    if not p.get("use_distill"):
        p["mix_steps"] = 0
    if p["model_version"] != "avatar-v1.6":
        p["mix_steps"] = 0
        p["mix_alpha"] = 0.0


def _check_avatar_multi(p: dict, files: dict) -> None:
    _check_avatar_common(p, files)
    if "audio1" not in files and "audio2" not in files:
        raise ValidationError("Upload audio for at least one person")
    b1 = _parse_bbox(p.get("bbox1", ""), "Person 1 box")
    b2 = _parse_bbox(p.get("bbox2", ""), "Person 2 box")
    if (b1 is None) != (b2 is None):
        raise ValidationError("Give boxes for both people, or leave both empty")
    for b, name in ((b1, "Person 1 box"), (b2, "Person 2 box")):
        if b is not None and (len(b) != 4 or b[0] >= b[2] or b[1] >= b[3]):
            raise ValidationError(f"{name}: expected y_min, x_min, y_max, x_max with min < max")
    others = _parse_bbox(p.get("bbox_others", ""), "Other people") or []
    if len(others) % 4:
        raise ValidationError("Other people: the number count must be a multiple of 4")
    if others and b1 is None:
        raise ValidationError("Other people boxes need person 1 and person 2 boxes too")
    p["bbox"] = {"person1": b1, "person2": b2, "others": others} if b1 is not None else None


# ---------------------------------------------------------------------------
# Mode table
# ---------------------------------------------------------------------------

def build_modes() -> list[Mode]:
    return [
        Mode("t2v", "Text to video", "base", "Generate a 93-frame clip from a text prompt.", [
            _prompt(),
            *_enhance(),
            Field("height", "Height", "number", default=480, integer=True, min=256, max=1280, step=16),
            Field("width", "Width", "number", default=832, integer=True, min=256, max=1280, step=16),
            *_base_sampling(),
        ], check=_check_t2v),
        Mode("i2v", "Image to video", "base", "Animate a still image, guided by a prompt.", [
            Field("image", "Image", "file", required=True, accept=IMAGE_EXT, kind="image"),
            _prompt(from_media="image"),
            *_enhance(image="Send the image to the LLM"),
            _resolution(),
            *_base_sampling(),
        ], prompt_from_media=True),
        Mode("vc", "Video continuation", "base", "Continue an existing video for another 80 frames.", [
            Field("video", "Video to continue", "file", required=True, accept=VIDEO_EXT, kind="video"),
            _prompt(from_media="video's last frame"),
            *_enhance(image="Send the video's last frame to the LLM"),
            _resolution(),
            Field("prepend_input", "Include the input video in the result", "checkbox", default=True),
            Field("num_cond_frames", "Conditioning frames", "number", default=13, integer=True, min=1, max=40,
                  advanced=True),
            *_base_sampling(),
        ], prompt_from_media=True),
        Mode("long", "Long video", "base",
             "Text to video, then repeated continuation with the same prompt (about 5.3 s per extra segment).", [
                 _prompt(),
                 *_enhance(),
                 Field("length_mode", "Length", "select", default="seconds", options=[
                     {"value": "seconds", "label": "Target duration"},
                     {"value": "clips", "label": "Number of clips"},
                 ]),
                 Field("duration_s", "Duration (seconds)", "number", default=30, min=6, max=600, step=1,
                       show_if={"length_mode": "seconds"},
                       help="Rounded up to whole clips: the first is 6.2 s, each extra clip adds 5.3 s (15 fps)."),
                 _segments(4, "Clips", help="The first clip is 6.2 s; each extra clip adds 5.3 s at 15 fps."),
                 *_base_sampling(),
             ], check=_check_long),
        Mode("interactive", "Interactive video", "base",
             "A long video where each clip follows its own prompt, continuing from the previous clip.", [
                 Field("prompts", "Prompts, one per clip", "textarea", required=True, rows=8,
                       help="One prompt per line. Line 1 starts the video; each later line continues it."),
                 *_enhance(),
                 *_base_sampling(),
             ], check=_check_interactive),
        Mode("avatar_single", "Avatar: one person", "avatar",
             "A talking or singing person driven by an audio clip.", _avatar_fields(single=True),
             check=_check_avatar_common, prompt_from_media=True),
        Mode("avatar_multi", "Avatar: two people", "avatar",
             "Two people in one image, each driven by their own audio clip.", _avatar_fields(single=False),
             check=_check_avatar_multi, prompt_from_media=True),
    ]


def _visible(f: Field, values: dict) -> bool:
    for k, want in f.show_if.items():
        have = values.get(k)
        if isinstance(want, list):
            if have not in want:
                return False
        elif have != want:
            return False
    return True


def _coerce(f: Field, raw: Any) -> Any:
    if f.type == "checkbox":
        if isinstance(raw, str):
            return raw.lower() in ("1", "true", "on", "yes")
        return bool(raw)
    if f.type == "number":
        if raw in (None, ""):
            raw = f.default
        try:
            v = float(raw)
        except (TypeError, ValueError):
            raise ValidationError(f"{f.label}: not a number")
        if f.integer:
            if v != int(v):
                raise ValidationError(f"{f.label}: must be a whole number")
            v = int(v)
        if f.min is not None and v < f.min:
            raise ValidationError(f"{f.label}: must be at least {f.min:g}")
        if f.max is not None and v > f.max:
            raise ValidationError(f"{f.label}: must be at most {f.max:g}")
        return v
    if f.type == "select":
        v = f.default if raw in (None, "") else raw
        allowed = {o["value"]: o for o in f.options}
        if v not in allowed:
            raise ValidationError(f"{f.label}: invalid choice {v!r}")
        if allowed[v].get("disabled"):
            raise ValidationError(f"{f.label}: {allowed[v]['label']} is not available "
                                  f"({allowed[v].get('reason', 'missing weights')})")
        return v
    v = "" if raw is None else str(raw)
    return v


def llm_media(params: dict, files: dict) -> list[str]:
    """Inputs the prompt enhancer will see, given the send toggles and the uploaded files."""
    out = []
    if params.get("enhance_send_image"):
        out += [n for n in ("image", "video") if n in files]
    if params.get("enhance_send_audio"):
        out += [n for n in ("audio", "audio1", "audio2") if n in files]
    return out


def validate(mode: Mode, raw: dict, files: dict[str, str]) -> tuple[dict, dict[str, str]]:
    """Return (clean params, files to keep) or raise ValidationError.

    ``files`` maps field name to original filename for every uploaded file.
    """
    if not mode.enabled:
        raise ValidationError(f"{mode.label} is not available: {mode.disabled_reason}")
    params: dict[str, Any] = {}
    # Non-file fields first so show_if can look at them.
    for f in mode.fields:
        if f.type == "file":
            continue
        params[f.name] = _coerce(f, raw.get(f.name, f.default))
    kept: dict[str, str] = {}
    for f in mode.fields:
        if not _visible(f, params):
            if f.type != "file":
                params.pop(f.name, None)
            continue
        if f.type == "file":
            name = files.get(f.name)
            if not name:
                if f.required:
                    raise ValidationError(f"{f.label} is required")
                continue
            ext = os.path.splitext(name)[1].lower()
            if f.accept and ext not in f.accept:
                raise ValidationError(f"{f.label}: unsupported file type {ext or '(none)'}; "
                                      f"use {', '.join(f.accept)}")
            kept[f.name] = name
        elif f.required and not str(params.get(f.name, "")).strip():
            if f.name == "prompt" and mode.prompt_from_media:
                continue  # checked below, once all files are known
            raise ValidationError(f"{f.label} is required")
    if mode.prompt_from_media and not str(params.get("prompt", "")).strip():
        params["prompt"] = ""
        if not params.get("enhance_prompt"):
            raise ValidationError("Prompt is required (or turn on Enhance prompt to have the LLM write one)")
        if not llm_media(params, kept):
            raise ValidationError("Prompt is required: with no prompt, the LLM needs the image or audio, "
                                  "so turn on sending it")
    if mode.check:
        mode.check(params, kept)
    return params, kept
