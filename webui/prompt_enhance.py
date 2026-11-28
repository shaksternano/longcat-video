"""Prompt upscaling with any OpenAI-compatible chat API.

A short user prompt is rewritten into the detailed, descriptive kind of prompt
LongCat-Video works best with. The reference image, the last frame of a video
to continue, and the speech audio can be sent along, when the user allows it
and the model accepts them.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

log = logging.getLogger("webui")

TIMEOUT = httpx.Timeout(180.0, connect=10.0)
RETRY_DELAYS = (1.0, 2.0, 4.0)  # seconds before each retry of a failed request
MAX_IMAGE_SIDE = 1024
MAX_AUDIO_SECONDS = 60

_COMMON = (
    "You rewrite prompts for LongCat-Video, a text-guided video generation model. The model works best "
    "with one detailed paragraph of plain English (about 80 to 150 words) that states concretely what "
    "is visible and what happens.\n"
    "Rules:\n"
    "- Keep everything the user asked for. Don't contradict it or change the subject.\n"
    "- Add concrete detail the user left open: appearance, clothing, setting, lighting, colors, camera "
    "framing and movement, and visual style.\n"
    "- Describe one continuous shot. No scene cuts, no on-screen text, no sound descriptions.\n"
    "- Write in English even if the user didn't.\n"
    "- Reply with the rewritten prompt only: no title, no quotes, no explanation."
)

_MODE_GUIDE = {
    "t2v": "The video is generated from the text alone, so describe the whole scene: subject, action, "
           "environment, lighting, camera and style.",
    "long": "This prompt drives a long video (up to several minutes) made of continued clips. Describe a "
            "sustained activity that can keep going naturally, not a single quick event.",
    "interactive": "This is one step of a video where each clip follows its own prompt and continues from "
                   "the previous clip. Keep characters, setting and style consistent with the earlier steps "
                   "given below, and describe what happens in this step.",
    "i2v": "The video starts from the user's image and animates it. Describe the scene as it appears in the "
           "image, then the motion and camera movement that should happen. Don't add things that clash with "
           "the image.",
    "vc": "The video continues an existing clip. The image (if provided) is its last frame. Describe how the "
          "scene continues from there: motion, actions and camera movement, staying consistent with what is "
          "already visible.",
    "avatar_single": "The video shows one person speaking or singing along with an audio track. Describe the "
                     "person's appearance, expression and gestures, explicitly say they are talking or singing, "
                     "and describe the setting, lighting and camera framing. If audio is provided, match the "
                     "mood and delivery of the voice.",
    "avatar_multi": "The video shows two people in one image, each driven by their own audio track (person 1 "
                    "and person 2). Describe both people and their positions, say who is speaking or singing, "
                    "and describe their interaction, the setting, lighting and camera framing. If audio is "
                    "provided, match its mood.",
}


class EnhanceError(Exception):
    pass


class _Retryable(EnhanceError):
    """A failure that may go away: a dropped connection, a busy server or an unusable reply."""


@dataclass
class LLMConfig:
    url: str
    model: str
    api_key: str = ""

    @property
    def configured(self) -> bool:
        return bool(self.url and self.model)

    def headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}


def config_from_settings(settings: dict) -> LLMConfig:
    return LLMConfig(url=(settings.get("llm_url") or "").strip().rstrip("/"),
                     model=(settings.get("llm_model") or "").strip(),
                     api_key=settings.get("llm_api_key") or os.environ.get("LONGCAT_LLM_API_KEY", ""))


def _error_text(r: httpx.Response) -> str:
    try:
        body = r.json()
        err = body.get("error", body)
        msg = err.get("message") if isinstance(err, dict) else err
        return str(msg or body)[:300]
    except ValueError:
        return r.text[:300]


def list_models(cfg: LLMConfig, transport: httpx.BaseTransport | None = None) -> list[str]:
    if not cfg.url:
        raise EnhanceError("Set the API URL first")
    try:
        with httpx.Client(timeout=httpx.Timeout(20.0), transport=transport) as c:
            r = c.get(f"{cfg.url}/models", headers=cfg.headers())
    except httpx.HTTPError as e:
        raise EnhanceError(f"Could not reach {cfg.url}: {e}") from e
    if r.status_code != 200:
        hint = " (the URL usually ends in /v1)" if r.status_code == 404 else ""
        raise EnhanceError(f"{cfg.url}/models returned {r.status_code}{hint}: {_error_text(r)}")
    try:
        data = r.json().get("data", [])
        return sorted({m["id"] for m in data if isinstance(m, dict) and m.get("id")})
    except (ValueError, AttributeError) as e:
        raise EnhanceError(f"{cfg.url}/models did not return an OpenAI-style model list") from e


# ---------------------------------------------------------------------------
# Media attachments
# ---------------------------------------------------------------------------

def image_part(path: Path) -> dict:
    from PIL import Image

    img = Image.open(path).convert("RGB")
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return {"type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}


def last_frame_part(video: Path) -> dict:
    out = subprocess.run(["ffmpeg", "-v", "error", "-sseof", "-0.5", "-i", str(video), "-frames:v", "1",
                          "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, timeout=60)
    if out.returncode or not out.stdout:
        raise EnhanceError("Could not read the last frame of the video")
    from PIL import Image

    img = Image.open(io.BytesIO(out.stdout)).convert("RGB")
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return {"type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}


def audio_part(path: Path) -> dict:
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-t", str(MAX_AUDIO_SECONDS), "-ac", "1",
                          "-ar", "16000", "-f", "wav", "-"], capture_output=True, timeout=60)
    if out.returncode or not out.stdout:
        raise EnhanceError(f"Could not read the audio file {path.name}")
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(out.stdout).decode(), "format": "wav"}}


# ---------------------------------------------------------------------------
# The call
# ---------------------------------------------------------------------------

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_PREFIX = re.compile(r"^(?:\*\*)?(?:rewritten |enhanced |improved )?prompt(?:\*\*)?\s*:\s*", re.I)


def clean(text: str) -> str:
    text = _THINK.sub("", text or "").strip()
    text = _PREFIX.sub("", text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'“”`":
        text = text[1:-1].strip()
    return text.strip("“”").strip()


def enhance(cfg: LLMConfig, mode: str, prompt: str, attachments: list[tuple[str, dict]] | None = None,
            context: list[str] | None = None, transport: httpx.BaseTransport | None = None,
            on_attempt=None) -> str:
    """Return the rewritten prompt. ``attachments`` are (caption, content part) pairs.

    Failures that may go away are retried. ``on_attempt(n)`` is called before each request, n being 0
    for the first; raising from it stops the retries.
    """
    if not cfg.configured:
        raise EnhanceError("No LLM is set up (Settings)")
    system = _COMMON + "\n\n" + _MODE_GUIDE.get(mode, _MODE_GUIDE["t2v"])
    if prompt.strip():
        text = f"User prompt:\n{prompt.strip()}"
    elif attachments:
        text = ("The user gave no prompt. Write one from the attached media alone: describe what is shown "
                "and the motion that would naturally happen, following the rules above.")
    else:
        raise EnhanceError("There is no prompt and nothing to write one from")
    if context:
        text = "Earlier steps, in order:\n" + "\n".join(f"{i + 1}. {c}" for i, c in enumerate(context)) \
               + "\n\n" + text
    parts: list[dict] = [{"type": "text", "text": text}]
    for caption, part in attachments or []:
        parts.append({"type": "text", "text": caption})
        parts.append(part)
    content: str | list[dict] = text if len(parts) == 1 else parts
    body = {"model": cfg.model, "temperature": 0.7,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
    for attempt in range(len(RETRY_DELAYS) + 1):
        if on_attempt:
            on_attempt(attempt)
        try:
            return _request(cfg, body, transport)
        except _Retryable as e:
            if attempt == len(RETRY_DELAYS):
                raise EnhanceError(f"{e} (after {attempt} retries)") from e
            log.warning("LLM request failed, retrying in %.0f s: %s", RETRY_DELAYS[attempt], e)
            time.sleep(RETRY_DELAYS[attempt])
    raise AssertionError("unreachable")


def _request(cfg: LLMConfig, body: dict, transport: httpx.BaseTransport | None) -> str:
    try:
        with httpx.Client(timeout=TIMEOUT, transport=transport) as c:
            r = c.post(f"{cfg.url}/chat/completions", json=body, headers=cfg.headers())
    except (httpx.ReadTimeout, httpx.UnsupportedProtocol) as e:  # a stuck server or a bad URL: don't repeat it
        raise EnhanceError(f"Could not reach the LLM at {cfg.url}: {e}") from e
    except httpx.HTTPError as e:
        raise _Retryable(f"Could not reach the LLM at {cfg.url}: {e}") from e
    if r.status_code != 200:
        kind = _Retryable if r.status_code in (408, 429) or r.status_code >= 500 else EnhanceError
        raise kind(f"The LLM returned {r.status_code}: {_error_text(r)}")
    try:
        out = clean(r.json()["choices"][0]["message"]["content"])
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise _Retryable("The LLM's reply was not a chat completion") from e
    if not out:
        raise _Retryable("The LLM returned an empty prompt")
    return out


# ---------------------------------------------------------------------------
# Job step
# ---------------------------------------------------------------------------

def attachments_for(mode: str, params: dict, input_path) -> list[tuple[str, dict]]:
    """Content parts to send for this job, honoring the send-image and send-audio toggles."""
    out: list[tuple[str, dict]] = []
    if params.get("enhance_send_image"):
        image = input_path("image")
        if image is not None:
            out.append(("Reference image:", image_part(image)))
        video = input_path("video")
        if video is not None:
            out.append(("Last frame of the video to continue:", last_frame_part(video)))
    if params.get("enhance_send_audio"):
        for name, caption in (("audio", "Speech audio:"), ("audio1", "Person 1 audio:"),
                              ("audio2", "Person 2 audio:")):
            path = input_path(name)
            if path is not None:
                out.append((caption, audio_part(path)))
    return out


def enhance_job(cfg: LLMConfig, mode: str, params: dict, input_path,
                transport: httpx.BaseTransport | None = None, on_prompt=None, on_attempt=None) -> None:
    """Rewrite the job's prompt(s) in place, keeping the originals. Raises EnhanceError.

    ``on_prompt(done, total)`` is called as each prompt of an interactive job is finished, and
    ``on_attempt`` as in ``enhance``.
    """
    attachments = attachments_for(mode, params, input_path)
    if mode == "interactive":
        originals = list(params["prompt_list"])
        done: list[str] = []
        report = on_prompt if on_prompt and len(originals) > 1 else lambda n, total: None
        report(0, len(originals))
        for p in originals:
            done.append(enhance(cfg, mode, p, attachments, context=done, transport=transport,
                                on_attempt=on_attempt))
            report(len(done), len(originals))
        params["original_prompt_list"] = originals
        params["prompt_list"] = done
        params["prompts"] = "\n".join(done)
    else:
        params["original_prompt"] = params["prompt"]
        params["prompt"] = enhance(cfg, mode, params["prompt"], attachments, transport=transport,
                                   on_attempt=on_attempt)
