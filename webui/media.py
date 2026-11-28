"""Video encoding helpers. Output is H.264/yuv420p MP4 so browsers can play it."""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image


def to_uint8(frames) -> np.ndarray:
    """Float [0,1] array, uint8 array, or list of PIL images -> uint8 (T,H,W,3)."""
    if isinstance(frames, np.ndarray):
        if frames.dtype == np.uint8:
            return frames
        return (np.clip(frames, 0.0, 1.0) * 255).round().astype(np.uint8)
    return np.stack([np.asarray(f.convert("RGB")) for f in frames])


def to_pil(frames) -> list[Image.Image]:
    return [Image.fromarray(f) for f in to_uint8(frames)]


def resize_all(frames: Sequence[Image.Image], size: tuple[int, int]) -> list[Image.Image]:
    return [f if f.size == size else f.resize(size, Image.BICUBIC) for f in frames]


def save_mp4(frames, path: Path, fps: float, audio: Path | None = None, crf: int = 16) -> None:
    """Encode frames with ffmpeg, optionally muxing an audio track (cut to the video length)."""
    video = np.ascontiguousarray(to_uint8(frames))
    n, h, w, c = video.shape
    if c != 3 or n == 0:
        raise ValueError(f"expected non-empty RGB frames, got {video.shape}")
    path = Path(path)
    tmp = path.with_name(path.stem + ".part.mp4")
    cmd = ["ffmpeg", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", f"{w}x{h}", "-framerate", str(fps),
           "-i", "pipe:0"]
    if audio is not None:
        cmd += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-shortest"]
    cmd += ["-t", f"{n / fps:.6f}",
            # yuv420p needs even dimensions
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(tmp)]
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors)
        try:
            for start in range(0, n, 16):
                try:
                    proc.stdin.write(memoryview(video[start:start + 16]).cast("B"))
                except BrokenPipeError:  # ffmpeg gave up; its exit code and message say why
                    break
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
            while (code := proc.poll()) is None:  # polled rather than waited for, so Cancel can interrupt it
                time.sleep(0.02)
        except BaseException:
            proc.kill()
            proc.wait()
            tmp.unlink(missing_ok=True)
            raise
        errors.seek(0)
        err = errors.read().decode(errors="replace")
    if code:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed ({code}): {err.strip()[-500:]}")
    tmp.replace(path)  # atomic, so the browser never fetches a half-written file


def video_fps(path: Path) -> float:
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps or 30.0


def audio_duration(path: Path) -> float:
    """Duration in seconds of an audio (or video) file, via ffprobe."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, timeout=30)
    try:
        seconds = float(out.stdout.strip())
    except ValueError:
        raise ValueError(f"Could not read the length of {Path(path).name}; is it a valid audio file?")
    if seconds <= 0:
        raise ValueError(f"{Path(path).name} is empty")
    return seconds
