"""Per-step progress reporting and cancellation for the generation pipelines.

The pipelines wrap their denoising loops in ``tqdm``. ``install()`` swaps the
``tqdm`` name inside the pipeline modules for ``ReportingTqdm``, which still
draws the terminal bar but also forwards each step to the running job and
raises ``Cancelled`` when the user has cancelled it.
"""

from __future__ import annotations

import logging
import sys
import threading
from contextlib import contextmanager
from typing import Callable

from tqdm import tqdm as _tqdm


class Cancelled(BaseException):
    """Derives from BaseException so library code with ``except Exception`` doesn't swallow it."""


# Functions that leave state behind if cut short: context managers and finalizers, and the avatar
# models' LoRA switches, which change several weights before recording which ones are active.
_UNSAFE_NAMES = {"__enter__", "__exit__", "__del__", "set_lora_mix_step", "swap_lora_weights"}
_COMPILER = ("/torch/_inductor/", "/torch/fx/", "/torch/_dynamo/symbolic_convert.py")
_LOGGING = logging.__file__  # its handlers release their locks in a ``finally``


def _unsafe_to_interrupt(frame) -> bool:
    """True inside code that must not be cut short, or while a cancel is already unwinding."""
    if isinstance(sys.exc_info()[1], Cancelled):
        return True  # a ``finally`` block is cleaning up
    while frame is not None:
        code = frame.f_code
        if (code.co_name in _UNSAFE_NAMES or code.co_filename == _LOGGING
                or code.co_filename.startswith("<frozen importlib")
                or any(part in code.co_filename for part in _COMPILER)):  # torch.compile
            return True
        frame = frame.f_back
    return False


@contextmanager
def interruptible(cancelled: Callable[[], bool]):
    """Let code with no cancel checks of its own, such as loading weights or decoding video, be cancelled.

    A profile hook on this thread raises Cancelled at the next Python function call.
    """
    def hook(frame, event, arg):
        if event == "call" and cancelled() and not _unsafe_to_interrupt(frame):
            raise Cancelled()

    previous = sys.getprofile()
    sys.setprofile(hook)
    try:
        yield
    finally:
        sys.setprofile(previous)


_lock = threading.Lock()
_listener: Callable[[int, int], None] | None = None


def set_listener(fn: Callable[[int, int], None] | None) -> None:
    """Route step updates (done, total) to ``fn``. The worker sets this per job."""
    global _listener
    with _lock:
        _listener = fn


def _notify(done: int, total: int) -> None:
    fn = _listener
    if fn is not None:
        fn(done, total)  # may raise Cancelled


class ReportingTqdm(_tqdm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _notify(0, int(self.total or 0))

    def update(self, n=1):
        r = super().update(n)
        _notify(int(self.n), int(self.total or 0))
        return r


def install() -> None:
    import longcat_video.pipeline_longcat_video as base_mod

    base_mod.tqdm = ReportingTqdm
    try:
        import longcat_video.pipeline_longcat_video_avatar as avatar_mod
        import longcat_video.audio_process.vocal_separator as vocals_mod
    except ImportError:  # avatar extras (audio_separator, librosa) not installed
        return
    avatar_mod.tqdm = ReportingTqdm
    vocals_mod.tqdm = ReportingTqdm
