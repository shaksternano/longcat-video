"""Per-step progress reporting and cancellation for the generation pipelines.

The pipelines wrap their denoising loops in ``tqdm``. ``install()`` swaps the
``tqdm`` name inside the pipeline modules for ``ReportingTqdm``, which still
draws the terminal bar but also forwards each step to the running job and
raises ``Cancelled`` when the user has cancelled it.
"""

from __future__ import annotations

import sys
import threading
from contextlib import contextmanager
from typing import Callable

from tqdm import tqdm as _tqdm


class Cancelled(BaseException):
    """Derives from BaseException so library code with ``except Exception`` doesn't swallow it."""


def _unsafe_to_interrupt(frame) -> bool:
    """True inside an import or cleanup code, which must not be cut short."""
    while frame is not None:
        code = frame.f_code
        if code.co_filename.startswith("<frozen importlib") or code.co_name in ("__exit__", "__del__"):
            return True
        frame = frame.f_back
    return False


@contextmanager
def interruptible(cancelled: Callable[[], bool]):
    """Let a long call with no cancel checks of its own, such as loading weights, be cancelled.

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
    except ImportError:  # avatar extras (audio_separator, librosa) not installed
        return
    avatar_mod.tqdm = ReportingTqdm
