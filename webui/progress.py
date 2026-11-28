"""Per-step progress reporting and cancellation for the generation pipelines.

The pipelines wrap their denoising loops in ``tqdm``. ``install()`` swaps the
``tqdm`` name inside the pipeline modules for ``ReportingTqdm``, which still
draws the terminal bar but also forwards each step to the running job and
raises ``Cancelled`` when the user has cancelled it.
"""

from __future__ import annotations

import threading
from typing import Callable

from tqdm import tqdm as _tqdm


class Cancelled(Exception):
    pass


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
