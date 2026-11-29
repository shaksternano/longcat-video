"""Which machine this is, for the optimizations that only pay off on some hardware."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

DMI_PRODUCT = Path("/sys/class/dmi/id/product_name")


@lru_cache(maxsize=None)
def is_dgx_spark() -> bool:
    """True on an NVIDIA DGX Spark, or another machine built on its GB10 chip."""
    import torch

    if torch.cuda.is_available() and "GB10" in torch.cuda.get_device_name():
        return True
    try:
        return "dgx_spark" in DMI_PRODUCT.read_text().strip().lower().replace(" ", "_")
    except OSError:
        return False
