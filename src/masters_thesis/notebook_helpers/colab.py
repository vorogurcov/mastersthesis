"""Google Colab runtime utilities."""

from __future__ import annotations

import time


def unassign_colab_kernel(delay: float = 10.0) -> None:
    """Wait for output to flush, then release the Colab runtime."""

    from google.colab import runtime

    time.sleep(delay)
    runtime.unassign()
