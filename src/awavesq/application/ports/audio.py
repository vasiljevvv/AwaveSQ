"""Audio I/O boundary used by application workflows."""
from __future__ import annotations

from typing import Protocol

import numpy as np


class AudioCapturePort(Protocol):
    """Minimal interface for acquiring a recorded input signal."""

    def record(
        self,
        *,
        duration_seconds: float,
        sample_rate_hz: int,
        input_channel: int,
    ) -> np.ndarray:
        """Return a mono floating-point recording."""
        ...
