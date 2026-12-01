"""Small shared utilities."""

from __future__ import annotations

import subprocess
from typing import List, Sequence, Union


def terminal_command(command: Union[str, Sequence[str]], shell: bool = False):
    """Run a terminal command and return the CompletedProcess result."""
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        shell=shell,
        check=False,
    )
    return result


def ema(previous: float, sample: float, alpha: float = 0.2) -> float:
    """Exponential moving average helper for FPS / latency smoothing."""
    return (1.0 - alpha) * previous + alpha * sample
