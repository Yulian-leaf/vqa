from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class Logger:
    """Tiny TensorBoard logger compatible with the calls in Train.py.

    If TensorBoard is not available, methods become no-ops.
    """

    log_dir: str
    _writer: Optional[object] = None

    def __post_init__(self) -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter

            self._writer = SummaryWriter(self.log_dir)
        except Exception:
            self._writer = None

    def scalar_summary(self, tag: str, value, step: int) -> None:  # noqa: ANN001
        if self._writer is None:
            return
        self._writer.add_scalar(tag, value, step)

    def histo_summary(self, tag: str, values, step: int) -> None:  # noqa: ANN001
        if self._writer is None:
            return
        self._writer.add_histogram(tag, values, step)
