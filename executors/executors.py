from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DummyExecutor:
    """Fallback executor.

    The original CLEVR symbolic executor is not included in this repo snapshot.
    This dummy executor lets the code import/run while making the limitation explicit.
    """

    def run(self, program, image_idx, split):  # noqa: ANN001
        return "error"


def get_executor(opt):  # noqa: ANN001
    if getattr(opt, "executor", "dummy") == "dummy":
        return DummyExecutor()

    raise NotImplementedError(
        "CLEVR executor is not included in this workspace. "
        "Use `--executor dummy` to run a dry import/training loop, "
        "or plug in the real executor implementation from the original project."
    )
