"""Placeholder CLEVR parser/embedding API.

`GCN_Training/Dataset.py` expects a `clevr_parser` module providing `Parser` and
`Embedder` with a `.get_backend(identifier=...)` method.

The full implementation depends on external NLP tooling (spaCy models, and a
custom CLEVR scene graph pipeline) which is not included in this workspace.

This stub exists to unblock imports; it will raise a clear error if you try to
actually run preprocessing without the real implementation.
"""

from __future__ import annotations


class _Backend:
    def __init__(self, kind: str):
        self.kind = kind

    def get_backend(self, identifier: str):  # noqa: ANN001
        return self

    def __getattr__(self, name: str):
        raise NotImplementedError(
            "`clevr_parser` stub in this workspace does not implement runtime parsing/embedding. "
            "You need the original clevr_parser implementation (and spaCy model) to use this. "
            f"Attempted to access method: {name}"
        )


class Parser(_Backend):
    def __init__(self, backend: str = "spacy", model: str = "en_core_web_sm", **kwargs):  # noqa: ANN003
        super().__init__(kind=f"parser:{backend}:{model}")


class Embedder(_Backend):
    def __init__(self, backend: str = "torch", parser=None, **kwargs):  # noqa: ANN001,ANN003
        super().__init__(kind=f"embedder:{backend}")
