from __future__ import annotations

from collections.abc import Mapping


class frozendict(dict):
    """A hashable, immutable-ish dict.

    Good enough for use as an LRU-cache key wrapper in this repo.
    """

    def __hash__(self) -> int:  # type: ignore[override]
        return hash(tuple(sorted(self.items())))

    def _immutable(self, *args, **kwargs):  # noqa: ANN001
        raise TypeError("frozendict is immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable


def is_frozendict(obj) -> bool:
    return isinstance(obj, frozendict)


def freeze_mapping(m: Mapping) -> frozendict:
    return frozendict(m)
