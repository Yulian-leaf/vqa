"""Compatibility wrapper.

Upstream code expects `import utils.utils as utils`.
The actual implementations live in `GCN_Training/utils.py` in this workspace.
"""

from __future__ import annotations

from GCN_Training.utils import *  # noqa: F403
