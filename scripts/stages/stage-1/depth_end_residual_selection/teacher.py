"""The teacher an end-residual selection session reads: depth_margin_selection's loader and byte check
(`depth_margin_selection.teacher`: every shard, config and tokenizer file against the pinned identity; bf16, SDPA
attention, no KV cache, frozen), refused unless this design names the same root teacher."""
from __future__ import annotations

from stages.depth_end_residual_selection.common import DERSError, design


def _same_teacher() -> None:
    from stages.depth_margin_selection.common import design as dms_design
    a, b = design()["teacher"], dms_design()["teacher"]
    keys = ("model", "revision", "root_teacher_id", "root_teacher_sha256")
    if any(a[k] != b[k] for k in keys):
        raise DERSError("this design's teacher is not the one depth_margin_selection's loader checks")


def check(path):
    from stages.depth_margin_selection import teacher as T
    _same_teacher()
    return T.check(path)


def load(device: str, path=None):
    from stages.depth_margin_selection import teacher as T
    _same_teacher()
    return T.load(device, path)
