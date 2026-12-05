"""The window rule of the residual search: which surviving blocks form candidate ``B``'s window (experiment layer).

With ``A``, ``B``, ``C`` three ADJACENT SURVIVING blocks of the current student (their teacher indices; a block the
search already removed is never in a window, so for surviving blocks [1, 4, 7] the window of 4 is ``F_7(F_4(F_1(x)))``
against ``F_7(F_1(x))``):

* ``middle`` -- ``B`` has a surviving predecessor ``A`` and successor ``C``: path ``(A, B, C)``,
  ``x`` = ``A``'s input, ``y = C(B(A(x)))``, ``y_-B = C(A(x))``;
* ``first`` -- ``B`` is the first surviving block: path ``(B, C)``, ``x`` = ``B``'s input (the embedding output),
  ``y = C(B(x))``, ``y_-B = C(x)``;
* ``last`` -- ``B`` is the last surviving block: path ``(A, B)``, ``x`` = ``A``'s input, ``y = B(A(x))``,
  ``y_-B = A(x)``.

The boundary windows are SHORTER (two blocks): their reference energy is that of a two-block update. No block is
protected (the eligibility of D's and depth_margin_selection's searches).
"""
from __future__ import annotations

from collections.abc import Sequence

from aadistill.initialization.statistics.window_residual import Window

RULE = "adjacent_surviving_v1"


def window_for(surviving: Sequence[int], b: int) -> Window:
    surv = [int(i) for i in surviving]
    if len(surv) < 2:
        raise ValueError(f"a window needs two surviving blocks, the student has {surv}")
    k = surv.index(int(b))
    w = Window(candidate=int(b), path=tuple(surv[max(k - 1, 0):k + 2]))
    w.check(surv)
    return w


def kind_of(surviving: Sequence[int], b: int) -> str:
    surv = [int(i) for i in surviving]
    k = surv.index(int(b))
    return "first" if k == 0 else ("last" if k == len(surv) - 1 else "middle")


def describe(surviving: Sequence[int], b: int) -> dict:
    """The record of ``b``'s window: its members (teacher indices) and where ``x`` and ``y`` are read."""
    w = window_for(surviving, b)
    kind = kind_of(surviving, b)
    return {"kind": kind, "path": list(w.path), "x": f"input of {w.path[0]}", "y": f"output of {w.path[-1]}",
            "y_without": (f"output of {list(w.after)} re-run on the input of {b}" if w.after
                          else f"the input of {b} (= the output of {w.path[0]})")}
