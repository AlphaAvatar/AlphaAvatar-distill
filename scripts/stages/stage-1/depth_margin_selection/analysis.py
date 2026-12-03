"""The three registered comparisons of depth_margin_selection (after both arms' sessions; nothing to read now).

    G - D  (signed-gradient selection minus the KL selection)
    R - D  (real-margin selection minus the KL selection)
    G - R  (gradient minus real margin)

Each, in thinking mode (primary) and non-thinking mode, on the 570-item static fluid formal core: the paired per-item
difference at the one training seed 20260726 and the percentile 95% group-bootstrap interval over the registered
independence groups (`single_operator_budget.analysis._paired`, as DMR1's v1-new comparisons). Descriptive: one
seed, no test, no promotion threshold (AGENTS.md 4.3). D is never retrained or re-evaluated: its sets are read from
its own secured evidence and must be the registered control (`depth_merge.analysis.control_problems`).
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from stages.depth_margin_selection.common import ARM_GRAD, ARM_REAL, CONTROL, DMSError, design

SCHEMA = "aadistill.stage1.depth_margin_selection.comparisons/v1"
MODES = ("H-T", "H-N")
CONDITIONS = {"G": ARM_GRAD, "R": ARM_REAL, "D": CONTROL}
PAIRS = {"G-D": ("G", "D"), "R-D": ("R", "D"), "G-R": ("G", "R")}


def compare(y: dict[str, dict[str, dict]], groups: dict[str, list[str]], seed: int) -> dict:
    """``y[mode][condition] = {item: 0/1}`` -> per mode: each condition's accuracy and the three paired
    differences (a comparison is computed only when both conditions cover every registered item)."""
    from stages.single_operator_budget import analysis as SA
    items = [i for v in groups.values() for i in v]
    out = {}
    for m in MODES:
        ym = y.get(m) or {}
        covered = {c: ym.get(c) is not None and all(i in ym[c] for i in items) for c in CONDITIONS}
        row = {"accuracy_pct": {c: (round(100 * sum(int(ym[c][i]) for i in items) / len(items), 2) if covered[c]
                                    else None) for c in CONDITIONS}, "covered": covered}
        for cid, (a, b) in PAIRS.items():
            if covered[a] and covered[b]:
                r = SA._paired({seed: ym[a]}, {seed: ym[b]}, groups, [seed])
                row[cid] = {"estimate_pp": round(100 * r["delta"], 2),
                            "ci95_pp": [round(100 * x, 2) for x in r["effect_interval"]["ci95_percentile"]],
                            "n_items": r["n_paired_records"]}
            else:
                row[cid] = {"status": "not_computed", "why": f"{a} or {b} does not cover the {len(items)} items"}
        out[m] = row
    return out


def run(outs: dict[str, Path]) -> dict:
    """Read each condition's sets from its secured evidence (``outs[cond]``), check D against the registered control
    and compare. Refuses a D that is not the registered one."""
    from stages.depth_merge import analysis as DA
    from stages.teacher_parent_initialization import analysis as TA
    d = design()
    seed = int(d["training"]["seed"])
    from stages.depth_merge import common as DC
    primary = TA.registered_items(DC.design())
    groups = TA.independence_groups(primary, DC.design())
    unit = DA.unit_sets_complete(outs["D"], CONTROL, seed)
    bad = DA.control_problems("D", unit)
    if bad:
        raise DMSError(f"the D read from {outs['D']} is not the registered control: {bad}")
    y, digests, terms = {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for c, arm in CONDITIONS.items():
            yc, dc, tc = DA.read_arm(outs[c], arm, [seed], primary, Path(tmp) / c)
            digests.update(dc)
            terms.update(tc)
            for m in MODES:
                if seed in (yc.get(m) or {}):
                    y.setdefault(m, {})[c] = yc[m][seed]
    return {"schema": SCHEMA, "seed": seed, "conditions": CONDITIONS, "comparisons": list(PAIRS),
            "n_items": len(primary), "n_groups": len(groups), "modes": compare(y, groups, seed),
            "scored_digests": digests, "terminations": terms,
            "exposure": "eval-set-1 is development-exposed: nothing here is a never-seen blind result",
            "measures": "item and group sampling with each checkpoint fixed (one training seed), not training randomness"}
