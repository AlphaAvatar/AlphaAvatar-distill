"""The registered comparisons of depth_end_residual_selection (after its training session; nothing to read now).

    F - D  (end-of-stack absolute residual selection minus the KL selection)
    F - G  (minus depth_margin_selection's signed-gradient selection)
    F - R  (minus depth_margin_selection's real-margin selection)
    F - E  (minus depth_residual_selection's local window residual selection)

Each, in thinking mode (primary) and non-thinking mode, on the 570-item static fluid formal core: the paired per-item
difference at the one training seed 20260726 and the percentile 95% group-bootstrap interval over the registered
independence groups (`depth_margin_selection.analysis.compare`'s statistic, as depth_residual_selection's). Descriptive:
one seed, no test, no winner rule, no composite score, no promotion threshold, no automatic second seed (AGENTS.md
4.3). D, G, R and E are never retrained or re-evaluated here: their sets are read from their own secured evidence, and
D must be the registered control (`depth_merge.analysis.control_problems`). The margin arms read derived responses
during their selection (disclosed with every comparison against them).

F - E changes two things at once -- where the change is measured (the end of the stack vs a local window) and whether
it is divided by a reference energy (no vs yes) -- so a difference is not attributable to either alone.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from stages.depth_end_residual_selection.common import ARM, CONTROL, DMS_GRAD, DMS_REAL, DRS_ARM, DERSError, design

SCHEMA = "aadistill.stage1.depth_end_residual_selection.comparisons/v1"
MODES = ("H-T", "H-N")
CONDITIONS = {"F": ARM, "D": CONTROL, "G": DMS_GRAD, "R": DMS_REAL, "E": DRS_ARM}
PAIRS = {"F-D": ("F", "D"), "F-G": ("F", "G"), "F-R": ("F", "R"), "F-E": ("F", "E")}
NOTES = {"F-G": "G's selection read depth_margin_selection's derived preference responses; F's read none",
         "F-R": "R's selection read depth_margin_selection's derived preference responses; F's read none",
         "F-E": "measurement position (end of stack vs local window) and normalisation (none vs the window's reference "
                "energy) both change: not attributable to either alone"}


def compare(y: dict[str, dict[str, dict]], groups: dict[str, list[str]], seed: int) -> dict:
    """``y[mode][condition] = {item: 0/1}`` -> per mode: each condition's accuracy and the paired differences (a
    comparison is computed only when both conditions cover every registered item)."""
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
            if cid in NOTES:
                row[cid]["note"] = NOTES[cid]
        out[m] = row
    return out


def run(outs: dict[str, Path], reuse: dict | None = None) -> dict:
    """``outs[cond]``: each condition's secured ``store/out`` (F this experiment's training session; D SOB1's; G and R
    depth_margin_selection's; E depth_residual_selection's). Refuses a D that is not the registered control.

    ``reuse``: a verified reuse record (`reuse.record`): F's initialization is a condition's, tensor for tensor, under
    the same protocol and seed, so F has no training unit of its own -- its sets ARE that condition's (read from that
    condition's evidence) and the comparison with it is reported as identical by reuse, never computed as if it were
    an independent training."""
    from stages.depth_merge import analysis as DA
    from stages.depth_merge import common as DC
    from stages.teacher_parent_initialization import analysis as TA
    seed = int(design()["training"]["seed"])
    primary = TA.registered_items(DC.design())
    groups = TA.independence_groups(primary, DC.design())
    bad = DA.control_problems("D", DA.unit_sets_complete(outs["D"], CONTROL, seed))
    if bad:
        raise DERSError(f"the D read from {outs['D']} is not the registered control: {bad}")
    source = None
    if reuse is not None:
        from stages.depth_end_residual_selection import reuse as RU
        probs = RU.record_problems(reuse)
        if probs:
            raise DERSError(f"the reuse record does not hold: {probs}")
        source = RU.LABEL[reuse["reuses"]]
    read = {c: (outs[c], arm) for c, arm in CONDITIONS.items() if c != "F"}
    read["F"] = read[source] if source else (outs["F"], ARM)
    y, digests, terms = {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for c, (out, arm) in read.items():
            yc, dc, tc = DA.read_arm(out, arm, [seed], primary, Path(tmp) / c)
            digests.update(dc)
            terms.update(tc)
            for m in MODES:
                if seed in (yc.get(m) or {}):
                    y.setdefault(m, {})[c] = yc[m][seed]
    modes = compare(y, groups, seed)
    if source:
        for m in MODES:
            modes[m][f"F-{source}"] = {"status": "identical_by_reuse",
                                       "why": f"F reuses {reuse['reuses']}: the same weights, not an independent run"}
    return {"schema": SCHEMA, "seed": seed, "conditions": CONDITIONS, "comparisons": list(PAIRS),
            "reuse": None if not source else {"F_reuses": reuse["reuses"], "statement": reuse["statement"],
                                              "evidence": reuse["evidence"]},
            "n_items": len(primary), "n_groups": len(groups), "modes": modes,
            "scored_digests": digests, "terminations": terms,
            "no_decision_rule": "no winner rule, composite score, promotion threshold or automatic second seed: the "
                                "maintainer chooses which method trains a second seed",
            "exposure": "eval-set-1 is development-exposed: nothing here is a never-seen blind result",
            "measures": "item and group sampling with each checkpoint fixed (one training seed), not training randomness"}
