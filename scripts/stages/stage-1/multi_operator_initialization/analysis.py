#!/usr/bin/env python3
"""MOI round 1's registered analysis (``design.json :: analysis``), written before any MOI set exists, the hybrid's
init is built or its coefficient measured (2026-12-27); it reads only sealed sets.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/analysis.py \\
        {check | run --evidence <pair session's secured evidence> [--write]}

1. **The primary comparison** -- the ONE pair ``hybrid - mos_q24`` at seed 20260726: the hybrid's sets from the pair
   session (``<evidence>/<hybrid>/<unit>/<mode dir>/generations``) against the COMPLETED Q24 + MOS seed-20260726 unit's
   sealed sets (the generation directories MOS's analysis read, ``results/mos_analysis.json``), never regenerated.
   MOS's registered analysis exactly (`single_operator_budget.analysis.decide`): per mode the per-item correctness on
   the 570-item static fluid core, delta, the two-sided group-level paired sign-flip test (B = 100,000) and the 95%
   group-bootstrap effect interval over the 558 independence groups, Holm m = 1, the non-thinking pair tested only if
   the thinking pair rejects; ``<X>_BETTER`` / ``NOT_DISTINGUISHED``, never equivalence; both sets of a mode under the
   same protocol digest.
2. **Repeatability of the reference** -- Q24 + MOS seed 20260801 (``<evidence>/mos_q24/<unit>/...``) and seed
   20260726, EACH reported per mode in full, and their difference with the group-bootstrap interval (each group's items
   at both seeds resampled together). DESCRIPTIVE: no test, no decision; never pooled with the hybrid; the primary pair
   never takes the lower seed.

Scope (registered): eval-set-1 is development-exposed (not blind); the intervals resample item groups at fixed
checkpoints and do not contain the distribution of training randomness; two seeds cannot establish equivalence or
stability; one hybrid seed is exploratory. Validation and auxiliary losses are never read here.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.multi_operator_initialization.analysis/v1"
RESULT = C.RESULTS / "moi_analysis.json"
SEED1 = 20260726


class AnalysisError(RuntimeError):
    pass


def design(root: Path = C.REPO) -> dict:
    return C.read_json(Path(root) / C.rel(C.DESIGN))


def mode_dirs(root: Path = C.REPO) -> dict[str, str]:
    return {m: v["dir"] for m, v in design(root)["evaluation"]["protocol"]["modes"].items()}


def _complete_digest(gd: Path) -> str:
    doc = C.read_json(Path(gd).parent / "completion.json")
    if not doc.get("complete"):
        raise AnalysisError(f"{gd}: its completion record is not complete")
    return doc["protocol_digest"]


def seed1_sets(root: Path = C.REPO) -> dict[str, Path]:
    """The completed Q24 + MOS seed-20260726 unit's sealed sets, as MOS's registered analysis read them, each complete
    under its protocol digest."""
    a = C.read_json(C.source_path("analysis", root))
    out = {}
    for mode in mode_dirs(root):
        gd = Path(a["descriptive"][mode]["mos_q24"]["generations"])
        if _complete_digest(gd) != a["descriptive"][mode]["mos_q24"]["protocol_digest"]:
            raise AnalysisError(f"{mode}: the sealed set's protocol digest is not the one MOS's analysis read")
        out[mode] = gd
    return out


def check(root: Path = C.REPO) -> dict:
    """$0, before any MOI set exists: the comparator's sealed sets are present and complete under their digests, and
    the registered items and groups resolve."""
    from stages.teacher_parent_initialization import analysis as TA
    d = design(root)
    primary = TA.registered_items(d)
    groups = TA.independence_groups(primary, d)
    sets = seed1_sets(root)
    return {"comparator_sets": {m: str(p) for m, p in sets.items()}, "items": len(primary), "groups": len(groups),
            "pairs": d["analysis"]["comparisons"], "ok": len(primary) == 570 and len(groups) == 558}


def run(evidence: Path, root: Path = C.REPO, tmp: Path | None = None) -> dict:
    from stages.ffn_attention_allocation import analysis as FA
    from stages.single_operator_budget import analysis as SA
    from stages.teacher_parent_initialization import analysis as TA
    d = design(root)
    primary = TA.registered_items(d)
    groups = TA.independence_groups(primary, d)
    hy, ref = (tuple(p) for p in d["analysis"]["comparisons"]).__next__()
    s2 = C.seed2(root)
    hy_unit = f"{hy}-s{d['arms'][hy]['seeds'][0]}"
    owned = tempfile.TemporaryDirectory(prefix="moi_analysis_") if tmp is None else None
    tmp = Path(owned.name) if owned else Path(tmp)
    try:
        s1 = seed1_sets(root)
        y, y2, desc = {}, {}, {}
        for mode, sub in mode_dirs(root).items():
            dirs = {hy: FA.find_set(Path(evidence) / hy, hy_unit, sub), ref: s1[mode],
                    "mos_q24_s2": FA.find_set(Path(evidence) / s2["name"], s2["unit"], sub)}
            dig = {a: _complete_digest(gd) for a, gd in dirs.items()}
            if len(set(dig.values())) != 1:
                raise AnalysisError(f"{mode}: the sets were generated under different protocols: {dig}")
            for a, gd in dirs.items():
                r = FA.read_set(gd, primary, tmp / f"{a}_{mode}")
                desc.setdefault(mode, {})[a] = {
                    "generations": str(gd), "protocol_digest": dig[a],
                    "static_core": {"n": len(r["static"]), "correct": sum(r["static"].values()),
                                    "accuracy_pct": SA._pp(sum(r["static"].values()) / len(primary))},
                    "by_axis": TA.by_axis(None, r["static_rows"]),
                    "interactive_episodes": {"n": len(r["interactive"]), "correct": sum(r["interactive"].values())},
                    "terminations": r["terminations"], "generated_tokens": FA.generated_tokens(Path(gd), primary)}
                if a == "mos_q24_s2":
                    y2.setdefault(mode, {})[0] = r["static"]
                else:
                    y.setdefault(a, {}).setdefault(mode, {})[SEED1] = r["static"]
        decision = SA.decide(y, [(hy, ref)], groups, [SEED1])
        rep = {mode: {"seed_20260801_minus_seed_20260726": SA._paired(y2[mode], {0: y[ref][mode][SEED1]}, groups, [0]),
                      "role": "descriptive: no test, no decision"} for mode in mode_dirs(root)}
        return {"schema": SCHEMA, "computed_utc": C.utc(),
                "registered": {k: d["analysis"][k] for k in ("comparisons", "primary", "key_secondary", "statistic",
                                                             "test", "effect_interval", "multiplicity", "decision",
                                                             "repeatability", "scope")},
                "n_items": len(primary), "n_groups": len(groups),
                "arms": {hy: hy_unit, ref: C.source(root)["unit"], "mos_q24_s2": s2["unit"]},
                "decision": decision, "repeatability": rep, "descriptive": desc,
                "role": "the registered decision and the descriptive repeatability, recomputed from the sealed sets"}
    finally:
        if owned:
            owned.cleanup()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("check", "run"))
    ap.add_argument("--evidence", default=None)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        print(C.dumps(check()))
        return 0
    doc = run(Path(a.evidence))
    if a.write:
        C.write_json(RESULT, doc)
    print(json.dumps({m: {k: {kk: v.get(kk) for kk in ("status", "delta", "p_two_sided", "verdict")}
                          for k, v in doc["decision"][m].items() if not k.startswith("_")} for m in ("H-T", "H-N")},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
