#!/usr/bin/env python3
"""MOS's registered analysis (`design.json :: analysis`), written before the coefficient is frozen and before any set
of the new arm exists (2026-12-26); it reads only sealed sets.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/module_output_supervision/analysis.py --evidence <scr>/store/out [--write]

``--evidence``: the training session's secured evidence directory; the new arm's set of each mode is the one
``<unit>/<mode dir>/generations`` under it. The comparator is FAA's sealed Q24 unit: its two sets where
`design.py evidence` checked them (``results/mos_evidence.json :: comparator``: complete, bound to its final, the
registered protocol, the static core re-scored equal to FAA's analysis), never retrained or regenerated.

Exactly as registered, reusing the project's statistics (`single_operator_budget.analysis.decide`, FAA's set
reading): per mode the per-item correctness on the 570-item static fluid core (the registered scorer re-run); the ONE
pair ``mos_q24 - faa_ffn3200_q24``: delta, TPI1's two-sided group-level paired sign-flip test (B = 100,000) and the
95% group-bootstrap effect interval (10,000; not adjusted, beside the test) over the 558 independence groups; Holm
with m = 1 per mode; the non-thinking pair tested only if the thinking pair rejects (serial gatekeeping), otherwise
descriptive; a mode decided only when both arms cover all 570 items; ``<X>_BETTER`` / ``NOT_DISTINGUISHED`` (never
equivalence). The sets of both arms must carry the same protocol digest per mode.

Descriptive only: per arm and mode every eval-set-1 unit (correct and usable), the static core by reasoning axis,
the interactive episodes, terminations and generated tokens (all turns; natural terminations as their own subset).
Validation loss, the auxiliary loss and training curves are process diagnostics and never read here.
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

from stages.module_output_supervision import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.module_output_supervision.analysis/v1"
RESULT = "mos_analysis.json"


class AnalysisError(RuntimeError):
    pass


def design(root: Path = REPO) -> dict:
    return C.read_json(Path(root) / C.rel(C.DESIGN))


def mode_dirs(root: Path = REPO) -> dict[str, str]:
    return {m: v["dir"] for m, v in design(root)["evaluation"]["protocol"]["modes"].items()}


def comparator_sets(root: Path = REPO) -> dict[str, Path]:
    """The comparator's sets as `design.py evidence` checked them (refused unless every check passed)."""
    doc = C.read_json(Path(root) / C.rel(C.RESULTS / "mos_evidence.json"))
    if not doc.get("ok"):
        raise AnalysisError(f"the evidence check lists problems: {doc.get('problems')}")
    return {m: Path(s["dir"]) for m, s in doc["comparator"]["sets"].items()}


def _protocol_digest(gd: Path) -> str:
    doc = C.read_json(Path(gd).parent / "completion.json")
    if not doc.get("complete"):
        raise AnalysisError(f"{gd}: its completion record is not complete")
    return doc["protocol_digest"]


def run(evidence: Path, root: Path = REPO, comparator: dict | None = None, tmp: Path | None = None) -> dict:
    from stages.ffn_attention_allocation import analysis as FA
    from stages.single_operator_budget import analysis as SA
    from stages.teacher_parent_initialization import analysis as TA
    d = design(root)
    primary = TA.registered_items(d)
    groups = TA.independence_groups(primary, d)
    seeds = [int(s) for s in d["training"]["seeds"]]
    if len(seeds) != 1:
        raise AnalysisError(f"the design registers seeds {seeds}; this analysis reads one")
    pairs = [tuple(p) for p in d["analysis"]["comparisons"]]
    if len(pairs) != 1:
        raise AnalysisError(f"the design registers {len(pairs)} pairs; this analysis reads one")
    new, ref = pairs[0]
    cset = comparator if comparator is not None else comparator_sets(root)
    owned = tempfile.TemporaryDirectory(prefix="mos_analysis_") if tmp is None else None
    tmp = Path(owned.name) if owned else Path(tmp)
    try:
        sets, y, items = {}, {}, FA.eval_items()
        for mode, sub in mode_dirs(root).items():
            dirs = {new: FA.find_set(Path(evidence), C.unit(root), sub), ref: cset[mode]}
            dig = {a: _protocol_digest(gd) for a, gd in dirs.items()}
            if len(set(dig.values())) != 1:
                raise AnalysisError(f"{mode}: the two arms' sets were generated under different protocols: {dig}")
            for a, gd in dirs.items():
                r = FA.read_set(gd, primary, tmp / f"{a}_{mode}")
                sets.setdefault(mode, {})[a] = {"generations": str(gd), "protocol_digest": dig[a], **r,
                                                "full_set": FA.full_set(gd, tmp / f"{a}_{mode}_full", items)}
                y.setdefault(a, {}).setdefault(mode, {})[seeds[0]] = r["static"]
        decision = SA.decide(y, pairs, groups, seeds)
        desc = {}
        for mode in mode_dirs(root):
            for a in (new, ref):
                r = sets[mode][a]
                desc.setdefault(mode, {})[a] = {
                    "label": r["label"], "generations": r["generations"], "protocol_digest": r["protocol_digest"],
                    "static_core": {"n": len(r["static"]), "correct": sum(r["static"].values()),
                                    "accuracy_pct": SA._pp(sum(r["static"].values()) / len(primary))},
                    "by_axis": TA.by_axis(None, r["static_rows"]),
                    "interactive_episodes": {"n": len(r["interactive"]), "correct": sum(r["interactive"].values())},
                    "eval_set_1": r["full_set"], "terminations": r["terminations"],
                    "generated_tokens": FA.generated_tokens(Path(r["generations"]), primary)}
        return {"schema": SCHEMA, "computed_utc": C.utc(),
                "registered": {k: d["analysis"][k] for k in ("comparisons", "primary", "key_secondary", "statistic",
                                                             "test", "effect_interval", "multiplicity", "decision",
                                                             "scope", "main_judgement")},
                "seed": seeds[0], "n_items": len(primary), "n_groups": len(groups),
                "arms": {new: C.unit(root), ref: C.source(root)["unit"]},
                "decision": decision, "descriptive": desc,
                "role": "the registered decision recomputed from the sealed sets; everything under descriptive is "
                        "descriptive only; validation and auxiliary losses are never read"}
    finally:
        if owned:
            owned.cleanup()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    doc = run(Path(a.evidence))
    if a.write:
        C.write_json(C.RESULTS / RESULT, doc)
    print(json.dumps({m: {k: {kk: v.get(kk) for kk in ("status", "delta", "p_two_sided", "verdict")}
                          for k, v in doc["decision"][m].items() if not k.startswith("_")}
                      for m in ("H-T", "H-N")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
