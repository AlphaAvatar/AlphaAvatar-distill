#!/usr/bin/env python3
"""FAA's registered analysis (`design.json :: analysis`), written before any result of this round exists
(2026-12-23, while the pair session waited for capacity) and reading only the sealed sets.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/ffn_attention_allocation/analysis.py --evidence <arm>=<dir> [--evidence ...] [--write]

``--evidence``: each new arm's secured evidence directory (the pair session's ``<scr>/store/out`` or the arm's part of
it); the arm's set of each mode is the one directory ``<unit>/<mode dir>/generations`` under it. The central arm is
SOB1's ``ffn_attention-s20260726``: its two sealed sets, where `baseline.py` checked them (``results/central_reuse.json
:: sets``), never retrained or re-evaluated.

What is computed, exactly as registered:

* per mode and arm, the per-item correctness on the static fluid formal core (the 570 registered items, the registered
  scorer re-run here: `teacher_parent_initialization.analysis.rescore`), at the one seed 20260726;
* the three registered pairs (Q24 - central, Q8 - central, Q24 - Q8): delta = mean item difference, TPI1's two-sided
  group-level paired sign-flip test (B = 100,000, ``default_rng(20261119)``) and the percentile 95% group-bootstrap
  interval (10,000, ``default_rng(20261120)``) over the 558 registered independence groups -- SOB1's `decide`:
  family 1 = the thinking-mode pairs, Holm at 0.05 with m = 3 always; family 2 = the non-thinking pairs, tested only
  if family 1 rejects all three, otherwise descriptive; a mode is decided only when all three arms cover all 570
  items; verdicts ``<X>_BETTER`` / ``<Y>_BETTER`` / ``NOT_DISTINGUISHED`` (never equivalence);
* descriptive only: per arm and mode the static core by reasoning axis, the interactive episodes, every supporting
  unit's registered headline, and the terminations (natural, degeneration stop, context-limit hit) apart from
  correctness.

Validation loss and training curves are process diagnostics, never read here.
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

from stages.ffn_attention_allocation import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.ffn_attention_allocation.analysis/v1"
CENTRAL = "central"
RESULT = "faa_analysis.json"


class AnalysisError(RuntimeError):
    pass


def design(root: Path = REPO) -> dict:
    return C.read_json(Path(root) / C.rel(C.DESIGN))


def pairs(root: Path = REPO) -> list[tuple[str, str]]:
    return [tuple(p) for p in design(root)["analysis"]["comparisons"]]


def mode_dirs(root: Path = REPO) -> dict[str, str]:
    return {m: v["dir"] for m, v in design(root)["evaluation"]["protocol"]["modes"].items()}


def find_set(evidence: Path, unit: str, mode_dir: str) -> Path:
    """The one ``<unit>/<mode dir>/generations`` directory under ``evidence``; none or several refuse."""
    got = sorted(p for p in Path(evidence).rglob("generations")
                 if p.is_dir() and p.parent.name == mode_dir and p.parent.parent.name == unit)
    if len(got) != 1:
        raise AnalysisError(f"{evidence}: {len(got)} sets of {unit}/{mode_dir} (one is required): {got[:4]}")
    return got[0]


def central_sets(root: Path = REPO) -> dict[str, Path]:
    """The central arm's two sealed sets as `baseline.py` checked them (complete, bound to its final and to the
    protocol hashes the new arms bind)."""
    doc = C.read_json(Path(root) / C.rel(C.RESULTS / "central_reuse.json"))
    if doc.get("material_incompatibilities"):
        raise AnalysisError(f"the central reuse check lists incompatibilities: {doc['material_incompatibilities']}")
    out = {}
    for mode, s in doc["sets"].items():
        if not (s.get("complete") and s.get("bound_to_the_final") and s.get("protocol_equal_to_faa")):
            raise AnalysisError(f"the central {mode} set is not reusable as checked: {s}")
        out[mode] = Path(s["dir"]) / "generations"
    return out


def label_of(gd: Path) -> str:
    """The label every record of the set carries (the runners write it into each record they seal)."""
    labels = set()
    for f in sorted(Path(gd).glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                labels.add(json.loads(line).get("label"))
    if len(labels) != 1 or None in labels:
        raise AnalysisError(f"{gd}: the records carry labels {sorted(map(str, labels))}, not one")
    return labels.pop()


def read_set(gd: Path, primary: list[str], tmp: Path) -> dict:
    """One sealed set: SOB1's reading (`single_operator_budget.analysis._set_reading`: the registered scorer's static
    core, interactive episodes, supporting units, headlines, the scored directory's digest), its terminations and
    the static core's rows by reasoning axis; refused unless the static core is the registered items."""
    from stages.single_operator_budget import analysis as SA
    from stages.teacher_parent_initialization import analysis as TA
    label = label_of(gd)
    r = SA._set_reading(gd, label, tmp)
    if sorted(r["static"]) != sorted(primary):
        raise AnalysisError(f"{gd}: the static core is {len(r['static'])} items, not the registered {len(primary)}")
    rows = TA.rescore(gd, label, tmp / "axes")["static"]
    return {**r, "label": label, "terminations": SA.terminations(gd, primary), "static_rows": rows}


def run(evidence: dict[str, Path], root: Path = REPO, tmp: Path | None = None, central: dict | None = None) -> dict:
    """The registered analysis over the three arms' sealed sets (module docstring)."""
    from stages.single_operator_budget import analysis as SA
    from stages.teacher_parent_initialization import analysis as TA
    d = design(root)
    primary = TA.registered_items(d)
    groups = TA.independence_groups(primary, d)
    seeds = [int(s) for s in d["training"]["seeds"]]
    if len(seeds) != 1:
        raise AnalysisError(f"the design registers seeds {seeds}; this analysis reads one")
    seed = seeds[0]
    prs = pairs(root)
    new = [a for a in C.arm_names(root)]
    if sorted(evidence) != sorted(new):
        raise AnalysisError(f"evidence for {sorted(evidence)}, the arms are {new}")
    cset = central if central is not None else central_sets(root)
    owned = tempfile.TemporaryDirectory(prefix="faa_analysis_") if tmp is None else None
    tmp = Path(owned.name) if owned else Path(tmp)
    try:
        sets, y = {}, {}
        for mode, sub in mode_dirs(root).items():
            for a in [*new, CENTRAL]:
                gd = cset[mode] if a == CENTRAL else find_set(evidence[a], C.unit_of(a, root), sub)
                r = read_set(gd, primary, tmp / f"{a}_{mode}")
                sets.setdefault(mode, {})[a] = {"generations": str(gd), **r}
                y.setdefault(a, {}).setdefault(mode, {})[seed] = r["static"]
        decision = SA.decide(y, prs, groups, seeds)
        desc = {}
        for mode in mode_dirs(root):
            for a in [*new, CENTRAL]:
                r = sets[mode][a]
                desc.setdefault(mode, {})[a] = {
                    "label": r["label"], "generations": r["generations"], "scored_digest": r["digest"],
                    "static_core": {"n": len(r["static"]), "correct": sum(r["static"].values()),
                                    "accuracy_pct": SA._pp(sum(r["static"].values()) / len(primary))},
                    "by_axis": TA.by_axis(None, r["static_rows"]),
                    "interactive_episodes": {"n": len(r["interactive"]), "correct": sum(r["interactive"].values())},
                    "supporting_units": {u: {"n": len(v), "correct": sum(v.values())} for u, v in r["units"].items()},
                    "headlines": r["headlines"], "terminations": r["terminations"]}
        return {"schema": SCHEMA, "computed_utc": C.utc(),
                "registered": {k: d["analysis"][k] for k in ("comparisons", "primary", "key_secondary", "statistic",
                                                             "test", "effect_interval", "multiplicity", "decision",
                                                             "scope", "main_judgement")},
                "seed": seed, "n_items": len(primary), "n_groups": len(groups),
                "arms": {a: C.unit_of(a, root) for a in new} | {CENTRAL: C.central(root)["unit"]},
                "decision": decision, "descriptive": desc,
                "role": "the registered decision recomputed from the sealed sets; everything under descriptive is "
                        "descriptive only; validation loss is never read"}
    finally:
        if owned:
            owned.cleanup()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--evidence", action="append", required=True, help="<arm>=<secured evidence dir>")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    ev = {}
    for x in a.evidence:
        arm, _, p = x.partition("=")
        ev[arm] = Path(p).expanduser()
    doc = run(ev)
    if a.write:
        (C.RESULTS / RESULT).write_text(C.dumps(doc))
    print(json.dumps({m: {k: {x: v.get(x) for x in ("status", "delta", "p_holm", "verdict")}
                          for k, v in doc["decision"][m].items() if not k.startswith("_")}
                      for m in ("H-T", "H-N")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
