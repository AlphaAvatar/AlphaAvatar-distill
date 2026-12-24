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


def generated_tokens(gd: Path, primary: list[str]) -> dict:
    """Descriptive (registered: ``analysis.descriptive``): the static fluid core's generated tokens per turn, the mean
    over all turns and per termination kind (`single_operator_budget.analysis.terminations`' kinds). A context-limit
    hit's length is a lower bound (right-censored): its mean is reported apart, never pooled as a length."""
    from stages.teacher_parent_initialization import b_evidence as BE
    want, kinds = set(primary), {}
    f = Path(gd) / f"{BE.FLUID}.jsonl"
    for line in f.read_text(encoding="utf-8").split("\n") if f.is_file() else ():
        if not line.strip():
            continue
        r = json.loads(line)
        if str(r.get("task_id")) not in want:
            continue
        for t in r.get("turns") or []:
            kind = ("natural_termination" if t.get("natural_termination") else
                    "degeneration_stop" if t.get("degeneration_triggered") else
                    "context_limit_hit" if t.get("context_limit_reached") else "other_stop")
            kinds.setdefault(kind, []).append(int(t.get("generated_tokens") or 0))
    every = [x for v in kinds.values() for x in v]
    mean = lambda xs: round(sum(xs) / len(xs), 1) if xs else None  # noqa: E731
    return {"turns": len(every), "mean_all_turns": mean(every),
            "mean_by_kind": {k: {"turns": len(v), "mean": mean(v)} for k, v in sorted(kinds.items())},
            "note": "context_limit_hit lengths are right-censored lower bounds"}


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().split("\n") if x.strip()] if Path(p).is_file() else []


def _median(xs: list[float]):
    xs = sorted(xs)
    return None if not xs else (xs[len(xs) // 2] if len(xs) % 2 else round((xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2, 3))


def measured_cost(evidence: dict[str, Path], root: Path = REPO, run_id: str | None = None) -> dict:
    """Descriptive (registered: ``analysis.descriptive``, measured cost): per new arm, the optimizer-step seconds and
    GPU memory its trainer logged, the first steps' memory probes, its training and evaluation minutes from the pair
    driver's markers; the structures' training FLOPs per token (the central's beside them); and the session's money
    from its closeout, split per arm as each GPU's half of the pod (an arm that finished first idles its GPU until
    the pod is released: that tail is inside its half)."""
    import calendar
    import time as _t
    st = C.read_json(Path(root) / C.rel(C.STRUCTURES))
    out = {"training_flops_per_token": {a: st["arms"][a]["training_flops_per_token"]["with_attention"]
                                        for a in C.arm_names(root)}
                                       | {CENTRAL: st["central"].get("training_flops_per_token", {}).get(
                                           "with_attention")},
           "arms": {}}

    def epoch(u: str) -> float:
        return float(calendar.timegm(_t.strptime(u[:19], "%Y-%m-%dT%H:%M:%S")))
    for a, ev in evidence.items():
        unit = C.unit_of(a, root)
        rows = _jsonl(Path(ev) / unit / "train" / "train_log.jsonl")
        steps = [r for r in rows if r.get("event") == "train_step"]
        probes = [r for r in rows if r.get("event") == "memory_probe"]
        ph = [p for r in probes for p in r.get("phases") or []]
        marks = {}
        ds = Path(ev).parent.parent / "driver.status"
        for line in ds.read_text().split("\n") if ds.is_file() else ():
            if f"ARM_{a}=" in line:
                k = line.split(f"ARM_{a}=", 1)[1].split(":")[0]
                if k == "EVAL_START" and line.rstrip().endswith(":H-N"):
                    k = "EVAL_START_H-N"
                marks.setdefault(k, epoch(line.split()[0]))
        mins = lambda x, y: round((marks[y] - marks[x]) / 60.0, 1) if x in marks and y in marks else None  # noqa: E731
        out["arms"][a] = {
            "optimizer_steps_logged": len(steps), "last_step": steps[-1]["step"] if steps else None,
            "step_seconds_median": _median([float(r["seconds"]) for r in steps if r.get("seconds")]),
            "gpu_mem_gb_max": max((r.get("gpu_mem_gb") or 0 for r in steps), default=None),
            "gpu_mem_reserved_gb_max": max((r.get("gpu_mem_reserved_gb") or 0 for r in steps), default=None),
            "first_steps_probe": {"steps": [r["step"] for r in probes],
                                  "peak_allocated_gib": max((p["peak_allocated_gib"] for p in ph), default=None),
                                  "peak_reserved_gib": max((p["peak_reserved_gib"] for p in ph), default=None),
                                  "least_device_free_gib": min((p["device_free_gib"] for p in ph), default=None),
                                  "oom": any("oom" in json.dumps(p).lower() for p in ph)},
            "training_minutes": mins("TRAIN_START", "TRAINED"),
            "final_minutes": mins("TRAINED", "FINAL_DURABLE"),
            "evaluation_minutes": mins("EVAL_START", "UNIT_DONE"),
            "markers_utc": {k: _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime(v)) for k, v in sorted(marks.items(),
                                                                                                  key=lambda x: x[1])}}
    if run_id:
        o = Path(root) / C.rel(C.LOGS) / "runs" / run_id / "closeout" / "outcome.json"
        money = C.read_json(o).get("money") if o.is_file() else None
        out["session"] = {"run_id": run_id, "money": money,
                          "per_arm_half_usd": None if not money else round(float(money["all_in_usd"]) / 2, 4),
                          "rule": "each GPU bills the pod's whole time: an arm's share is half the pod's all-in"}
    return out


def run(evidence: dict[str, Path], root: Path = REPO, tmp: Path | None = None, central: dict | None = None,
        run_id: str | None = None) -> dict:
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
                    "headlines": r["headlines"], "terminations": r["terminations"],
                    "generated_tokens": generated_tokens(Path(r["generations"]), primary)}
        return {"schema": SCHEMA, "computed_utc": C.utc(),
                "registered": {k: d["analysis"][k] for k in ("comparisons", "primary", "key_secondary", "statistic",
                                                             "test", "effect_interval", "multiplicity", "decision",
                                                             "scope", "main_judgement")},
                "seed": seed, "n_items": len(primary), "n_groups": len(groups),
                "arms": {a: C.unit_of(a, root) for a in new} | {CENTRAL: C.central(root)["unit"]},
                "decision": decision, "descriptive": desc,
                "measured_cost": measured_cost(evidence, root, run_id),
                "role": "the registered decision recomputed from the sealed sets; everything under descriptive is "
                        "descriptive only; validation loss is never read"}
    finally:
        if owned:
            owned.cleanup()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--evidence", action="append", required=True, help="<arm>=<secured evidence dir>")
    ap.add_argument("--run-id", default=None, help="the training session whose closeout money is reported")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    ev = {}
    for x in a.evidence:
        arm, _, p = x.partition("=")
        ev[arm] = Path(p).expanduser()
    doc = run(ev, run_id=a.run_id)
    if a.write:
        (C.RESULTS / RESULT).write_text(C.dumps(doc))
    print(json.dumps({m: {k: {x: v.get(x) for x in ("status", "delta", "p_holm", "verdict")}
                          for k, v in doc["decision"][m].items() if not k.startswith("_")}
                      for m in ("H-T", "H-N")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
