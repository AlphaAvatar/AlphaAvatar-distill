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
    over all turns and per termination kind (`single_operator_budget.analysis.terminations`' kinds).
    ``mean_all_turns`` counts the tokens each turn actually generated over EVERY turn, context-limit hits included;
    each ``mean_by_kind`` entry counts only that kind's turns (natural terminations: the natural-termination subset).
    A context-limit hit's untruncated natural length is unknown (right-censored): nothing here estimates it. Each
    model's natural-termination subset is a different set of items, so these conditional means are not a same-item
    comparison of natural lengths. (Docstring corrected 2026-12-24 after review of 1dbbd2f7: it said a context-limit
    hit was "never pooled as a length", but ``mean_all_turns`` has always included it; the computation is unchanged.)"""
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


FULLSET = "faa_fullset.json"


def eval_items() -> dict:
    """Every item of the units ``full_set`` reads, by id (for ``tools`` and ``pair_id``)."""
    from shared import eval_sets as ES
    from stages.reasoning_inheritance import analysis as RA
    out = {u: {r["id"]: r for r in ES.items("eval-set-1", RA.CAP, u)} for u in (*RA.CAP_UNITS, "eval_behavior_v0")}
    out["legacy_150"] = {r["id"]: r for r in ES.items("eval-set-1", "stage3_legacy_150", "items")}
    return out


def full_set(gd: Path, tmp: Path, items: dict) -> dict:
    """Descriptive, post hoc, $0 (nothing generated): every eval-set-1 unit of one sealed set, correct AND usable side
    by side over each unit's formal items. Correct is the registered scorer's (v2) rows; usable is the five-component
    `aadistill.evaluation.usable_rollout` on every stored reply (``tools_offered`` from the item, ``think_state`` from
    the record) -- for the stage3_capability units a post hoc reading, since their registered scorer reports
    protocol_valid only. Static fluid and episodes come from the same rescore the decision reads; episodes report
    success and all-turns-usable; paired units report pairs correct, pairs both-usable and rows usable;
    instruction / short_realtime have no registered correctness (format_ok in its place); knowledge (closed-book) is
    outside the formal core; legacy_150 is in-sample. No pooled score."""
    import collections
    from stages.reasoning_inheritance import analysis as RA
    from stages.teacher_parent_initialization import analysis as TA
    label = label_of(gd)
    r = TA.rescore(gd, label, tmp / "fluid")
    rep, rows = RA.unit_rows(gd, label, tmp / "units")

    def cu(xs: list[dict]) -> dict:
        return {"n": len(xs), "correct": sum(bool(x["correct"]) for x in xs),
                "usable": sum(bool(x.get("usable")) for x in xs)}
    st, ep = r["static"], r["interactive"]
    fl = rep["units"]["fluid_reasoning_720/dev_v1"]
    out = {"label": label, "generations": str(gd),
           "fluid_formal_core": {"n": fl["n_items"], "correct": fl["correct"]},
           "fluid_all_registered_items": {"n": fl["all_registered_items"]["n_items"],
                                          "correct": fl["all_registered_items"]["correct"]},
           "fluid_static": cu(st),
           "by_axis": {ax: cu([x for x in st if x["axis"] == ax]) for ax in RA.STATIC_AXES},
           "interactive_episodes": {"n": len(ep), "success": sum(bool(x["correct"]) for x in ep),
                                    "all_turns_usable": sum(bool(x.get("all_turns_usable")) for x in ep)},
           "units": {}}
    if out["fluid_static"]["n"] + len(ep) != fl["n_items"] or \
            out["fluid_static"]["correct"] + out["interactive_episodes"]["success"] != fl["correct"]:
        raise AnalysisError(f"{gd}: the rescored fluid core does not reproduce the formal report")
    for u in RA.CAP_UNITS:
        unit = f"{RA.CAP}__{u}"
        rr = {i: x for i, x in rows[unit].items() if x.get("formal")}
        us = RA.usable_of(gd, unit, items[u])
        info = rep["units"][f"{RA.CAP}/{u}"]
        e = {"in_formal_core": info["in_formal_core"], "n": len(rr),
             "correct": sum(bool(x["correct"]) for x in rr.values()), "usable": sum(bool(us.get(i)) for i in rr),
             "headline": info["headline"], "headline_value": info["headline_value"]}
        if u.endswith("_paired"):
            pairs = collections.defaultdict(list)
            for i in rr:
                pairs[items[u][i]["pair_id"]].append((bool(rr[i]["correct"]), bool(us.get(i))))
            e |= {"pairs": len(pairs), "pairs_correct": sum(all(c for c, _ in v) for v in pairs.values()),
                  "pairs_both_usable": sum(all(x for _, x in v) for v in pairs.values())}
            if round(info["headline_value"] * e["pairs"]) != e["pairs_correct"]:
                raise AnalysisError(f"{gd}: {u} pairs correct {e['pairs_correct']} is not the report's headline")
        out["units"][u] = e
    unit = f"{RA.CAP}__eval_behavior_v0"
    beh = {i: x for i, x in rows[unit].items() if x.get("formal")}
    us = RA.usable_of(gd, unit, items["eval_behavior_v0"])
    bm = rep["units"][f"{RA.CAP}/eval_behavior_v0"]["metrics"]
    for g in ("tool_calling", "instruction", "short_realtime"):
        ids = [i for i, x in beh.items() if x.get("group") == g]
        e = {"n": len(ids), "usable": sum(bool(us.get(i)) for i in ids),
             "format_ok": sum(bool(beh[i].get("format_ok")) for i in ids)}
        if g == "tool_calling":
            e["tool_call_exact"] = round(bm["by_group"]["tool_calling"]["tool_call_exact_match"] * len(ids))
        out["units"][g] = e
    out["units"]["protocol_integrity"] = {"n": len(beh), "terminated": sum(bool(x.get("terminated")) for x in beh.values()),
                                          "usable": sum(bool(us.get(i)) for i in beh)}
    lg = {i: x for i, x in rows["stage3_legacy_150__items"].items() if x.get("formal")}
    lus = RA.usable_of(gd, "stage3_legacy_150__items", items["legacy_150"])
    out["units"]["legacy_150"] = {"n": len(lg), "correct": sum(bool(x["correct"]) for x in lg.values()),
                                  "usable": sum(bool(lus.get(i)) for i in lg), "role": "in-sample regression"}
    return out


def _protocol_digest(gd: Path) -> str:
    doc = C.read_json(Path(gd).parent / "completion.json")
    if not doc.get("complete"):
        raise AnalysisError(f"{gd}: its completion record is not complete")
    return doc["protocol_digest"]


def full_sets(evidence: dict[str, Path], root: Path = REPO, central: dict | None = None,
              teacher: Path | None = None) -> dict:
    """``full_set`` for the three arms in both modes; with ``teacher`` (the root of a teacher evaluation holding one
    directory per mode, e.g. SOB1 phase 1's), the teacher beside them as the reference for the remaining gap
    (design.json :: evaluation.per_arm_report), refused unless its sets are complete under the arms' protocol."""
    cset = central if central is not None else central_sets(root)
    items = eval_items()
    res = {}
    with tempfile.TemporaryDirectory(prefix="faa_fullset_") as t:
        for mode, sub in mode_dirs(root).items():
            dirs = {a: cset[mode] if a == CENTRAL else find_set(evidence[a], C.unit_of(a, root), sub)
                    for a in [*C.arm_names(root), CENTRAL]}
            if teacher is not None:
                dirs["teacher"] = Path(teacher) / sub / "generations"
            digests = {a: _protocol_digest(gd) for a, gd in dirs.items()}
            if len(set(digests.values())) != 1:
                raise AnalysisError(f"{mode}: the sets were generated under different protocols: {digests}")
            for a, gd in dirs.items():
                res.setdefault(mode, {})[a] = full_set(gd, Path(t) / f"{a}_{mode}", items)
                res[mode][a]["protocol_digest"] = digests[a]
    return {"schema": SCHEMA.replace("/v1", "_fullset/v1"), "computed_utc": C.utc(),
            "role": "descriptive, post hoc, beside the registered analysis (faa_analysis.json), never inside it: "
                    "correct and usable for every eval-set-1 unit over its formal items; no pooled score",
            "teacher": None if teacher is None else {"evaluation": str(teacher),
                                                     "role": "reference for the remaining gap, never a comparison arm"},
            "sets": res}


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
    ap.add_argument("--full-set", action="store_true", help=f"only the descriptive full-set table ({FULLSET})")
    ap.add_argument("--teacher", default=None, help="with --full-set: a teacher evaluation root (one dir per mode)")
    a = ap.parse_args(argv)
    ev = {}
    for x in a.evidence:
        arm, _, p = x.partition("=")
        ev[arm] = Path(p).expanduser()
    if a.full_set:
        doc = full_sets(ev, teacher=Path(a.teacher).expanduser() if a.teacher else None)
        if a.write:
            (C.RESULTS / FULLSET).write_text(C.dumps(doc))
        print(json.dumps({m: {k: {u: v["units"][u] for u in ("gsm8k", "legacy_150")} for k, v in s.items()}
                          for m, s in doc["sets"].items()}, indent=1))
        return 0
    doc = run(ev, run_id=a.run_id)
    if a.write:
        (C.RESULTS / RESULT).write_text(C.dumps(doc))
    print(json.dumps({m: {k: {x: v.get(x) for x in ("status", "delta", "p_holm", "verdict")}
                          for k, v in doc["decision"][m].items() if not k.startswith("_")}
                      for m in ("H-T", "H-N")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
