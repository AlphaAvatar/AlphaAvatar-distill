#!/usr/bin/env python3
"""Per-item diagnostic of the real-margin arm's two seeds against D's, thinking mode (maintainer 2026-12-08; post hoc,
$0, dev box, the saved generations only).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_margin_selection/item_diagnostic.py [--write]

The four units of the two-seed comparison (`seed2_analysis.registered_units`: R1, D1, R2, D2), each read as its
registered result first (`depth_end_residual_selection.analysis.condition_check`, then `generations_problems` on the
files actually scored), are aligned item by item on the 570-item static fluid formal core in thinking mode, the
registered scorer's rows (`teacher_parent_initialization.analysis.rescore`). Per reasoning axis:

* each arm's seed-to-seed transitions -- right then wrong, wrong then right, right both times, wrong both times --
  with the axis's item count as denominator (an item is one item: its two seeds are one row, never two items);
* the change of the R - D gap from seed 20260726 to seed 20260801 split exactly into R's net change and D's:
  ``(R2 - D2) - (R1 - D1) = (R2 - R1) - (D2 - D1)``;
* every item whose result changed for an arm, by task family (the item's ``generator_id``) and by how the WRONG
  answer of that change terminated (the row's ``stop_reason``: natural termination, degeneration stop, context-limit
  hit), so a wrong answer is seen as answered-and-wrong or as a stop that left no valid answer.

Descriptive and post hoc: no test, no interval, no decision rule; it explains two registered differences, it does not
add a comparison.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_margin_selection import seed2_analysis as S2  # noqa: E402

SCHEMA = "aadistill.stage1.depth_margin_selection.item_diagnostic/v1"
RESULT = S2.RESULTS / "item_diagnostic_thinking.json"
MODE = "H-T"
UNITS = ("R1", "D1", "R2", "D2")
ARMS = {"R": ("R1", "R2"), "D": ("D1", "D2")}
FOCUS = ("task_contained_deduction", "compositional_generalization")
STOPS = {"eos": "natural_termination", "degeneration": "degeneration_stop", "context_limit": "context_limit_hit"}
CHANGES = ("right_to_wrong", "wrong_to_right")


def stop(row: dict) -> str:
    return STOPS.get(str(row.get("stop_reason")), "other_stop")


def transition(a: int, b: int) -> str:
    return {(1, 0): "right_to_wrong", (0, 1): "wrong_to_right", (1, 1): "both_right", (0, 0): "both_wrong"}[(a, b)]


def read(root: Path = REPO) -> tuple[dict, dict]:
    """``rows[unit][item]`` (thinking mode, the static core) and each unit's registration, every unit checked as its
    registered result before it is read and its scored files re-checked after."""
    from stages.depth_end_residual_selection import analysis as EA
    from stages.depth_merge import common as DC
    from stages.teacher_parent_initialization import analysis as TA
    regs = S2.registered_units(root)
    primary = set(TA.registered_items(DC.design()))
    dirs = DC.read_json(DC.DESIGN)["evaluation"]["protocol"]["modes"]
    rows, checks, bad = {}, {}, []
    for k in UNITS:
        r = regs[k]
        checks[k] = EA.condition_check(k, r["store"], r["arm"], r["seed"], r["final_sha256"], r["evidence_dir"],
                                       design=r["design"])
        bad += checks[k]["problems"]
    if bad:
        raise S2.DMSError(f"a unit read is not its registered result: {bad[:6]}")
    with tempfile.TemporaryDirectory() as tmp:
        for k in UNITS:
            r = regs[k]
            gd = Path(r["store"]) / f"{r['arm']}-s{r['seed']}" / dirs[MODE]["dir"] / "generations"
            got = TA.rescore(gd, k, Path(tmp) / k)
            rows[k] = {x["task_id"]: x for x in got["static"] if x["task_id"] in primary}
    after = [b for k in UNITS for b in EA.generations_problems(k, checks[k])]
    if after:
        raise S2.DMSError(f"the files scored are not the files checked: {after[:6]}")
    if any(set(rows[k]) != primary for k in UNITS):
        raise S2.DMSError("a unit does not cover the 570 static core items in thinking mode")
    return rows, regs


def axis_block(items: list[str], rows: dict) -> dict:
    """One axis: correct counts, the R - D gaps, each arm's transitions, the gap change split by arm, and the
    changed items by task family and by the wrong answer's termination."""
    n = len(items)
    y = {k: {i: int(bool(rows[k][i]["correct"])) for i in items} for k in UNITS}
    correct = {k: sum(y[k].values()) for k in UNITS}
    trans = {}
    for arm, (a, b) in ARMS.items():
        c = collections.Counter(transition(y[a][i], y[b][i]) for i in items)
        trans[arm] = {t: c.get(t, 0) for t in ("right_to_wrong", "wrong_to_right", "both_right", "both_wrong")}
        trans[arm]["n"] = n
        trans[arm]["net"] = trans[arm]["wrong_to_right"] - trans[arm]["right_to_wrong"]
    gap1, gap2 = correct["R1"] - correct["D1"], correct["R2"] - correct["D2"]
    within = {}
    for s, (a, b) in {"s20260726": ("R1", "D1"), "s20260801": ("R2", "D2")}.items():
        within[s] = {"R_only_right": sum(y[a][i] and not y[b][i] for i in items),
                     "D_only_right": sum(y[b][i] and not y[a][i] for i in items),
                     "both_right": sum(y[a][i] and y[b][i] for i in items),
                     "both_wrong": sum(not y[a][i] and not y[b][i] for i in items), "n": n}
    fam = collections.defaultdict(lambda: {"n": 0, **{f"{arm}_{c}": 0 for arm in ARMS for c in CHANGES},
                                           **{k: 0 for k in UNITS}})
    term = {f"{arm}_{c}": collections.Counter() for arm in ARMS for c in CHANGES}
    cross = {f"{arm}_{c}": collections.defaultdict(collections.Counter) for arm in ARMS for c in CHANGES}
    right_side = {f"{arm}_{c}": collections.Counter() for arm in ARMS for c in CHANGES}
    for i in items:
        g = rows["R1"][i]["generator_id"]
        fam[g]["n"] += 1
        for k in UNITS:
            fam[g][k] += y[k][i]
        for arm, (a, b) in ARMS.items():
            t = transition(y[a][i], y[b][i])
            if t not in CHANGES:
                continue
            wrong, right = (b, a) if t == "right_to_wrong" else (a, b)
            key = f"{arm}_{t}"
            fam[g][key] += 1
            term[key][stop(rows[wrong][i])] += 1
            cross[key][g][stop(rows[wrong][i])] += 1
            right_side[key][stop(rows[right][i])] += 1
    by_trans = {arm: collections.defaultdict(lambda: {"s20260726": collections.Counter(),
                                                      "s20260801": collections.Counter()}) for arm in ARMS}
    for i in items:
        for arm, (a, b) in ARMS.items():
            t = by_trans[arm][transition(y[a][i], y[b][i])]
            t["s20260726"][stop(rows[a][i])] += 1
            t["s20260801"][stop(rows[b][i])] += 1
    for g in fam.values():
        g["R_net"] = g["R_wrong_to_right"] - g["R_right_to_wrong"]
        g["D_net"] = g["D_wrong_to_right"] - g["D_right_to_wrong"]
        g["gap_change"] = g["R_net"] - g["D_net"]
    return {"n": n, "correct": correct,
            "gap": {"s20260726": gap1, "s20260801": gap2, "change": gap2 - gap1,
                    "from_R": trans["R"]["net"], "from_D": -trans["D"]["net"],
                    "identity": "(R2 - D2) - (R1 - D1) = (R2 - R1) - (D2 - D1)"},
            "transitions": trans, "within_seed": within,
            "by_family": dict(sorted(fam.items())),
            "wrong_answer_termination": {k: dict(v) for k, v in term.items()},
            "right_answer_termination": {k: dict(v) for k, v in right_side.items()},
            "terminations_by_transition": {arm: {t: {s: dict(c) for s, c in v.items()} for t, v in sorted(d.items())}
                                           for arm, d in by_trans.items()},
            "family_by_wrong_termination": {k: {g: dict(c) for g, c in sorted(v.items())} for k, v in cross.items()}}


def run(root: Path = REPO) -> dict:
    rows, regs = read(root)
    by_axis = collections.defaultdict(list)
    for i, x in rows["R1"].items():
        by_axis[x["axis"]].append(i)
    axes = {a: axis_block(sorted(v), rows) for a, v in sorted(by_axis.items())}
    total = axis_block(sorted(rows["R1"]), rows)
    return {"schema": SCHEMA, "post_hoc": True, "mode": MODE, "n_items": len(rows["R1"]),
            "units": {k: {"arm": regs[k]["arm"], "seed": regs[k]["seed"], "final_sha256": regs[k]["final_sha256"],
                          "training_run": regs[k]["training_run"], "store": str(regs[k]["store"])} for k in UNITS},
            "focus": list(FOCUS), "axes": axes, "static_core": total,
            "terms": {"transition": "an arm's result on one item at seed 20260726, then at seed 20260801",
                      "denominator": "the axis's items; each item counted once (its two seeds are one row)",
                      "termination": "the WRONG answer's stop_reason in a changed item: natural_termination (EOS: "
                                     "answered, wrong), degeneration_stop (the engine's repetition check), "
                                     "context_limit_hit (right-censored; no valid final answer)",
                      "task_family": "the item's generator_id"},
            "descriptive": "post hoc, no test, no interval, no decision rule (maintainer 2026-12-08)",
            "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    doc = run()
    for ax in FOCUS:
        b = doc["axes"][ax]
        print(ax, json.dumps({k: b[k] for k in ("n", "correct", "gap", "transitions")}))
    if a.write:
        RESULT.write_text(json.dumps(doc, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
