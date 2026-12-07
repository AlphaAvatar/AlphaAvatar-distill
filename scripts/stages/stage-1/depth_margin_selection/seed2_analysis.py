#!/usr/bin/env python3
"""The real-margin arm's two training seeds against D's same seeds (maintainer 2026-12-07; $0, dev box).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_margin_selection/seed2_analysis.py control [--write]
    ... seed2_analysis.py compare --r2 <the second seed's secured store/out> [--write]

**The control (``control``).** D's seed-20260801 unit is SOB1's (``training_design_s20260801.json :: control``),
reused and never retrained or re-evaluated. Before it is read it is verified (`control_check`): its final is the one
DMR1's design registers and its completion record the registered bytes; its recipe is SOB1's depth unit of that seed
and the real-margin second seed's unit differs from it only in the declared fields; its evaluation protocol is the
one the second seed's plan binds; both modes' sets are complete and bound to that final; the committed evidence is
byte-identical to the secured store read; every generation file the scoring reads is the one the check hashed.

**The comparison (``compare``).** Four units, each read as its registered result (`condition_check`): R and D at
seed 20260726 (R's first seed's session, D's SOB1 session), R and D at seed 20260801 (R's second seed's session, D's
SOB1 session). On the 570-item static fluid formal core, in both modes:

* per seed: R - D, the paired per-item difference and its percentile 95% group-bootstrap interval
  (`single_operator_budget.analysis._paired`, as every one-seed comparison of this experiment);
* both seeds: R - D pooled over the two seeds by independence group (TPI1's `pooled_group_differences`: each
  group's difference summed over its items AND both seeds, its weight seeds x items), the group bootstrap resampling
  whole groups -- an item's two seeds stay paired and move together, never counted as independent items;
* seed to seed: R s20260801 - R s20260726 and D s20260801 - D s20260726, each item paired with itself (what one more
  training seed moves, item sampling only).

Descriptive throughout: no test, no winner, no promotion threshold, no third seed, no multiplicity correction. Beside
them, from each set's committed formal report: the fluid axes, the other capability units and the behaviour unit's
termination; from the scored generations: the static core's terminations; from each training log: the final
validation KD / CE.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_margin_selection.common import ARM_REAL, CONTROL, DMSError, LOGS, rel, sha256_file  # noqa: E402

SCHEMA = "aadistill.stage1.depth_margin_selection.two_seeds/v1"
DESIGN = REPO / "configs/stages/stage-1/depth_margin_selection/training_design_s20260801.json"
MODES = ("H-T", "H-N")
S1, S2 = 20260726, 20260801
SEED2_KIND = "dms_train_real_s20260801"
RESULTS = LOGS / "results"
CONTROL_RECORD = RESULTS / "control_depth_only_s20260801.json"
RESULT = RESULTS / "comparisons_two_seeds.json"
#: the committed evidence files a read directory must equal, byte for byte (each unit's)
BOUND_FILES = ("final.json", "evaluation_thinking/formal_report.json", "evaluation_thinking/completion.json",
               "evaluation_non_thinking/formal_report.json", "evaluation_non_thinking/completion.json")
DIRS = {"H-T": "evaluation_thinking", "H-N": "evaluation_non_thinking"}
#: the static fluid core's axes and the other units, as each set's formal report names them
AXES = ("task_contained_deduction", "compositional_generalization", "inductive_rule_discovery", "abstract_analogical")
UNITS = {"fluid720": "fluid_reasoning_720/dev_v1", "math_verified": "stage3_capability_846/math_verified",
         "gsm8k": "stage3_capability_846/gsm8k", "multihop": "stage3_capability_846/multihop",
         "rag": "stage3_capability_846/rag", "answerability_paired": "stage3_capability_846/answerability_paired",
         "safety_paired": "stage3_capability_846/safety_paired", "knowledge": "stage3_capability_846/knowledge",
         "legacy_150": "stage3_legacy_150/items"}
BEHAVIOUR = "stage3_capability_846/eval_behavior_v0"


def design() -> dict:
    return json.loads(DESIGN.read_text())


def _expand(p: str | Path) -> Path:
    return Path(str(p)).expanduser()


# ---- the units, as registered ------------------------------------------------------------------------------------

def r2_registration(root: Path = REPO) -> dict:
    """The second seed's own completed training: the one committed run of its kind whose evidence holds the unit's
    final. Refused when none or more than one distinct final exists."""
    unit = f"{ARM_REAL}-s{S2}"
    hits: dict[str, list[Path]] = {}
    for run in sorted((Path(root) / LOGS.relative_to(REPO) / "runs").glob(f"{SEED2_KIND}_*")):
        fp = run / "evidence" / unit / "final.json"
        if fp.is_file():
            sha = (json.loads(fp.read_text()).get("files_sha256") or {}).get("model.safetensors")
            if sha:
                hits.setdefault(sha, []).append(run)
    if len(hits) != 1:
        raise DMSError(f"the second seed needs exactly one completed final among its committed runs, found {len(hits)}")
    sha, runs = next(iter(hits.items()))
    return {"final_sha256": sha, "evidence_dir": runs[-1] / "evidence" / unit, "training_run": runs[-1].name}


def registered_units(root: Path = REPO, *, with_r2: bool = True) -> dict:
    """label -> the unit's arm, seed, registered final, committed evidence directory, the design it trained under
    and where its secured store is: R1 (this arm's first seed), D1 and D2 (SOB1's two depth units), R2 (the second
    seed's own completed training)."""
    d = design()
    fs, c = d["first_seed"], d["control"]
    dmr1 = json.loads((REPO / "configs/stages/stage-1/depth_merge/design.json").read_text())["baseline"]
    cs = dmr1["control_sessions"]
    out = {"R1": {"arm": ARM_REAL, "seed": S1, "final_sha256": fs["final_sha256"], "evidence_dir": REPO / fs["evidence_dir"],
                  "training_run": fs["run"], "design": None, "store": _expand(fs["secured_evidence"])},
           "D1": {"arm": CONTROL, "seed": S1, "final_sha256": cs["finals_sha256"][f"{CONTROL}-s{S1}"],
                  "evidence_dir": REPO / c["evidence_dir"].replace(f"-s{S2}", f"-s{S1}"), "training_run": c["session"],
                  "design": None, "store": _expand(c["secured_evidence"])},
           "D2": {"arm": CONTROL, "seed": S2, "final_sha256": c["final_sha256"], "evidence_dir": REPO / c["evidence_dir"],
                  "training_run": c["session"], "design": None, "store": _expand(c["secured_evidence"])}}
    if out["D2"]["final_sha256"] != cs["finals_sha256"][f"{CONTROL}-s{S2}"]:
        raise DMSError("the seed-2 design's control final is not the one DMR1's design registers")
    if with_r2:
        r = r2_registration(root)
        out["R2"] = {"arm": ARM_REAL, "seed": S2, "final_sha256": r["final_sha256"], "evidence_dir": r["evidence_dir"],
                     "training_run": r["training_run"], "design": str(DESIGN.relative_to(REPO)),
                     "store": _expand(f"~/aad-artifacts/stage1_depth_margin_selection/{r['training_run']}/store/out")}
    return out


# ---- the control: D's seed-20260801 unit, verified before it is read -----------------------------------------------

def recipe_problems(root: Path = REPO) -> list[str]:
    """Why D's seed-20260801 unit is not the recipe the second seed trains under (empty when it is): its committed
    train config is SOB1's depth unit of that seed (the plan the design pins, by sha256), its completion record that
    config's full 9,701 steps, and the second seed's unit differs from it only in the declared fields."""
    from aadistill.infrastructure.manifest import sha256_json
    from stages.depth_merge import plan as PL
    from stages.teacher_parent_initialization.plan import differences
    d = design()
    c = d["control"]
    bad = []
    tp = Path(root) / c["training_plan"]["path"]
    if sha256_file(tp) != c["training_plan"]["sha256"]:
        return [f"{c['training_plan']['path']} is not the SOB1 depth plan the design pins"]
    sob1 = {u["unit"]: u for u in json.loads(tp.read_text())["units"]}[c["unit"]]
    ev = Path(root) / c["evidence_dir"]
    cfg = json.loads((ev / "train/config.json").read_text())
    if sha256_json(cfg) != sha256_json(sob1["config"]):
        bad.append(f"{c['unit']}: its committed train config is not SOB1's plan unit")
    comp = json.loads((ev / "train/run_completion.json").read_text())
    steps = int(sob1["config"]["schedule"]["total_steps"])
    if comp.get("config_sha256") != sha256_json(sob1["config"]):
        bad.append(f"{c['unit']}: its training completion record was written for another config")
    if (comp.get("final_step"), comp.get("completed_all_steps")) != (steps, True):
        bad.append(f"{c['unit']}: its training stopped at {comp.get('final_step')} of {steps}")
    plan = json.loads((REPO / d["training"]["plan"]).read_text())
    mine = next(u for u in plan["units"] if int(u["seed"]) == S2)
    diff = differences(sob1["config"], mine["config"])
    out = PL.outside(diff, PL.allowed_fields(d, ARM_REAL))
    if out:
        bad.append(f"the second seed's unit differs from D's seed-{S2} unit outside the declared fields: {out}")
    if int(cfg.get("seed", -1)) != S2 or int(mine["config"]["seed"]) != S2:
        bad.append("the seeds differ")
    for k in ("evaluations", "effective_schedule", "data"):
        if sob1.get(k) != mine.get(k):
            bad.append(f"the second seed's unit {k} is not D's seed-{S2} unit's")
    return bad


def protocol_problems(root: Path = REPO) -> list[str]:
    """Why D's seed-20260801 sets were not scored under the protocol the second seed's plan binds (empty when they
    were): SOB1's plan's evaluation protocol is the second seed's plan's, and each mode's committed formal report
    names the same evaluation set identity as the first seed's of this arm."""
    d = design()
    bad = []
    sob1 = json.loads((Path(root) / d["control"]["training_plan"]["path"]).read_text())
    plan = json.loads((REPO / d["training"]["plan"]).read_text())
    if sob1.get("evaluation_protocol") != plan.get("evaluation_protocol"):
        bad.append("SOB1's evaluation protocol is not the one the second seed's plan binds")
    ev, r1 = Path(root) / d["control"]["evidence_dir"], REPO / d["first_seed"]["evidence_dir"]
    for m, sub in DIRS.items():
        a, b = (json.loads((x / sub / "formal_report.json").read_text()) for x in (ev, r1))
        for k in ("eval_set_id", "eval_set_identity"):
            if a.get(k) != b.get(k):
                bad.append(f"{m}: D's set names {k} {str(a.get(k))[:40]!r}, this arm's {str(b.get(k))[:40]!r}")
    return bad


def completion_problems(root: Path = REPO) -> list[str]:
    """Why D's session completion is not the registered record (empty when it is): its bytes are the ones DMR1's
    design registers, COMPLETE, and it names this unit's final."""
    c = design()["control"]
    p = Path(root) / c["completion"]["path"]
    if not p.is_file() or sha256_file(p) != c["completion"]["sha256"]:
        return [f"{c['completion']['path']} is not the registered completion record"]
    doc = json.loads(p.read_text())
    bad = [] if doc.get("status") == "COMPLETE" else [f"the completion record is {doc.get('status')!r}"]
    fin = ((doc.get("session") or {}).get("finals") or {}).get(c["unit"]) or {}
    if fin.get("model_safetensors_sha256") != c["final_sha256"] or fin.get("problems"):
        bad.append(f"the completion record does not show {c['unit']}'s registered final complete")
    return bad


def control_check(store: Path | None = None, root: Path = REPO) -> dict:
    """D's seed-20260801 unit verified as the second seed's same-seed control (module docstring); nothing is
    retrained, regenerated or rescored by the check itself."""
    from stages.depth_end_residual_selection import analysis as EA
    reg = registered_units(root, with_r2=False)["D2"]
    store = Path(store or reg["store"])
    rec = EA.condition_check("D2", store, CONTROL, S2, reg["final_sha256"], reg["evidence_dir"])
    bad = list(rec["problems"]) + recipe_problems(root) + protocol_problems(root) + completion_problems(root)
    final = json.loads((reg["evidence_dir"] / "final.json").read_text())
    return {"schema": SCHEMA.replace("two_seeds", "control_check"), "unit": f"{CONTROL}-s{S2}",
            "session": reg["training_run"], "store": str(store), "evidence_dir": rel(reg["evidence_dir"]),
            "final": {"sha256": reg["final_sha256"], "verified": final.get("verified"),
                      "handoff_verified": (final.get("handoff") or {}).get("verified"), "relay_prefix": final.get("prefix"),
                      "weights": design()["control"]["weights"]},
            "checks": {"final_and_sets": rec["problems"], "recipe": recipe_problems(root),
                       "protocol": protocol_problems(root), "completion": completion_problems(root)},
            "generations_sha256": {m: v["generations_sha256"] for m, v in rec["modes"].items()},
            "problems": bad, "status": "VERIFIED" if not bad else "REFUSED",
            "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "rule": "reused as it is: never retrained, re-evaluated or regenerated"}


# ---- the comparison ---------------------------------------------------------------------------------------------

def compare(y: dict[str, dict[str, dict]], groups: dict[str, list[str]]) -> dict:
    """``y[label][mode] = {item: 0/1}`` for R1, D1, R2, D2 -> per mode: each unit's accuracy, R - D per seed, R - D
    over both seeds (pooled by group, each item's seeds together) and the seed-to-seed differences. A row is computed
    only when every unit it names covers every registered item."""
    from stages.single_operator_budget import analysis as SA
    items = [i for v in groups.values() for i in v]
    pct = lambda x: round(100 * x, 2)                                                         # noqa: E731

    def row(r: dict) -> dict:
        return {"estimate_pp": pct(r["delta"]), "ci95_pp": [pct(v) for v in r["effect_interval"]["ci95_percentile"]],
                "n_paired_records": r["n_paired_records"]}
    out = {}
    for m in MODES:
        ym = {k: (y.get(k) or {}).get(m) for k in ("R1", "D1", "R2", "D2")}
        cov = {k: v is not None and all(i in v for i in items) for k, v in ym.items()}
        res: dict = {"covered": cov,
                     "accuracy_pct": {k: (pct(sum(int(v[i]) for i in items) / len(items)) if cov[k] else None)
                                      for k, v in ym.items()},
                     "correct": {k: (sum(int(v[i]) for i in items) if cov[k] else None) for k, v in ym.items()}}
        for name, a, b, seeds in (("R-D seed 20260726", "R1", "D1", [S1]), ("R-D seed 20260801", "R2", "D2", [S2])):
            res[name] = (row(SA._paired({seeds[0]: ym[a]}, {seeds[0]: ym[b]}, groups, seeds)) if cov[a] and cov[b]
                         else {"status": "not_computed", "why": f"{a} or {b} does not cover the {len(items)} items"})
        if all(cov.values()):
            r = SA._paired({S1: ym["R1"], S2: ym["R2"]}, {S1: ym["D1"], S2: ym["D2"]}, groups, [S1, S2])
            res["R-D two seeds"] = {**row(r), "accuracy_pct": {"R": pct(r["accuracy"][0]), "D": pct(r["accuracy"][1])},
                                    "pairing": "each independence group's difference summed over its items and both "
                                               "seeds; the bootstrap resamples whole groups, so an item's two seeds "
                                               "move together"}
            per = [res["R-D seed 20260726"]["estimate_pp"], res["R-D seed 20260801"]["estimate_pp"]]
            res["R-D two seeds"]["seeds_agree_in_sign"] = len({(x > 0) - (x < 0) for x in per}) == 1
        else:
            res["R-D two seeds"] = {"status": "not_computed", "why": "a unit does not cover every item"}
        for name, a, b in (("R seed 20260801 - R seed 20260726", "R2", "R1"),
                           ("D seed 20260801 - D seed 20260726", "D2", "D1")):
            res[name] = (row(SA._paired({0: ym[a]}, {0: ym[b]}, groups, [0])) if cov[a] and cov[b]
                         else {"status": "not_computed"})
        out[m] = res
    return out


def formal_rows(evidence_dir: Path) -> dict:
    """From one unit's committed formal reports, both modes: the static fluid axes (correct of n), the other units'
    headline values and the behaviour unit's natural terminations (of its 65-prompt formal core)."""
    out = {}
    for m, sub in DIRS.items():
        r = json.loads((Path(evidence_dir) / sub / "formal_report.json").read_text())
        axes = {}
        for a in AXES + ("interactive_adaptation",):
            u = next(iter(r["capabilities"][f"fluid.{a}"]["units"].values()))
            axes[a] = {"correct": int(u["correct"]), "n": int(u["n"])}
        units = {}
        for k, name in UNITS.items():
            u = r["units"][name]
            units[k] = {"value": u.get("headline_value", u.get("rate")), "n": u.get("n"),
                        "headline": u.get("headline") or "rate"}
        b = r["units"][BEHAVIOUR]["metrics"]["overall"]
        out[m] = {"axes": axes, "units": units,
                  "behaviour": {"terminated": round(float(b["terminated"]) * int(b["n"])), "n": int(b["n"]),
                                "rate": float(b["terminated"]),
                                "subset": "eval_behavior_v0's formal core (no xLAM prompts)"}}
    return out


def final_validation(evidence_dir: Path) -> dict:
    """The training log's last validation reading (KD, CE) and its step-0 one."""
    rows = [json.loads(x) for x in (Path(evidence_dir) / "train/train_log.jsonl").read_text().splitlines() if x.strip()]
    ev = [r for r in rows if r.get("event") == "eval_result" and r.get("val_set") == "val"]
    if not ev:
        return {"status": "not_available"}
    first, last = ev[0], ev[-1]
    return {"step0": {"val_kd": first["val_kd"], "val_ce": first["val_ce"], "step": first["step"]},
            "final": {"val_kd": last["val_kd"], "val_ce": last["val_ce"], "step": last["step"]}}


def run(stores: dict[str, Path] | None = None, root: Path = REPO) -> dict:
    """The comparison from the four units' secured stores (``stores[label]``; the registered ones by default). Every
    unit read must be its registered result (`condition_check`), D2 the verified control (`control_check`), and every
    generation file scored the one the check hashed."""
    from stages.depth_end_residual_selection import analysis as EA
    from stages.depth_merge import analysis as DA
    from stages.depth_merge import common as DC
    from stages.teacher_parent_initialization import analysis as TA
    regs = registered_units(root)
    stores = {k: Path(v) for k, v in {**{k: r["store"] for k, r in regs.items()}, **(stores or {})}.items()}
    ctl = control_check(stores["D2"], root)
    if ctl["problems"]:
        raise DMSError(f"D's seed-{S2} unit is not the verified control: {ctl['problems'][:4]}")
    primary = TA.registered_items(DC.design())
    groups = TA.independence_groups(primary, DC.design())
    checks, bad = {}, []
    for k, r in regs.items():
        checks[k] = EA.condition_check(k, stores[k], r["arm"], r["seed"], r["final_sha256"], r["evidence_dir"],
                                       design=r["design"])
        bad += checks[k]["problems"]
    if bad:
        raise DMSError(f"a unit read is not its registered result: {bad[:6]}")
    y, digests, terms = {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for k, r in regs.items():
            yk, dk, tk = DA.read_arm(stores[k], r["arm"], [r["seed"]], primary, Path(tmp) / k)
            digests.update(dk)
            terms.update(tk)
            for m in MODES:
                if r["seed"] in (yk.get(m) or {}):
                    y.setdefault(k, {})[m] = yk[m][r["seed"]]
    after = [b for k in regs for b in EA.generations_problems(k, checks[k])]
    if after:
        raise DMSError(f"the files scored are not the files checked: {after[:6]}")
    return {"schema": SCHEMA, "arm": ARM_REAL, "control": CONTROL, "seeds": [S1, S2],
            "units": {k: {"arm": r["arm"], "seed": r["seed"], "final_sha256": r["final_sha256"],
                          "training_run": r["training_run"], "evidence_dir": rel(r["evidence_dir"]),
                          "store": str(stores[k])} for k, r in regs.items()},
            "control_check": {"status": ctl["status"], "record": rel(CONTROL_RECORD)},
            "n_items": len(primary), "n_groups": len(groups), "modes": compare(y, groups),
            "formal": {k: formal_rows(r["evidence_dir"]) for k, r in regs.items()},
            "validation": {k: final_validation(r["evidence_dir"]) for k, r in regs.items()},
            "scored_digests": digests, "terminations": terms,
            "no_decision_rule": "descriptive: no test, winner, promotion threshold or third seed; no multiplicity "
                                "correction",
            "exposure": "eval-set-1 is development-exposed: nothing here is a never-seen blind result",
            "measures": "per seed: item and group sampling with each checkpoint fixed; two seeds: the same, over two "
                        "training seeds per arm (two seeds show, not measure, training randomness)",
            "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("control")
    c.add_argument("--store", default=None)
    c.add_argument("--write", action="store_true")
    k = sub.add_parser("compare")
    k.add_argument("--r2", default=None, help="the second seed's secured store/out (default: its registered one)")
    k.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "control":
        doc = control_check(Path(a.store) if a.store else None)
        print(json.dumps({x: doc[x] for x in ("unit", "status", "problems", "final")}, indent=1))
        if a.write:
            RESULTS.mkdir(parents=True, exist_ok=True)
            CONTROL_RECORD.write_text(json.dumps(doc, indent=1) + "\n")
        return 0 if doc["status"] == "VERIFIED" else 1
    doc = run({"R2": Path(a.r2)} if a.r2 else None)
    print(json.dumps(doc["modes"], indent=1))
    if a.write:
        RESULT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
