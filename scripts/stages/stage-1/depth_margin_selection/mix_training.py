#!/usr/bin/env python3
"""v1.1-mix's single-seed recovery against R's same-seed unit (maintainer 2026-12-09; $0, dev box).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_margin_selection/mix_training.py preflight [--write]
    ... mix_training.py compare [--mix <v1.1-mix's secured store/out>] [--write]

**Preflight (before the launch).** Three checks, recorded in ``results/mix_training_preflight.json``:

* the init: v1.1-mix's committed init record is a legal training input (`mix.record_problems`: COMPLETE, from R's
  untrained init under the mix design's bytes, its mapping re-derived from its choices, durable on the relay with a
  verified hand-off) and its selection run's evidence still completes (`mix_driver.completion_problems`);
* the plan: the committed v1.1-mix plan is the derivation's (`depth_merge.plan`), and against R's seed-20260726 unit
  (R's committed plan, the one the depth baseline record binds) it differs ONLY in the initialization, the arm and unit
  names, the run name and the paths -- every other field of the unit, its config and the plan is compared
  (`plan_problems`);
* the control: R's seed-20260726 unit, reused and never retrained or re-evaluated, is verified (`control_check`):
  the final the baseline record names, its session's committed evidence byte-identical to the secured store read,
  both modes' sets complete and bound to that final, its train config the plan's unit and trained all 9,701 steps,
  its evaluation protocol the one v1.1-mix's plan binds.

**Comparison (``compare``).** v1.1-mix's unit (its one committed completed training) and R's, each read as its
registered result (`depth_end_residual_selection.analysis.condition_check`; the files scored re-checked after), on
the 570-item static fluid formal core, both modes: each unit's accuracy and v1.1-mix - R, the paired per-item
difference with its percentile 95% group-bootstrap interval (`single_operator_budget.analysis._paired`). Beside it:
J(R) and J(v1.1-mix) on the selection's calibration pairs (``results/mix_selection.json``); each training log's
validation curve (KD, CE at every evaluation) and its final reading; each mode's capability units and the behaviour
unit's terminations (committed formal reports); the static core's and the whole set's terminations and context-limit
hits; every item's change between the two units by reasoning axis and task family, with the wrong answer's
termination. Descriptive: no test, winner, promotion threshold, second seed or baseline replacement.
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

from stages.depth_margin_selection.common import ARM_REAL, DMSError, LOGS, rel, sha256_file  # noqa: E402

SCHEMA = "aadistill.stage1.depth_margin_selection.mix_training/v1"
DESIGN = REPO / "configs/stages/stage-1/depth_margin_selection/training_design_mix.json"
ARM = "depth_margin_mix"
SEED = 20260726
KIND = "dms_train_mix"
UNIT, R_UNIT = f"{ARM}-s{SEED}", f"{ARM_REAL}-s{SEED}"
MODES = ("H-T", "H-N")
RESULTS = LOGS / "results"
PREFLIGHT = RESULTS / "mix_training_preflight.json"
RESULT = RESULTS / "mix_training_comparison.json"
SELECTION = RESULTS / "mix_selection.json"
SELECTION_RUN = "dms_mix_select_20261208_204404"
#: what the v1.1-mix plan may differ from R's in: the unit's keys and the plan's keys (each a name, an identity or
#: a derived record of those); every config field outside the design's changed_fields is compared
UNIT_KEYS = ("unit", "arm", "config", "initialization")
PLAN_KEYS = ("arm", "design_sha256", "init_record", "unit_order", "units", "derivation_checks", "seed_decision")
STOPS = {"eos": "natural_termination", "degeneration": "degeneration_stop", "context_limit": "context_limit_hit"}


def design() -> dict:
    return json.loads(DESIGN.read_text())


def _expand(p: str | Path) -> Path:
    return Path(str(p)).expanduser()


# ---- preflight ----------------------------------------------------------------------------------------------------

def init_problems(root: Path = REPO) -> list[str]:
    """Why v1.1-mix's init may not be trained from: its record (`mix.record_problems`), and its selection's
    committed evidence derived again (`mix_driver.completion_problems`) naming the same weights."""
    from stages.depth_margin_selection import mix as MX
    from stages.depth_margin_selection import mix_driver as MD
    ini = design()["arms"][ARM]["init"]
    p = Path(root) / ini["init_record"]
    rec = json.loads(p.read_text())
    bad = [f"init record: {b}" for b in MX.record_problems(rec, root)]
    if rec["checkpoint"]["files_sha256"]["model.safetensors"] != ini["model_safetensors_sha256"] or \
            rec["checkpoint"]["artifact_digest"] != ini["artifact_digest"]:
        bad.append("the init record is not the init the training design names")
    ev = Path(root) / LOGS.relative_to(REPO) / "runs" / SELECTION_RUN / "evidence"
    with tempfile.TemporaryDirectory() as tmp:     #: the committed evidence holds the driver's ``out/<arm>`` flat
        (Path(tmp) / MX.ARM).symlink_to(ev.resolve(), target_is_directory=True)
        sel = MD.completion_problems(Path(tmp))
    bad += [f"selection evidence: {k}: {v}" for k, v in sel.items()]
    ev_rec = ev / "init_record.json"
    if not ev_rec.is_file() or sha256_file(ev_rec) != sha256_file(p):
        bad.append("the committed init record is not the selection run's own")
    return bad


def r_plan(root: Path = REPO) -> tuple[dict, dict]:
    """R's committed plan (the one the depth baseline record binds, by sha256) and its seed-20260726 unit."""
    cmp = design()["comparator"]
    p = Path(root) / cmp["training_plan"]["path"]
    if sha256_file(p) != cmp["training_plan"]["sha256"]:
        raise DMSError(f"{cmp['training_plan']['path']} is not R's plan the baseline record binds")
    plan = json.loads(p.read_text())
    unit = next((u for u in plan["units"] if int(u["seed"]) == SEED), None)
    if unit is None or unit["unit"] != R_UNIT:
        raise DMSError(f"R's plan holds no unit {R_UNIT}")
    return plan, unit


def plan_diff(root: Path = REPO) -> dict:
    """v1.1-mix's committed plan against R's seed-20260726 unit, field by field (module docstring)."""
    from stages.depth_merge import plan as PL
    from stages.teacher_parent_initialization.plan import differences
    p = PL.out_path(ARM)
    mine = json.loads(p.read_text())
    bad = []
    if PL.render(PL.derive(ARM, Path(root) / mine["init_record"]["path"])) != p.read_text():
        bad.append(f"{rel(p)} is not the derivation's")
    rp, ru = r_plan(root)
    if len(mine["units"]) != 1:
        bad.append(f"the v1.1-mix plan holds {len(mine['units'])} units, not one")
    mu = mine["units"][0]
    cfg = differences(ru["config"], mu["config"])
    allowed = PL.allowed_fields(design(), ARM)
    out_cfg = PL.outside(cfg, allowed)
    unit_keys = sorted(k for k in set(mu) | set(ru) if mu.get(k) != ru.get(k))
    plan_keys = sorted(k for k in set(mine) | set(rp) if mine.get(k) != rp.get(k))
    if out_cfg:
        bad.append(f"the config differs from R's unit outside the declared fields: {out_cfg}")
    if set(unit_keys) - set(UNIT_KEYS):
        bad.append(f"the unit differs from R's in {sorted(set(unit_keys) - set(UNIT_KEYS))}")
    if set(plan_keys) - set(PLAN_KEYS):
        bad.append(f"the plan differs from R's in {sorted(set(plan_keys) - set(PLAN_KEYS))}")
    if (int(mu["seed"]), int(mu["config"]["seed"])) != (SEED, int(ru["config"]["seed"])):
        bad.append("the seeds differ")
    ini = design()["arms"][ARM]["init"]
    li = mu["config"]["lineage"]["initialization"]
    if (li["model_safetensors_sha256"], mu["initialization"]["artifact_digest"]) != (
            ini["model_safetensors_sha256"], ini["artifact_digest"]):
        bad.append("the unit's initialization is not v1.1-mix's selected init")
    if li["root_teacher"] != ru["config"]["lineage"]["initialization"]["root_teacher"]:
        bad.append("the unit's initialization names another root teacher than R's")
    same = sorted(k for k in set(mine) & set(rp) if mine[k] == rp[k])
    return {"mix_plan": {"path": rel(p), "sha256": sha256_file(p)},
            "r_plan": {"path": design()["comparator"]["training_plan"]["path"],
                       "sha256": design()["comparator"]["training_plan"]["sha256"], "unit": R_UNIT},
            "config_differences": cfg, "declared_config_fields": sorted(allowed),
            "config_outside_declared": out_cfg,
            "unit_keys_differing": unit_keys, "plan_keys_differing": plan_keys, "plan_keys_identical": same,
            "initialization": {"mix": li["model_safetensors_sha256"],
                               "r": ru["config"]["lineage"]["initialization"]["model_safetensors_sha256"]},
            "problems": bad}


def control_check(store: Path | None = None, root: Path = REPO) -> dict:
    """R's seed-20260726 unit verified as v1.1-mix's same-seed control (module docstring); nothing is retrained,
    re-evaluated or regenerated by the check."""
    from aadistill.infrastructure.manifest import sha256_json
    from stages.depth_end_residual_selection import analysis as EA
    from stages.depth_margin_selection import baseline as B
    from stages.depth_merge import plan as PL
    c = design()["comparator"]
    bad = []
    now = B.comparator(SEED, root)
    if any(now.get(k) != c.get(k) for k in now):
        bad.append("the training design's comparator is not what the depth baseline record resolves now")
    store = Path(store or _expand(c["secured_evaluation"]))
    ev = Path(root) / c["evidence_dir"]
    rec = EA.condition_check("R", store, ARM_REAL, SEED, c["final_sha256"], ev)
    bad += rec["problems"]
    rp, ru = r_plan(root)
    cfg = json.loads((ev / "train/config.json").read_text())
    if sha256_json(cfg) != sha256_json(ru["config"]):
        bad.append(f"{R_UNIT}: its committed train config is not R's plan unit")
    comp = json.loads((ev / "train/run_completion.json").read_text())
    steps = int(ru["config"]["schedule"]["total_steps"])
    if comp.get("config_sha256") != sha256_json(ru["config"]):
        bad.append(f"{R_UNIT}: its training completion record was written for another config")
    if (comp.get("final_step"), comp.get("completed_all_steps")) != (steps, True):
        bad.append(f"{R_UNIT}: its training stopped at {comp.get('final_step')} of {steps}")
    mine = json.loads(PL.out_path(ARM).read_text())
    if rp.get("evaluation_protocol") != mine.get("evaluation_protocol"):
        bad.append("R's evaluation protocol is not the one v1.1-mix's plan binds")
    fr = Path(root) / c["finals_record"]["path"]
    if sha256_file(fr) != c["finals_record"]["sha256"]:
        bad.append(f"{c['finals_record']['path']} is not the finals record the baseline names")
    final = json.loads((ev / "final.json").read_text())
    return {"unit": R_UNIT, "session": c["training_run"], "store": str(store), "evidence_dir": c["evidence_dir"],
            "final": {"sha256": c["final_sha256"], "kept_on": c["kept_on"], "verified": final.get("verified"),
                      "handoff_verified": (final.get("handoff") or {}).get("verified")},
            "training": {"config_sha256": sha256_json(cfg), "final_step": comp.get("final_step"),
                         "completed_all_steps": comp.get("completed_all_steps"), "total_steps": steps},
            "generations_sha256": {m: v["generations_sha256"] for m, v in rec["modes"].items()},
            "problems": bad, "status": "VERIFIED" if not bad else "REFUSED",
            "rule": "reused as it is: never retrained, re-evaluated or regenerated"}


def preflight(root: Path = REPO) -> dict:
    ini, diff, ctl = init_problems(root), plan_diff(root), control_check(root=root)
    bad = ini + diff["problems"] + ctl["problems"]
    return {"schema": SCHEMA.replace("mix_training", "mix_training_preflight"), "kind": KIND, "unit": UNIT,
            "design": {"path": rel(DESIGN), "sha256": sha256_file(DESIGN)},
            "init": {"record": design()["arms"][ARM]["init"], "problems": ini},
            "plan_against_r": diff, "control": ctl, "problems": bad,
            "status": "PASSED" if not bad else "REFUSED",
            "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


# ---- the comparison -----------------------------------------------------------------------------------------------

def mix_registration(root: Path = REPO) -> dict:
    """v1.1-mix's own completed training: the one committed run of its kind whose evidence holds the unit's final.
    Refused when none or more than one distinct final exists."""
    hits: dict[str, list[Path]] = {}
    for run in sorted((Path(root) / LOGS.relative_to(REPO) / "runs").glob(f"{KIND}_*")):
        fp = run / "evidence" / UNIT / "final.json"
        if fp.is_file():
            sha = (json.loads(fp.read_text()).get("files_sha256") or {}).get("model.safetensors")
            if sha:
                hits.setdefault(sha, []).append(run)
    if len(hits) != 1:
        raise DMSError(f"v1.1-mix needs exactly one completed final among its committed runs, found {len(hits)}")
    sha, runs = next(iter(hits.items()))
    return {"final_sha256": sha, "evidence_dir": runs[-1] / "evidence" / UNIT, "training_run": runs[-1].name,
            "store": _expand(f"~/aad-artifacts/stage1_depth_margin_selection/{runs[-1].name}/store/out")}


def validation_curve(evidence_dir: Path) -> dict:
    """The training log's validation readings (every evaluation: step, KD, CE) and the training loss per 1,000 steps
    (the mean of the logged steps in each window)."""
    rows = [json.loads(x) for x in (Path(evidence_dir) / "train/train_log.jsonl").read_text().splitlines() if x.strip()]
    ev = [{"step": r["step"], "val_kd": r["val_kd"], "val_ce": r["val_ce"]} for r in rows
          if r.get("event") == "eval_result" and r.get("val_set") == "val"]
    win = collections.defaultdict(list)
    for r in rows:
        if r.get("event") == "train_step":
            win[(int(r["step"]) - 1) // 1000].append(r)
    train = [{"steps": f"{1000 * k + 1}-{min(1000 * (k + 1), 9701)}", "n_logged": len(v),
              "loss": round(sum(x["loss"] for x in v) / len(v), 4), "ce": round(sum(x["ce"] for x in v) / len(v), 4),
              "kd": round(sum(x["kd"] for x in v) / len(v), 4)} for k, v in sorted(win.items())]
    return {"validation": ev, "final": ev[-1] if ev else None, "step0": ev[0] if ev else None, "train_windows": train}


def _stop(row: dict) -> str:
    return STOPS.get(str(row.get("stop_reason")), "other_stop")


def item_changes(rows: dict[str, dict[str, dict]]) -> dict:
    """``rows[label][item]`` (R, M) on one mode's static core -> per axis and overall: both right, both wrong, R
    right / v1.1-mix wrong, R wrong / v1.1-mix right, each by task family and by the WRONG answer's termination."""
    items = sorted(rows["R"])
    by_axis = collections.defaultdict(list)
    for i in items:
        by_axis[rows["R"][i]["axis"]].append(i)

    def block(its: list[str]) -> dict:
        kinds = collections.Counter()
        fam = collections.defaultdict(collections.Counter)
        wrong_stop = {"R_right_mix_wrong": collections.Counter(), "R_wrong_mix_right": collections.Counter()}
        for i in its:
            a, b = int(bool(rows["R"][i]["correct"])), int(bool(rows["M"][i]["correct"]))
            k = {(1, 1): "both_right", (0, 0): "both_wrong", (1, 0): "R_right_mix_wrong",
                 (0, 1): "R_wrong_mix_right"}[(a, b)]
            kinds[k] += 1
            fam[rows["R"][i]["generator_id"]][k] += 1
            if k in wrong_stop:
                wrong_stop[k][_stop(rows["M"][i] if k == "R_right_mix_wrong" else rows["R"][i])] += 1
        return {"n": len(its), **{k: kinds.get(k, 0) for k in ("both_right", "both_wrong", "R_right_mix_wrong",
                                                                 "R_wrong_mix_right")},
                "net_mix_minus_R": kinds.get("R_wrong_mix_right", 0) - kinds.get("R_right_mix_wrong", 0),
                "wrong_answer_termination": {k: dict(v) for k, v in wrong_stop.items()},
                "by_family": {g: {k: c.get(k, 0) for k in ("both_right", "both_wrong", "R_right_mix_wrong",
                                                            "R_wrong_mix_right")} for g, c in sorted(fam.items())}}
    return {"static_core": block(items), "axes": {a: block(sorted(v)) for a, v in sorted(by_axis.items())},
            "items": {"R_right_mix_wrong": [i for i in items if rows["R"][i]["correct"] and not rows["M"][i]["correct"]],
                      "R_wrong_mix_right": [i for i in items if not rows["R"][i]["correct"] and rows["M"][i]["correct"]]}}


def selection_j() -> dict:
    """J(R) and J(v1.1-mix) as the selection recorded them (its result file), with their scope."""
    s = json.loads(SELECTION.read_text())
    return {"source": rel(SELECTION), "J_R": s["J_R"]["J"], "J_mix": s["final"]["J_standalone"]["J"],
            "increment": s["final"]["J_increment_over_R"], "teacher_full_J": s["teacher_full_J"],
            "P": {"R": s["J_R"]["P"], "mix": s["final"]["J_standalone"]["P"]},
            "Q": {"R": s["J_R"]["Q"], "mix": s["final"]["J_standalone"]["Q"]},
            "scope": s["scope"]}


def run(mix_store: Path | None = None, root: Path = REPO) -> dict:
    from stages.depth_end_residual_selection import analysis as EA
    from stages.depth_merge import common as DC
    from stages.single_operator_budget import analysis as SA
    from stages.teacher_parent_initialization import analysis as TA
    from stages.depth_margin_selection import seed2_analysis as S2
    c = design()["comparator"]
    ctl = control_check(root=root)
    if ctl["problems"]:
        raise DMSError(f"R's seed-{SEED} unit is not the verified control: {ctl['problems'][:4]}")
    m = mix_registration(root)
    units = {"R": {"arm": ARM_REAL, "final_sha256": c["final_sha256"], "evidence_dir": Path(root) / c["evidence_dir"],
                   "store": _expand(c["secured_evaluation"]), "training_run": c["training_run"]},
             "M": {"arm": ARM, "final_sha256": m["final_sha256"], "evidence_dir": m["evidence_dir"],
                   "store": Path(mix_store) if mix_store else m["store"], "training_run": m["training_run"]}}
    checks = {k: EA.condition_check(k, u["store"], u["arm"], SEED, u["final_sha256"], u["evidence_dir"])
              for k, u in units.items()}
    bad = [b for v in checks.values() for b in v["problems"]]
    if bad:
        raise DMSError(f"a unit read is not its registered result: {bad[:6]}")
    primary = TA.registered_items(DC.design())
    groups = TA.independence_groups(primary, DC.design())
    dirs = DC.read_json(DC.DESIGN)["evaluation"]["protocol"]["modes"]
    pct = lambda x: round(100 * x, 2)                                                         # noqa: E731
    modes, terms, changes, digests = {}, {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        y = {}
        for k, u in units.items():
            from stages.depth_merge import analysis as DA
            yk, dk, tk = DA.read_arm(u["store"], u["arm"], [SEED], primary, Path(tmp) / f"y_{k}")
            digests.update(dk)
            terms[k] = {mm: tk[f"{u['arm']}_s{SEED}/{mm}"] for mm in MODES}
            y[k] = {mm: yk[mm][SEED] for mm in MODES}
        for mm in MODES:
            if any(not all(i in y[k][mm] for i in primary) for k in units):
                raise DMSError(f"{mm}: a unit does not cover the {len(primary)} static core items")
            r = SA._paired({SEED: y["M"][mm]}, {SEED: y["R"][mm]}, groups, [SEED])
            modes[mm] = {"correct": {k: sum(int(y[k][mm][i]) for i in primary) for k in units},
                         "accuracy_pct": {k: pct(sum(int(y[k][mm][i]) for i in primary) / len(primary)) for k in units},
                         "mix_minus_R": {"estimate_pp": pct(r["delta"]),
                                         "ci95_pp": [pct(v) for v in r["effect_interval"]["ci95_percentile"]],
                                         "n_paired_records": r["n_paired_records"]}}
            rows = {}
            for k, u in units.items():
                gd = Path(u["store"]) / f"{u['arm']}-s{SEED}" / dirs[mm]["dir"] / "generations"
                got = TA.rescore(gd, f"{k}_{mm}", Path(tmp) / f"r_{k}_{mm}")
                rows[k] = {x["task_id"]: x for x in got["static"] if x["task_id"] in set(primary)}
            for i in primary:
                if int(bool(rows["R"][i]["correct"])) != int(y["R"][mm][i]) or \
                        int(bool(rows["M"][i]["correct"])) != int(y["M"][mm][i]):
                    raise DMSError(f"{mm} {i}: the item rows do not score like the comparison")
            changes[mm] = item_changes(rows)
    after = [b for k in units for b in EA.generations_problems(k, checks[k])]
    if after:
        raise DMSError(f"the files scored are not the files checked: {after[:6]}")
    return {"schema": SCHEMA, "arm": ARM, "control": ARM_REAL, "seed": SEED,
            "question": "R with only student layer 5 (0-based) replaced by Alpha(teacher blocks 8, 9), every other "
                        "initialization and recovery condition R's: does recovery-trained reasoning improve?",
            "units": {k: {"arm": u["arm"], "unit": f"{u['arm']}-s{SEED}", "final_sha256": u["final_sha256"],
                          "training_run": u["training_run"], "evidence_dir": rel(u["evidence_dir"]),
                          "store": str(u["store"])} for k, u in units.items()},
            "selection_J": selection_j(), "control_check": {"status": ctl["status"], "record": rel(PREFLIGHT)},
            "n_items": len(primary), "n_groups": len(groups), "modes": modes,
            "formal": {k: S2.formal_rows(u["evidence_dir"]) for k, u in units.items()},
            "training": {k: validation_curve(u["evidence_dir"]) for k, u in units.items()},
            "terminations": terms, "item_changes": changes, "scored_digests": digests,
            "no_decision_rule": "descriptive: no test, winner, promotion threshold, second seed or baseline "
                                "replacement; no multiplicity correction",
            "exposure": "eval-set-1 is development-exposed: nothing here is a never-seen blind result",
            "measures": "item and group sampling with each checkpoint fixed; one training seed per arm, so training "
                        "randomness is not measured (R's two seeds differed by -4.04 pp [-7.17, -0.88] in thinking "
                        "mode: comparisons_two_seeds.json)",
            "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--write", action="store_true")
    k = sub.add_parser("compare")
    k.add_argument("--mix", default=None, help="v1.1-mix's secured store/out (default: its registered one)")
    k.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "preflight":
        doc = preflight()
        print(json.dumps({x: doc[x] for x in ("status", "problems")} | {
            "config_differences": doc["plan_against_r"]["config_differences"],
            "unit_keys_differing": doc["plan_against_r"]["unit_keys_differing"],
            "plan_keys_differing": doc["plan_against_r"]["plan_keys_differing"],
            "control": doc["control"]["status"]}, indent=1))
        if a.write:
            RESULTS.mkdir(parents=True, exist_ok=True)
            PREFLIGHT.write_text(json.dumps(doc, indent=1) + "\n")
        return 0 if doc["status"] == "PASSED" else 1
    doc = run(Path(a.mix) if a.mix else None)
    print(json.dumps(doc["modes"], indent=1))
    if a.write:
        RESULT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
