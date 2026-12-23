#!/usr/bin/env python3
"""The central comparator's reuse check ($0, dev box): SOB1's FFN + attention unit of seed 20260726 -- its training
plan, its model identity, both modes' sealed evaluation sets, their generation and scoring protocol -- against what
FAA's two arms will run, so its sealed final and sets are reused, never retrained or re-evaluated.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/ffn_attention_allocation/baseline.py --write | --check

What is checked, each against the records (``results/central_reuse.json``):

1. **the training plan**: SOB1's committed FFN + attention plan is the bytes FAA's design pins as its source plan, and
   each FAA expected plan differs from the central unit only in declared leaves (`plans.plan_diff`);
2. **the session and the model**: the central training session's closeout is COMPLETE; the unit's final record is
   verified and names the weights' sha256; each mode's set is bound to those weights. Where the weights' bytes are now
   (a retirement leaves the identity in its tombstone) is reported: the comparison reads the sealed sets, not the bytes;
3. **the sets**: each mode's set re-checked on its files with SOB1's own completion check (coverage of every registered
   unit, repeats, generation records, protocol summary, the formal report rescored by the current scorer);
4. **the protocol**: the registered protocol hash each set is bound to equals the hash FAA's design gives the new arms'
   sets (the same decoding file, context, system message, degeneration interval, templates, tokenizer, task file),
   and the analysis' 570 primary items and 558 independence groups are the same files;
5. **the environment**: the engine version the central sets recorded, the image, and every evaluation-path file that
   changed since the central session's commit (listed; the rescoring of item 3 shows the scorer reproduces).

A material incompatibility is written out with its difference and a proposed resolution for review; nothing here
retrains or regenerates the central arm.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.ffn_attention_allocation import common as C  # noqa: E402

OUT = "central_reuse.json"
SOB1_LOGS = REPO / "logs/stages/stage-1/single_operator_budget"
#: the evaluation path: what generates, packages and scores a set (a change here could move a set's figures)
EVAL_PATHS = ("scripts/stages/stage-1/single_operator_budget/completion.py",
              "scripts/stages/stage-1/single_operator_budget/common.py",
              "scripts/stages/stage-1/reasoning_inheritance/driver.py",
              "scripts/stages/stage-1/teacher_parent_initialization/b_evidence.py",
              "scripts/stages/stage-0/calibration_volume/run_battery.py",
              "scripts/stages/stage-0/calibration_volume/score_battery.py",
              "scripts/shared/evaluation", "configs/shared/evaluation", "data/eval-set")


def run_dir(root: Path = REPO) -> Path:
    return Path(root) / "logs/stages/stage-1/single_operator_budget/runs" / C.central(root)["training_run"]


def sets_root(root: Path = REPO) -> Path:
    """The central session's secured evidence on the dev box (its closeout's ``scr``)."""
    doc = C.read_json(run_dir(root) / "closeout/phase2_completion.json")
    return Path(doc["scr"]) / "store" / "out"


def tombstones(sha: str, root: Path = REPO) -> list[dict]:
    t = C.read_json(Path(root) / "logs/maintenance/inventories/checkpoint_tombstones.json")
    items = t if isinstance(t, list) else (t.get("tombstones") or t.get("entries") or [])
    return [{k: v.get(k) for k in ("canonical_id", "store", "retention_tier", "deleted_utc",
                                    "reason_physical_weights_deleted", "frozen_results_location")}
            for v in items if isinstance(v, dict) and v.get("weights_sha256") == sha]


def _values(o, key: str) -> set:
    """Every value of ``key`` anywhere in a parsed JSON document."""
    if isinstance(o, dict):
        return ({str(o[key])} if key in o else set()) | {x for v in o.values() for x in _values(v, key)}
    if isinstance(o, list):
        return {x for v in o for x in _values(v, key)}
    return set()


def env_changes(commit: str, root: Path = REPO) -> dict:
    """Every evaluation-path file changed since ``commit`` (git, $0)."""
    def git(*a):
        return subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, check=True).stdout
    files = [x for x in git("diff", "--name-only", f"{commit}..HEAD", "--", *EVAL_PATHS).splitlines() if x]
    log = [x for x in git("log", "--format=%h %ad %s", "--date=short", f"{commit}..HEAD", "--",
                          *EVAL_PATHS).splitlines() if x]
    return {"since_commit": commit, "files_changed": files, "commits": [x[:160] for x in log]}


def check(root: Path = REPO) -> dict:
    from stages.ffn_attention_allocation import plans as PLN
    from stages.single_operator_budget import common as SC
    from stages.single_operator_budget import completion as CP
    c = C.central(root)
    out = {"central": {"study": "SOB1", "arm": c["arm"], "unit": c["unit"], "seed": c["seed"]}}
    # 1. the plan
    d = C.read_json(Path(root) / C.rel(C.DESIGN))
    pin = d["training"]["source_plan"]
    plan_ok = C.sha256_file(Path(root) / pin["path"]) == pin["sha256"]
    diffs = {arm: PLN.plan_diff(arm, C.read_json(PLN.expected_path(arm)), root) for arm in C.arm_names(root)}
    out["training_plan"] = {"path": pin["path"], "sha256": pin["sha256"], "pinned_bytes": plan_ok,
                            "expected_plans_differ_only_in_declared_leaves": {a: x["ok"] for a, x in diffs.items()},
                            "same_recovery_budget": {a: x["same_recovery_budget"] for a, x in diffs.items()}}
    # 2. the session and the model
    rd = run_dir(root)
    comp = C.read_json(rd / "closeout/phase2_completion.json")
    fin = C.read_json(rd / f"evidence/{c['unit']}/final.json")
    sha = fin["files_sha256"]["model.safetensors"]
    out["model"] = {"session": rd.name, "closeout_status": comp.get("status"), "final_verified": fin.get("verified"),
                    "model_safetensors_sha256": sha,
                    "bytes": {"tombstones": tombstones(sha, root),
                              "note": "the weights' bytes were retired with a tombstone (identity kept); the comparison "
                                      "reads the sealed sets of both modes, which stay on the dev box"}}
    # 3. the sets, on their files, under SOB1's own binding (they are SOB1's sets)
    before = SC.bind(design=Path(root) / c["design"], logs=SOB1_LOGS, structures=Path(root) / c["structures"])
    try:
        ev = sets_root(root)
        target = CP.train_target(c["arm"], c["seed"])
        sets, protocol_sob1 = {}, {}
        for mode in SC.mode_dirs():
            dd = CP.ev_dir(ev, target, mode)
            st = CP.check(dd, target, mode, ev, label=CP.label_of(target))
            rec = C.read_json(rd / f"evidence/{c['unit']}" / SC.mode_dirs()[mode] / "completion.json") \
                if (rd / f"evidence/{c['unit']}" / SC.mode_dirs()[mode] / "completion.json").is_file() else {}
            binding = (rec.get("binding") or {}) if isinstance(rec, dict) else {}
            protocol_sob1[mode] = CP.protocol_sha256(mode)
            sets[mode] = {"dir": str(dd), "complete": bool(st.get("complete")),
                          "problems": {k: v for k, v in (st.get("problems") or {}).items() if v},
                          "bound_weights_sha256": (binding.get("weights_sha256") or {}).get("model.safetensors"),
                          "bound_protocol_sha256": binding.get("protocol_sha256"),
                          "bound_to_the_final": (binding.get("weights_sha256") or {}).get("model.safetensors") == sha}
    finally:
        SC.restore(before)
    # 4. the protocol FAA's arms will be bound to
    before = SC.bind(design=Path(root) / C.rel(C.DESIGN), logs=Path(root) / C.rel(C.LOGS),
                     structures=Path(root) / C.rel(C.STRUCTURES), selection=Path(root) / C.rel(C.SELECTION))
    try:
        protocol_faa = {mode: CP.protocol_sha256(mode) for mode in SC.mode_dirs()}
    finally:
        SC.restore(before)
    for mode, s in sets.items():
        s["protocol_equal_to_faa"] = s["bound_protocol_sha256"] == protocol_faa[mode] == protocol_sob1[mode]
    out["sets"] = sets
    cd = C.central_design(root)
    out["protocol"] = {"faa": protocol_faa, "sob1": protocol_sob1,
                       "evaluation_block_equal": cd["evaluation"] == d["evaluation"],
                       "teacher_block_equal": cd["teacher"] == d["teacher"],
                       "primary_items_equal": cd["analysis"]["primary_items"] == d["analysis"]["primary_items"],
                       "independence_groups_equal": cd["analysis"]["units_of_independence"]
                       == d["analysis"]["units_of_independence"]}
    # 5. the environment
    sess = C.read_json(rd / "runtime/session.json")
    commit = sess["setup_environment"]["SESSION_COMMIT"]
    eng = sorted({v for p in (ev / c["unit"]).glob("*/*.json") if '"vllm_version"' in p.read_text()
                  for v in _values(json.loads(p.read_text()), "vllm_version")})
    out["environment"] = {"central_session_commit": commit, "central_image": sess.get("image_identity"),
                          "assessment": "the evaluation-path changes since the central commit add a custom-model-family "
                                        "registration before a runner reads a config (a stock Qwen3 config reads "
                                        "exactly as before) and SOB1's design binding for other studies (no protocol "
                                        "field); the current scorer re-scores both central sets complete (item 3)",
                          "central_vllm_versions": eng, **env_changes(commit, root),
                          "rule": "the new arms run on the current tree; a changed evaluation-path file is listed here, "
                                  "and the central sets' formal reports re-scored by the CURRENT scorer (item 3) show "
                                  "whether scoring moved"}
    incompat = []
    if not plan_ok or not all(x["ok"] for x in diffs.values()):
        incompat.append("the plan: a leaf outside the declared changes, or the source plan's bytes moved")
    if comp.get("status") != "COMPLETE" or not fin.get("verified"):
        incompat.append("the central session or its final is not COMPLETE / verified")
    for mode, s in sets.items():
        if not (s["complete"] and s["bound_to_the_final"] and s["protocol_equal_to_faa"]):
            incompat.append(f"the {mode} set: complete={s['complete']}, bound to the final={s['bound_to_the_final']}, "
                            f"protocol equal={s['protocol_equal_to_faa']}; problems {s['problems']}")
    if not all(out["protocol"][k] for k in ("evaluation_block_equal", "teacher_block_equal", "primary_items_equal",
                                            "independence_groups_equal")):
        incompat.append("the registered protocol or the analysis' item files differ")
    out["material_incompatibilities"] = incompat
    out["verdict"] = ("REUSABLE: the central unit's sealed final identity and both modes' sets are reused; it is not "
                      "retrained or re-evaluated" if not incompat else
                      "NOT REUSABLE AS IS: see material_incompatibilities; a resolution goes to review (no automatic "
                      "retraining of the central arm)")
    out["checked_utc"] = C.utc()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    doc = check()
    if a.write:
        (C.RESULTS / OUT).write_text(C.dumps(doc))
        print(f"wrote results/{OUT}: {doc['verdict'][:60]}")
    else:
        print(doc["verdict"])
    return 0 if not doc["material_incompatibilities"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
