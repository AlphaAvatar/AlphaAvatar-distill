#!/usr/bin/env python3
"""FAA's training plans ($0): the EXPECTED plans before the initializations exist, their leaf-by-leaf difference from
the central unit's plan, and the check that a formal plan (derived after the build) differs from its expected plan in
the initialization's identity alone.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/ffn_attention_allocation/plans.py write-expected | check-expected
    ... plans.py formal-check            # after the build: adopt, derive the formal plans, then this

The expected plan is DMR1's own derivation (`depth_merge.plan.derive(..., expected=True)`): every field as the formal
plan will have it, the initialization's identity null (its weights', record's and artifact's hashes, its relay copy),
``status: EXPECTED``. Nothing accepts it: the issue reads the formal plan at ``plans/training_plan_<arm>.json``,
which exists only once the built record is adopted (`inits.py adopt`) and the plan derived from it.

Every leaf that differs from the central unit (SOB1's ``ffn_attention-s20260726`` and its plan) is listed with the
declared reason it may differ: the model structure (by the initialization and its sizes), the initialization's
identity, the arm / unit names, the output paths, and what is derived from them. A leaf with no declared reason is
``NOT ALLOWED`` and the check refuses.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.ffn_attention_allocation import common as C  # noqa: E402

DIFF = "faa_plan_diff.json"
#: leaf prefix of a UNIT -> why it may differ from the central unit
UNIT_REASONS = {
    "unit": "the unit name (arm + seed)",
    "arm": "the arm name",
    "config.run_name": "the run name (derived from the unit name)",
    "config.student_path": "the output path on the pod (the arm's initialization)",
    "config.out_dir": "the output path on the pod (the unit's training directory)",
    "config.lineage.initialization": "the initialization's identity (its weights and record; the model structure is "
                                     "the initialization's)",
    "initialization": "the initialization's identity (artifact digest, relay copy, record path)",
    "bytes": "the structure's checkpoint sizes (derived: 2P / 4P / 4P + 8T of the arm's own parameters)",
}
#: leaf prefix of the PLAN (outside its units) -> why it may differ from the central plan
PLAN_REASONS = {
    "schema": "the plan schema of the chain that runs it (DMR1's training plan; the same fields)",
    "study_id": "the study",
    "arm": "the arm name",
    "status": "EXPECTED: marked so before the initialization exists",
    "derived_from": "the source plan (the central plan itself)",
    "baseline_plan": "SOB1's own provenance key (the source plan's derivation), not carried",
    "design_sha256": "the round's design",
    "init_record": "the initialization's identity",
    "unit_order": "the arm's one unit",
    "pod_root": "the output path on the pod",
    "relay_prefix_root": "the output path on the relay",
    "derivation_checks": "derived: this derivation's own comparison",
    "seed_policy": "derived: AGENTS.md 4.3, one seed",
    "execution": "the trainer process's allocator setting (expandable segments), both new arms alike: execution only, "
                 "never in a unit's config or its hash (configs/stages/stage-1/ffn_attention_allocation/execution.json)",
    "units": "units are compared leaf by leaf (UNIT_REASONS)",
}
#: the plan-level fields that must equal the central plan's
PLAN_EQUAL = ("seed_order", "units_dir", "durability", "evaluation_protocol", "checkpoint_policy")
#: the leaves a FORMAL plan may differ from its EXPECTED plan in (the initialization's identity) -- and ``status``
IDENTITY = ("status", "init_record.sha256", "init_record.artifact_digest", "init_record.model_safetensors_sha256",
            "units.0.config.lineage.initialization.model_safetensors_sha256",
            "units.0.config.lineage.initialization.provenance.record_sha256",
            "units.0.initialization.artifact_digest", "units.0.initialization.relay")


def expected_path(arm: str) -> Path:
    return C.EXPECTED_PLANS / f"training_plan_{arm}.json"


def formal_path(arm: str) -> Path:
    from stages.depth_merge import plan as PL
    return PL.out_path(arm)


def expected(arm: str, root: Path = REPO) -> dict:
    from stages.depth_merge import plan as PL
    return PL.derive(arm, None, root, expected=True)


def _flat(o, prefix: str = "") -> dict:
    if isinstance(o, dict) and o:
        out = {}
        for k, v in o.items():
            out.update(_flat(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    if isinstance(o, list) and o and all(isinstance(x, dict) for x in o):
        out = {}
        for i, v in enumerate(o):
            out.update(_flat(v, f"{prefix}.{i}"))
        return out
    return {prefix: o}


def _reason(leaf: str, table: dict) -> str | None:
    return next((r for k, r in table.items() if leaf == k or leaf.startswith(k + ".")), None)


def plan_diff(arm: str, doc: dict, root: Path = REPO) -> dict:
    """``doc`` (an arm's expected or formal plan) against the central plan and unit, leaf by leaf."""
    cp, cu = C.central_plan(root), C.central_unit(root)
    u = doc["units"][0]
    a, b = _flat(cu), _flat(u)
    unit_rows = [{"leaf": k, "central": a.get(k, "<absent>"), "this": b.get(k, "<absent>"),
                  "reason": _reason(k, UNIT_REASONS) or "NOT ALLOWED"}
                 for k in sorted(set(a) | set(b)) if a.get(k, "<absent>") != b.get(k, "<absent>")]
    top_keys = sorted((set(cp) | set(doc)) - {"units"})
    plan_rows = [{"key": k, "reason": _reason(k, PLAN_REASONS) or "NOT ALLOWED"}
                 for k in top_keys if cp.get(k, "<absent>") != doc.get(k, "<absent>")]
    equal = {k: cp.get(k) == doc.get(k) for k in PLAN_EQUAL}
    cfg = {k: cu["config"][k] == u["config"][k] for k in cu["config"]
           if k not in ("run_name", "student_path", "out_dir", "lineage")}
    lin = {k: cu["config"]["lineage"][k] == u["config"]["lineage"][k] for k in cu["config"]["lineage"]
           if k != "initialization"}
    out = {"arm": arm, "unit": u["unit"], "central_unit": cu["unit"],
           "central_plan": {"path": C.central(root)["training_plan"],
                            "sha256": C.sha256_file(Path(root) / C.central(root)["training_plan"])},
           "unit_leaves_compared": len(set(a) | set(b)), "unit_leaves_differing": unit_rows,
           "plan_keys_differing": plan_rows, "plan_fields_equal": equal,
           "unit_config_equal_outside_declared": cfg, "lineage_equal_outside_initialization": lin,
           "same_recovery_budget": {"total_steps": [cu["config"]["schedule"]["total_steps"],
                                                    u["config"]["schedule"]["total_steps"]],
                                    "effective_schedule_equal": cu["effective_schedule"] == u["effective_schedule"],
                                    "data_equal": cu["data"] == u["data"],
                                    "evaluations_equal": cu["evaluations"] == u["evaluations"],
                                    "kind_equal": cu["kind"] == u["kind"]}}
    out["not_allowed"] = ([r["leaf"] for r in unit_rows if r["reason"] == "NOT ALLOWED"]
                          + [r["key"] for r in plan_rows if r["reason"] == "NOT ALLOWED"]
                          + [k for k, v in equal.items() if not v] + [k for k, v in cfg.items() if not v]
                          + [f"lineage.{k}" for k, v in lin.items() if not v]
                          + [k for k, v in out["same_recovery_budget"].items() if v is False])
    out["ok"] = not out["not_allowed"]
    return out


def write_expected(root: Path = REPO) -> dict:
    from stages.depth_merge import plan as PL
    rows = {}
    for arm in C.arm_names(root):
        doc = expected(arm, root)
        p = expected_path(arm)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(PL.render(doc))
        rows[arm] = plan_diff(arm, doc, root)
    doc = {"schema": "aadistill.stage1.ffn_attention_allocation.plan_diff/v1", "plans": "expected",
           "rule": "every leaf that differs from the central unit carries a declared reason; the formal plans must later "
                   "differ from these in the initialization's identity alone (plans.py formal-check)",
           "arms": rows, "ok": all(r["ok"] for r in rows.values())}
    (C.RESULTS / DIFF).write_text(C.dumps(doc))
    return doc


def check_expected(root: Path = REPO) -> list[str]:
    from stages.depth_merge import plan as PL
    bad = []
    for arm in C.arm_names(root):
        p = expected_path(arm)
        if not p.is_file() or p.read_text() != PL.render(expected(arm, root)):
            bad.append(f"{C.rel(p)} is not the derivation")
        elif not plan_diff(arm, json.loads(p.read_text()), root)["ok"]:
            bad.append(f"{arm}: leaves outside the declared changes")
    return bad


def formal_problems(arm: str, root: Path = REPO) -> list[str]:
    """After the build: the formal plan exists, is the derivation from the adopted record, differs from the expected
    plan in the initialization's identity alone, and binds no null identity."""
    from stages.depth_merge import plan as PL
    from stages.ffn_attention_allocation import inits as I
    f, e = formal_path(arm), expected_path(arm)
    if not f.is_file():
        return [f"{C.rel(f)} does not exist: adopt the built record (inits.py adopt) and derive it "
                f"(depth_merge/plan.py --arm {arm} --init-record {I.adopted_path(arm)} --write)"]
    doc, exp = json.loads(f.read_text()), json.loads(e.read_text())
    bad = []
    if f.read_text() != PL.render(PL.derive(arm, Path(root) / I.adopted_path(arm), root)):
        bad.append(f"{C.rel(f)} is not the derivation from {I.adopted_path(arm)}")
    a, b = _flat(exp), _flat(doc)
    moved = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))
    outside = [k for k in moved if not any(k == x or k.startswith(x + ".") for x in IDENTITY)]
    if outside:
        bad.append(f"the formal plan differs from the expected plan outside the initialization's identity: {outside}")
    nulls = [k for k in IDENTITY if k != "status" and b.get(k) in (None, "<absent>")
             and not any(x.startswith(k + ".") for x in b)]
    if nulls:
        bad.append(f"the formal plan binds no initialization identity at {nulls}")
    if doc.get("status"):
        bad.append(f"the formal plan is marked {doc['status']!r}")
    return bad


FORMAL = "faa_formal_plan_check.json"


def formal_report(root: Path = REPO) -> dict:
    """After the build: per arm, the formal plan's leaves that differ from its expected plan (each must be the
    initialization's identity, `IDENTITY`), its comparison with the central unit (`plan_diff`) and `formal_problems`."""
    rows = {}
    for arm in C.arm_names(root):
        f, e = formal_path(arm), expected_path(arm)
        doc, exp = json.loads(f.read_text()), json.loads(e.read_text())
        a, b = _flat(exp), _flat(doc)
        moved = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))
        d = plan_diff(arm, doc, root)
        rows[arm] = {"formal": {"path": C.rel(f), "sha256": C.sha256_file(f)},
                     "expected": {"path": C.rel(e), "sha256": C.sha256_file(e)},
                     "leaves_compared": len(set(a) | set(b)), "leaves_differing": len(moved),
                     "differing": [{"leaf": k, "expected": a.get(k, "<absent>"), "formal": b.get(k, "<absent>"),
                                    "identity": any(k == x or k.startswith(x + ".") for x in IDENTITY)}
                                   for k in moved],
                     "against_central": {"ok": d["ok"], "not_allowed": d["not_allowed"],
                                         "unit_leaves_differing": len(d["unit_leaves_differing"]),
                                         "plan_keys_differing": [r["key"] for r in d["plan_keys_differing"]]},
                     "problems": formal_problems(arm, root)}
    return {"schema": "aadistill.stage1.ffn_attention_allocation.formal_plan_check/v1", "recorded_utc": C.utc(),
            "rule": "each formal plan is the derivation from its adopted init record and differs from its expected plan "
                    "in the initialization's identity alone (and the EXPECTED mark)",
            "arms": rows, "ok": all(not r["problems"] for r in rows.values())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("write-expected", "check-expected", "formal-check"))
    ap.add_argument("--write", action="store_true", help="formal-check: write results/" + FORMAL)
    a = ap.parse_args(argv)
    if a.cmd == "write-expected":
        doc = write_expected()
        print(f"wrote {len(doc['arms'])} expected plans and results/{DIFF}: ok={doc['ok']}")
        return 0 if doc["ok"] else 1
    if a.cmd == "check-expected":
        bad = check_expected()
        print("the expected plans are the derivations" if not bad else f"REFUSED: {bad}")
        return 0 if not bad else 1
    bad = {arm: formal_problems(arm) for arm in C.arm_names()}
    if a.write:
        (C.RESULTS / FORMAL).write_text(C.dumps(formal_report()))
    print(json.dumps(bad, indent=1))
    return 0 if not any(bad.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
