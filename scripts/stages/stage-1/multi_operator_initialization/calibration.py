#!/usr/bin/env python3
"""The hybrid's MOS coefficient from its prep session's secured records ($0, dev box): verified, computed by the
round's rule, frozen once, and re-checked wherever it is used.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/calibration.py \\
        {analyze --run-id <moi_prep run> [--write] | freeze --decision "<text>" | check}

**The rule** (``round.json :: decided.fixed``, registered before any measurement): on MOS's eight registered training
batches at the hybrid's BUILT UNTRAINED init, ``rho_b = ||g_MOS,b|| / ||g_(0.25 CE + KD),b||`` -- ``bb`` and ``xx`` of
MOS's gradient passes (`module_output_supervision.driver.gradient_passes`: the trainer's own accumulation, pre-clip,
float64 inner products per trainable tensor, a tensor shared by several logical layers listed ONCE with its gradient
summed over its calls) -- and ``lambda = round_2sig(0.25 / median_b rho_b)`` (MOS's `diagnostic.round_sig`, half up).
Nothing else decides it: no earlier hard check is restored, no attention / FFN split coefficient, no grid, no
evaluation result; the split passes and the engineering steps are recorded beside it, descriptively.

**Verification** (`verify`): the session's report COMPLETE; every batch's record present, its schema, run and
identity the report's -- and the identity THIS tree expects (the design's sha256, the implementation's files, the
inputs: the adopted init's weights and recurrent config, MOS's pack and teacher shards); its batch MOS's registered
one; every gradient entry finite. A coefficient applies only to the computation that measured it.

**Freezing** (`freeze`) writes ``configs/stages/stage-1/multi_operator_initialization/coefficient.json`` once (never
replaced), binding the analysis, the adopted init record and the design by sha256; nothing during training changes it.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.multi_operator_initialization.calibration/v1"
COEFFICIENT_SCHEMA = "aadistill.stage1.multi_operator_initialization.coefficient/v1"
RESULT = C.RESULTS / "moi_calibration.json"
RULE = {"id": "moi.lambda.gradient_ratio_v1", "target_ratio": 0.25,
        "statistic": "rho_b = ||g_MOS,b|| / ||g_(0.25 CE + KD),b|| on MOS's registered batch b at the built untrained "
                     "init, both pre-clip through the trainer's own accumulation, the norm over the unique trainable "
                     "parameters",
        "value": "lambda = target_ratio / median_b rho_b, rounded half-up to two significant digits",
        "convention": "0.25 is the round's empirical convention: it describes these batches at the start only, never the "
                      "term's share later in training or in AdamW's update"}


def expected_identity(root: Path = C.REPO) -> dict:
    """The identity this tree expects the calibration's records to carry (`prep_driver.run_identity`)."""
    from stages.multi_operator_initialization import inits as I
    from stages.multi_operator_initialization import prep_driver as PD
    from stages.module_output_supervision import common as MC
    rec = C.read_json(Path(root) / I.adopted_path(C.hybrid_arm(root)))
    lin = MC.source_unit(root)["config"]["lineage"]
    inputs = {"init_model_safetensors_sha256": rec["checkpoint"]["files_sha256"]["model.safetensors"],
              "recurrent_config_sha256": rec["execution"]["config"]["sha256"],
              "pack_files_sha256": dict(lin["data"][0]["files_sha256"]),
              "teacher_weights_sha256": dict(lin["teacher"]["weights_sha256"])}
    return PD.run_identity(inputs, root)


def store_of(run_id: str) -> Path:
    return C.local_store() / run_id / "store" / "out"


def verify(store: Path, root: Path = C.REPO) -> dict:
    from stages.multi_operator_initialization import prep_driver as PD
    store = Path(store)
    bad, files = [], {}
    rep_p = store / "report.json"
    rep = C.read_json(rep_p) if rep_p.is_file() else {}
    if rep.get("status") != "COMPLETE":
        bad.append(f"the prep session's report is {rep.get('status')!r}, not COMPLETE")
    try:
        want = expected_identity(root)
    except (OSError, KeyError, ValueError) as exc:
        return {"ok": False, "problems": [f"no identity to verify against (the init adopted?): {exc}"], "files": {}}
    if rep.get("identity") != want:
        bad.append("the report was made under another identity than this tree's")
    allowed = {rep.get("run_id"), *(rep.get("attempt_chain") or [])} - {None}
    diag = PD.mos_diagnostic(root)
    rows = []
    for b in diag["batches"]["block_indices"]:
        s = int(b["step"])
        p = PD.step_path(store, s)
        if not p.is_file():
            bad.append(f"no record of batch {s}")
            continue
        files[str(p.relative_to(store))] = C.sha256_file(p)
        r = C.read_json(p)
        if r.get("schema") != PD.STEP_SCHEMA or r.get("step") != s or r.get("identity") != want:
            bad.append(f"batch {s}: another schema, step or identity")
        if r.get("run_id") not in allowed:
            bad.append(f"batch {s}: measured by {r.get('run_id')!r}, not the report's run or one it took over")
        if (r.get("batch") or {}).get("block_indices") != b["block_indices"] or \
                (r.get("batch") or {}).get("kd_total") != b["kd_total"]:
            bad.append(f"batch {s}: not MOS's registered batch")
        w = (r.get("gram") or {}).get("whole") or {}
        if r.get("nonfinite_tensors") or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in w.values()):
            bad.append(f"batch {s}: a non-finite gradient entry")
        rows.append(r)
    eng_p = store / "calibration" / "engineering.json"
    eng = C.read_json(eng_p) if eng_p.is_file() else None
    if eng is None or eng.get("identity") != want:
        bad.append("no engineering record of this identity")
    else:
        files["calibration/engineering.json"] = C.sha256_file(eng_p)
    return {"ok": not bad, "problems": bad, "files": dict(sorted(files.items())), "rows": rows, "engineering": eng,
            "run_id": rep.get("run_id"), "identity": want}


def analyze(store: Path, root: Path = C.REPO) -> dict:
    from stages.module_output_supervision import diagnostic as MG
    v = verify(store, root)
    rows = sorted(v.pop("rows", []), key=lambda r: r["step"])
    eng = v.pop("engineering", None)
    from stages.multi_operator_initialization import prep_driver as PD
    out = {"schema": SCHEMA, "computed_utc": C.utc(), "store": str(store), "rule": RULE,
           "verification": {k: v[k] for k in ("ok", "problems", "files", "run_id")}, "identity": v.get("identity"),
           "engineering_problems": PD.engineering_problems(eng, root)}
    if not v["ok"] or len(rows) != 8:
        out["coefficient"] = {"status": "NO COEFFICIENT", "why": v["problems"] or ["not eight batches"]}
        return out
    rho, desc = [], []
    for r in rows:
        w = r["gram"]["whole"]
        rho.append(math.sqrt(w["xx"]) / math.sqrt(w["bb"]))
        desc.append({"step": r["step"], "rho": rho[-1], "rho_attention_pass": math.sqrt(w["aa"]) / math.sqrt(w["bb"]),
                     "rho_ffn_pass": math.sqrt(w["ff"]) / math.sqrt(w["bb"]),
                     "cos_base_aux": w["bx"] / math.sqrt(w["bb"] * w["xx"]) if w["bb"] and w["xx"] else None,
                     "joint_minus_split_relative": math.sqrt(w["x_minus_s"]) / math.sqrt(w["xx"]) if w["xx"] else None,
                     "seconds": r.get("seconds"), "unique_trainable_parameters": r.get("unique_trainable_parameters")})
    med = statistics.median(rho)
    raw = RULE["target_ratio"] / med
    out["rule_inputs"] = {"rho_per_batch": rho, "rho_median": med, "raw": raw, "target_ratio": RULE["target_ratio"]}
    out["coefficient"] = {"status": "COMPUTED", "value": MG.round_sig(raw)}
    out["descriptive"] = {"per_batch": desc, "role": "beside the rule, never deciding it"}
    out["engineering"] = {k: {x: c.get(x) for x in ("status", "peak_allocated_gib", "peak_reserved_gib",
                                                     "device_free_gib_after", "module_host_buffer_bytes")}
                          | {"median_step_seconds": statistics.median([s["seconds"] for s in c.get("steps") or []])
                             if c.get("steps") else None}
                          for k, c in ((eng or {}).get("cases") or {}).items()}
    return out


def normalized(doc: dict) -> str:
    return json.dumps({k: v for k, v in doc.items() if k != "computed_utc"}, sort_keys=True, allow_nan=False)


def freeze(decision: str, root: Path = C.REPO) -> dict:
    from stages.multi_operator_initialization import inits as I
    p = Path(root) / C.rel(C.COEFFICIENT)
    if p.exists():
        raise C.MOIError(f"{C.rel(C.COEFFICIENT)} exists: a frozen coefficient is never replaced")
    res = Path(root) / C.rel(RESULT)
    if not res.is_file():
        raise C.MOIError(f"no {C.rel(RESULT)}: analyze --write first")
    a = C.read_json(res)
    again = analyze(Path(a["store"]), root)
    if normalized(again) != normalized(a):
        raise C.MOIError("the committed calibration is not the derivation of its records now")
    if a["coefficient"].get("status") != "COMPUTED":
        raise C.MOIError(f"no coefficient to freeze: {a['coefficient']}")
    ip = Path(root) / I.adopted_path(C.hybrid_arm(root))
    doc = {"schema": COEFFICIENT_SCHEMA, "status": "FROZEN", "arm": C.hybrid_arm(root),
           "weight": a["coefficient"]["value"], "rule": RULE, "rule_inputs": a["rule_inputs"],
           "calibration": {"path": C.rel(RESULT), "sha256": C.sha256_file(res), "store": a["store"],
                           "run_id": a["verification"]["run_id"]},
           "init_record": {"path": I.adopted_path(C.hybrid_arm(root)), "sha256": C.sha256_file(ip)},
           "identity": a["identity"], "design_sha256": C.sha256_file(Path(root) / C.rel(C.DESIGN)),
           "decision": decision, "frozen_utc": C.utc(),
           "binding": "the hybrid's formal plan carries this weight in loss.module_output.weight with this record's "
                      "sha256; nothing in training changes it (no schedule, no adaptation)"}
    C.write_json(p, doc)
    return doc


def coefficient_problems(root: Path = C.REPO) -> list[str]:
    """Why the hybrid's frozen coefficient does not stand (empty when it does)."""
    from stages.multi_operator_initialization import inits as I
    p = Path(root) / C.rel(C.COEFFICIENT)
    if not p.is_file():
        return [f"the hybrid's coefficient is NOT MEASURED ({C.rel(C.COEFFICIENT)} does not exist; moi_prep measures "
                "it, calibration.py freezes it)"]
    rec = C.read_json(p)
    w = rec.get("weight")
    if rec.get("schema") != COEFFICIENT_SCHEMA or rec.get("status") != "FROZEN" or not isinstance(w, (int, float)) \
            or isinstance(w, bool) or not w > 0:
        return [f"{C.rel(C.COEFFICIENT)} is not a frozen positive coefficient"]
    bad = []
    res = Path(root) / C.rel(RESULT)
    if not res.is_file() or C.sha256_file(res) != rec["calibration"]["sha256"]:
        return ["the committed calibration is not the one the coefficient binds"]
    a = C.read_json(res)
    again = analyze(Path(a["store"]), root)
    if normalized(again) != normalized(a):
        bad.append("the committed calibration is not the derivation of its records now (this tree's identity included)")
    if again["coefficient"].get("value") != w:
        bad.append(f"the rule now gives {again['coefficient'].get('value')}, the record {w}")
    ip = Path(root) / I.adopted_path(C.hybrid_arm(root))
    if not ip.is_file() or C.sha256_file(ip) != rec["init_record"]["sha256"]:
        bad.append("the adopted init record is not the one the coefficient was measured on")
    if rec.get("design_sha256") != C.sha256_file(Path(root) / C.rel(C.DESIGN)):
        bad.append("the coefficient was frozen under another design")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("analyze", "freeze", "check"))
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--store", default=None)
    ap.add_argument("--decision", default=None)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "analyze":
        store = Path(a.store) if a.store else store_of(a.run_id or "")
        doc = analyze(store)
        if a.write:
            C.write_json(RESULT, doc)
        print(C.dumps({k: doc.get(k) for k in ("verification", "rule_inputs", "coefficient", "engineering")}))
        return 0 if doc["coefficient"].get("status") == "COMPUTED" else 1
    if a.cmd == "freeze":
        if not a.decision:
            ap.error("freeze needs --decision")
        print(C.dumps(freeze(a.decision)))
        return 0
    bad = coefficient_problems()
    print("the hybrid's coefficient stands" if not bad else f"REFUSED: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
