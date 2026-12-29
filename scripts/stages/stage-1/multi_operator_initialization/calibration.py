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


def certified_to_current(f: str, sha: str | None, root: Path = C.REPO) -> bool:
    """Whether bytes ``sha`` of the computation file ``f`` compute what this tree's ``f`` computes: they ARE this tree's
    bytes; or an EQUAL record compares exactly them with this tree's -- the term's source by the recurrent compatibility
    record (`compat.compare_recurrent`: the sealed term swapped into this tree's trainer), the term and the trainer by
    the cross-tree record (`compat_tree`: each tree's own trainer)."""
    from stages.multi_operator_initialization import compat as CO
    from stages.multi_operator_initialization import compat_tree as CT
    if not sha:
        return False
    now = C.sha256_file(Path(root) / f)
    if sha == now:
        return True
    if f == CO.MODULE:
        p = Path(root) / C.rel(CO.RECURRENT_OUT)
        rec = C.read_json(p) if p.is_file() else {}
        if rec.get("status") == "EQUAL" and (rec.get("sealed") or {}).get("module_output_sha256") == sha and \
                (rec.get("current") or {}).get("module_output_sha256") == now:
            return True
    return CT.certifies(f, sha, now, root)


def identity_matches(got: dict | None, want: dict, root: Path = C.REPO) -> bool:
    """Whether two calibration identities (``got`` a record's, ``want`` this tree's or another session's) name one
    computation: equal, or different ONLY in the term's source (``module_output.py``) and the trainer (``train.py``),
    each side's bytes of each such file certified to compute what this tree's file computes (`certified_to_current`:
    the recurrent compatibility record, the cross-tree record) -- equality through this tree, every step an EQUAL record.
    Any other difference is another computation."""
    import copy
    from stages.multi_operator_initialization import compat as CO
    from stages.multi_operator_initialization import compat_tree as CT
    if got == want:
        return True
    if not isinstance(got, dict):
        return False
    g, w = copy.deepcopy(got), copy.deepcopy(want)
    gf = (g.get("implementation") or {}).get("files_sha256") or {}
    wf = (w.get("implementation") or {}).get("files_sha256") or {}
    if CO.MODULE not in gf or CO.MODULE not in wf:
        return False
    for f in dict.fromkeys((CO.MODULE, *CT.FILES)):
        if f in gf and f in wf and gf[f] != wf[f]:
            if not (certified_to_current(f, gf[f], root) and certified_to_current(f, wf[f], root)):
                return False
            gf.pop(f)
            wf.pop(f)
    return g == w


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
    if not identity_matches(rep.get("identity"), want, root):
        bad.append("the report was made under another identity than this tree's")
    elif rep.get("identity") != want:
        want = rep["identity"]               #: measured under the compatible term: the records' own identity stands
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


READOUT = C.RESULTS / "moi_calibration_readout.json"
READOUT_SCHEMA = "aadistill.stage1.multi_operator_initialization.calibration_readout/v1"
PREP_RUN = "moi_prep_20261228_110428"
MOS_DIAG_RUN = "logs/stages/stage-1/module_output_supervision/runs/mos_diag_20261226_102213"
V3_MSE_DIAGNOSTIC = "logs/stages/stage-1/depth_recurrence/results/v3_mse_diagnostic.json"
#: the logical position the reading follows (0-based index 7: the 8th, counted from 1)
POSITION = 7


def _src(rel: str, root: Path) -> dict:
    return {"path": rel, "sha256": C.sha256_file(Path(root) / rel)}


def _batch_reading(d: dict, lam: float | None, position: int) -> dict:
    """One registered batch's readings from a gradient-pass record (`prep_driver.calibrate` or MOS's diagnostic, the
    same `driver.gradient_passes`): the unweighted joint auxiliary ratio rho = ||g_aux|| / ||g_base|| (the term at
    weight 1, its attention and FFN halves at their own 1/2 weights), each half's mean loss per KD row AS THE OBJECTIVE
    WEIGHTS IT (``module_sum / module_total``: never re-normalized), the position's FFN mean per-row relative error
    and its share of the FFN error sum, the gradient norms (square roots of the Gram entries)."""
    w, ps = d["gram"]["whole"], d["passes"]
    kd = int(ps["ffn"]["module_total"])
    ff = ps["ffn"]["module_by_term"]
    key = f"{position}:ffn"
    tot = sum(ff.values())
    top = sorted(ff.items(), key=lambda kv: -kv[1])[:3]
    rho = math.sqrt(w["xx"]) / math.sqrt(w["bb"])
    out = {"step": int(d["step"]), "block_indices": d["batch"]["block_indices"], "kd_rows": int(d["batch"]["kd_total"]),
           "rho_unweighted": rho,
           "attention_half_mean_loss": ps["attention"]["module_sum"] / ps["attention"]["module_total"],
           "ffn_half_mean_loss": ps["ffn"]["module_sum"] / kd,
           "position_ffn_mean_relative_error": ff[key] / kd, "position_ffn_share_of_ffn_error": ff[key] / tot,
           "ffn_top_terms_share": {k: v / tot for k, v in top},
           "norm_base_gradient": math.sqrt(w["bb"]), "norm_ffn_aux_gradient": math.sqrt(w["ff"]),
           "norm_attention_aux_gradient": math.sqrt(w["aa"]), "norm_joint_aux_gradient": math.sqrt(w["xx"])}
    if lam is not None:
        out["rho_weighted"] = lam * rho
    return out


def readout(root: Path = C.REPO, rows_dir: Path | None = None) -> dict:
    """The calibration's descriptive readout ($0, no new measurement; maintainer 2026-12-28): from the sealed records
    -- the hybrid's eight gradient-pass records (``runs/<prep>/evidence``, the bytes the analysis verified), MOS's
    diagnostic records of the SAME registered batches on the untrained Q24 init, MOS's per-row teacher energies for
    those batches (the local store's ``rows/*.npz``, each checked against the sha256 its stats record binds; the
    teacher and the tokens are the same for both students, so the TEACHER side applies to the hybrid; the student side
    does not), the frozen coefficient, the structure's schedule and V3-MSE's diagnostic. Nothing it reads changes."""
    import numpy as np
    root = Path(root)
    run = C.LOGS / "runs" / PREP_RUN / "evidence" / "calibration" / "records"
    mos = Path(MOS_DIAG_RUN) / "evidence" / "module_output_supervision"
    rows_dir = Path(rows_dir) if rows_dir else (Path.home() / "aad-artifacts" / "stage1_module_output_supervision" /
                                                "mos_diag_20261226_102213" / "store" / "out" / "module_output_supervision")
    ana = C.read_json(root / C.rel(RESULT))
    coef = C.read_json(root / C.rel(C.COEFFICIENT))
    lam = float(coef["weight"])
    st = C.read_json(root / C.rel(C.STRUCTURE))["hybrid"]["depth"]
    sources, bad, rows = [], [], []
    for b in PD_batches(root):
        hrel = C.rel(run / f"step_{b:05d}.json")
        qrel = (mos / "records" / f"step_{b:05d}.json").as_posix()
        hsrc = _src(hrel, root)
        if ana["verification"]["files"].get(f"calibration/records/step_{b:05d}.json") != hsrc["sha256"]:
            bad.append(f"{hrel} is not the bytes the analysis verified")
        sources += [hsrc, _src(qrel, root)]
        h, q = C.read_json(root / hrel), C.read_json(root / qrel)
        hy, q24 = _batch_reading(h, lam, POSITION), _batch_reading(q, None, POSITION)
        if (hy["block_indices"], hy["kd_rows"]) != (q24["block_indices"], q24["kd_rows"]):
            bad.append(f"batch {b}: the two records are not the same batch")
        srel = (mos / "stats" / f"step_{b:05d}.json").as_posix()
        stats = C.read_json(root / srel)
        rp = rows_dir / stats["rows"]["file"]
        teacher = {"status": "UNAVAILABLE", "why": f"{rp} is not on this machine"}
        if rp.is_file():
            if C.sha256_file(rp) != stats["rows"]["sha256"]:
                teacher = {"status": "REFUSED", "why": f"{rp} is not the bytes {srel} binds"}
            else:
                z = np.load(rp)
                e = z["e64"]
                terms = stats["terms"]
                i = terms.index(f"{POSITION}:ffn")
                meds = {l: float(np.median(e[terms.index(f"{l}:ffn")])) for l in range(len(st["layer_to_block"]))}
                teacher = {"status": "READ", "rows": {"file": rp.name, "sha256": stats["rows"]["sha256"]},
                           "position_ffn_energy_min": float(e[i].min()),
                           "position_ffn_energy_p01": float(np.percentile(e[i], 1)),
                           "position_ffn_energy_median": meds[POSITION],
                           "position_rank_lowest_median_of_ffn_layers": sorted(meds, key=meds.get).index(POSITION) + 1,
                           "hybrid_mean_squared_error_lower_bound": float(e[i].min()) * hy["position_ffn_mean_relative_error"],
                           "bound_rule": "for every row err = ratio x energy >= ratio x min energy, so the mean of "
                                         "||s - t||^2 over the rows is at least min energy x the mean ratio",
                           "scope": "a conservative bound DERIVED from the sealed teacher energies of the same teacher "
                                    "and the same input rows, recorded in the earlier MOS diagnostic session (another "
                                    "GPU session); not a measurement of the hybrid student's absolute error, and the two "
                                    "sessions' teacher outputs were not compared bit for bit"}
            sources.append(_src(srel, root))
        rows.append({"step": b, "hybrid": hy, "q24_mos": q24, "teacher_side": teacher})
    ws = [r["hybrid"]["rho_weighted"] for r in rows]
    shares = [r["hybrid"]["position_ffn_share_of_ffn_error"] for r in rows]
    qshares = [r["q24_mos"]["position_ffn_share_of_ffn_error"] for r in rows]
    blk = st["layer_to_block"][POSITION]
    v3 = C.read_json(root / V3_MSE_DIAGNOSTIC)
    v3rho = v3["gradients"]["whole"]["token"]["rho"]["median"]
    v3lam = v3["lambda"]["token"]["lambda_for_ratio"]["0.25"]["median"]
    for rel in (C.rel(RESULT), C.rel(C.COEFFICIENT), C.rel(C.STRUCTURE), V3_MSE_DIAGNOSTIC,
                "configs/stages/stage-1/module_output_supervision/coefficient.json"):
        sources.append(_src(rel, root))
    return {"schema": READOUT_SCHEMA, "computed_utc": C.utc(), "prep_run": PREP_RUN, "lambda": lam,
            "problems": bad, "sources": sources,
            "what": "a descriptive readout of the frozen calibration's sealed records; no measurement, no change to the "
                    "loss, the rule, the coefficient, the analysis, the init or the formal plan; no threshold",
            "scope": "every reading is the UNTRAINED init on a FIXED registered batch: a batch's number (its step) "
                     "names the batch, never a training step reached; ratios are of raw parameter-gradient norms, not "
                     "AdamW update contributions, and are not claimed to hold during training",
            "summary": {"rho_unweighted_median": statistics.median(r["hybrid"]["rho_unweighted"] for r in rows),
                        "rho_weighted_median": statistics.median(ws), "rho_weighted_min": min(ws),
                        "rho_weighted_max": max(ws),
                        "batches_weighted_above_1": {str(r["step"]): r["hybrid"]["rho_weighted"] for r in rows
                                                     if r["hybrid"]["rho_weighted"] > 1},
                        "position_ffn_share_min": min(shares), "position_ffn_share_max": max(shares),
                        "q24_position_ffn_share_min": min(qshares), "q24_position_ffn_share_max": max(qshares)},
            "position": {"logical_index_0based": POSITION, "logical_position_1based": POSITION + 1,
                         "parameter_block": blk, "block_source_teacher_layer": st["kept"][blk],
                         "aligned_teacher_layer": st["logical_position_teacher_layer"][POSITION],
                         "block_first_call_at_logical_index": st["layer_to_block"].index(blk),
                         "rule": "the registered previous-kept fill: deleted teacher layer T7 is executed by the block "
                                 "copied from T6 (its second call) and supervised against T7's output, as every "
                                 "logical position p is against teacher layer p; a large error there is not a mapping "
                                 "defect"},
            "per_batch": rows,
            "history": {"v3_mse_r": {"source": V3_MSE_DIAGNOSTIC, "token_rho_unweighted_median": v3rho,
                                     "lambda_for_25_percent_median": v3lam, "chosen_lambda": 2.5,
                                     "weighted_ratio_at_2_5": 2.5 * v3rho,
                                     "decision": "logs/stages/stage-1/depth_recurrence/budget/decisions.md 2026-12-11 "
                                                 "(recommended token-normalized MSE at 2.5, about 22% of CE + KD's "
                                                 "gradient at the init; the maintainer froze it as V3-MSE-R's fixed "
                                                 "recipe)",
                                     "carried": "R-FL and U-FL (decisions.md 2026-12-14: V3-MSE-R's recovery from "
                                                "each init, the recipe unchanged) kept 2.5 to compare layer selections "
                                                "under one recipe; neither was calibrated on its own structure"},
                        "not_comparable": "V3-MSE supervises the whole hidden state after each layer's residual "
                                          "additions; MOS supervises the attention and FFN outputs BEFORE their "
                                          "residual additions, each half-weighted. Both normalize per token, but the "
                                          "supervised vectors, their denominators and the parameter gradients differ: "
                                          "2.5 and 0.019 are not comparable as numbers"},
            "conventions": {"q24_mos_seed_20260801": "MOS's frozen 3.8, not recalibrated (the structure, init and "
                                                     "objective are seed 1's)",
                            "hybrid": "calibrated once on its own untrained init by the registered rule (0.019)"}}


def PD_batches(root: Path = C.REPO) -> list[int]:
    from stages.multi_operator_initialization import prep_driver as PD
    return [int(b["step"]) for b in PD.mos_diagnostic(root)["batches"]["block_indices"]]


def readout_normalized(doc: dict) -> str:
    return json.dumps({k: v for k, v in doc.items() if k != "computed_utc"}, sort_keys=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("analyze", "freeze", "check", "readout"))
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
    if a.cmd == "readout":
        doc = readout()
        if a.write:
            C.write_json(READOUT, doc)
        print(C.dumps({k: doc[k] for k in ("problems", "summary", "position")}))
        return 0 if not doc["problems"] else 1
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
