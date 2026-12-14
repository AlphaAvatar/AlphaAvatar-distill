#!/usr/bin/env python3
"""Phase A's results (maintainer review 2026-12-15, section 7), derived from the secured evidence of the
``dms_select_fl`` session and the committed records, never retyped:

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/fl_result.py --run <run id> [--write]

1. R-FL's search: all 20 rounds (the 13 imported from R's journal and the 7 searched), each round's deleted teacher
   layer, the response preference margin J before and after it (the score is J's drop), the best and the second
   candidate and their gap; the fork round's re-score on the pod (the search's resume anchor); the 16 kept layers
   against R's (intersection and differences); the search's time and the session's cost.
2. The three recurrent models' structure (V3-MSE-R, V3-MSE-R-FL, V3-MSE-U-FL): the 16 blocks and their teacher layers,
   the 36 logical layers' mapping, each block's executions and supervised teacher range, the longest run, the
   endpoints, the physical parameters and the logical depth, the KV cache per token, and the differences between the
   mappings.
3. Each init's verification: weights and config sha256, selection and execution identities, the counted parameters,
   the tensor, reload and forward checks, the endpoints, the relay copy and its handoff.

Layer numbers are 0-based (teacher layers 0..35) as in the records; the report gives 1-based ones beside them.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

DMS = REPO / "logs/stages/stage-1/depth_margin_selection"
OUT = REPO / "logs/stages/stage-1/depth_recurrence/results/fl_phase_a_result.json"
UFL, RFL = "depth_uniform_fl", "depth_margin_real_fl"
GIB = 2 ** 30


def read(p: Path) -> dict:
    return json.loads(Path(p).read_text())


def store(run: str) -> Path:
    return Path.home() / "aad-artifacts/stage1_depth_margin_selection" / run / "store/out"


def evidence(run: str) -> Path:
    """The run's evidence in the tree when secured there, else the dev box's store."""
    p = DMS / "runs" / run / "evidence"
    return p if (p / "report.json").is_file() else store(run)


def markers(p: Path) -> dict:
    import calendar
    out = {}
    for line in Path(p).read_text().splitlines():
        if "MARKER:" in line:
            t, m = line.split(" MARKER:", 1)
            out.setdefault(m.strip(), calendar.timegm(time.strptime(t.strip(), "%Y-%m-%dT%H:%M:%SZ")))
    return out


# ---- 1. the search ----------------------------------------------------------------------------------------------------

def search(run: str) -> dict:
    ev = evidence(run)
    j = read(ev / "journals/journal_real_fl.json")
    imp = read(DMS / "fl/inherited_rounds_real_fl.json")
    r_init = read(DMS / "inits/depth_margin_real/init_record.json")
    rows = []
    for r in j["rounds"]:
        rec, ex = r["record"], r.get("extra") or {}
        table = sorted(rec["table"], key=lambda t: (float(t["score"]), int(t["candidate"])))
        best, second = table[0], (table[1] if len(table) > 1 else None)
        jc = float(ex["J_current"])
        ja = float(ex["J_after"][str(rec["chosen"])])
        imported = ex.get("imported")
        rows.append({"round": int(rec["round"]) + 1, "candidates": int(rec["n_candidates"]),
                     "deleted_teacher_layer": int(rec["chosen"]), "deleted_teacher_layer_1based": int(rec["chosen"]) + 1,
                     "score": float(rec["chosen_score"]), "J_before": jc, "J_after": ja,
                     "second": None if second is None else {"teacher_layer": int(second["candidate"]),
                                                            "score": float(second["score"])},
                     "gap_to_second": None if second is None else float(second["score"]) - float(best["score"]),
                     "source": ("R's journal, imported (identical choice)" if imported and imported.get("same_choice")
                                else "R's journal, imported (the fork: R deleted T%d, protected here)" % (
                                    imported["source_chosen"] + 1) if imported else "searched on the pod"),
                     "seconds": r.get("seconds")})
    sel = read(ev / "fl_selection.json")[RFL]
    kept = [int(k) for k in sel["kept"]]
    r_kept = [int(k) for k in r_init["checkpoint"]["kept"]]
    rj = read(DMS / "runs/dms_select_20261203_183219/evidence/journals/journal_real.json")["rounds"][-1]
    r_final = float(rj["extra"]["J_after"][str(rj["record"]["chosen"])])
    ms = markers(ev.parent / "driver.status" if (ev.parent / "driver.status").is_file() else store(run).parent / "driver.status")
    last = max(v for k, v in ms.items() if k.startswith("ROUND_real_fl_"))
    return {"rounds": rows, "removal_order": [r["deleted_teacher_layer"] for r in rows],
            "rounds_imported": sum(1 for r in rows if r["source"].startswith("R's")),
            "rounds_searched": sum(1 for r in rows if not r["source"].startswith("R's")),
            "evaluations": {"imported": imp["evaluations"]["reused"], "searched": imp["evaluations"]["remaining"]},
            "fork_anchor": sel.get("resume_anchor"), "protect": sel.get("protect"),
            "kept": kept, "kept_1based": [k + 1 for k in kept], "J_final": rows[-1]["J_after"],
            "versus_R": {"R_kept": r_kept, "both": sorted(set(kept) & set(r_kept)),
                         "only_R_FL": sorted(set(kept) - set(r_kept)), "only_R": sorted(set(r_kept) - set(kept)),
                         "R_J_final": r_final},
            "identity_sha256": sel.get("identity_sha256"), "journal_sha256": sel.get("journal_sha256"),
            "search_seconds": {"journal_seeded_to_last_round": round(last - ms["JOURNAL_SEEDED"], 1),
                               "per_searched_round": [r["seconds"] for r in rows if not r["source"].startswith("R's")]}}


# ---- 2. the structure ---------------------------------------------------------------------------------------------------

def structure(kept_by_model: dict, n: int = 36) -> dict:
    from aadistill.initialization.adapters.recurrent_depth import schedule_from_spans
    from aadistill.initialization.planning.layer_merge import spans_from_kept_blocks
    from stages.depth_recurrence import v3_mse_fl as FL
    cfg = read(REPO / "configs/stages/stage-1/depth_recurrence/recurrent_config_ufl.json")
    kv_heads, head_dim = int(cfg["num_key_value_heads"]), int(cfg["head_dim"])
    models = {}
    for name, kept in kept_by_model.items():
        spans = [list(s) for s in spans_from_kept_blocks(n, kept)]
        got = schedule_from_spans([tuple(s) for s in spans])
        l2b = list(got["layer_to_block"])
        models[name] = {
            "kept_teacher_layers": kept, "kept_teacher_layers_1based": [k + 1 for k in kept],
            "blocks": [{"block": j, "teacher_layer": s[0], "executions": len(s),
                        "supervised_teacher_layers": [s[0], s[-1]]} for j, s in enumerate(spans)],
            "layer_to_block": l2b, "teacher_layer_executed_at": [spans[b][0] for b in l2b],
            "executions_per_block": [len(s) for s in spans], "longest": FL.longest(spans),
            "endpoints": {"first": {"block": 0, "teacher_layer": spans[0][0], "executions": len(spans[0])},
                          "last": {"block": len(spans) - 1, "teacher_layer": spans[-1][0],
                                   "executions": len(spans[-1]), "teacher_last_kept": kept[-1] == n - 1}},
            "physical_blocks": len(spans), "logical_layers": len(l2b),
            "kv_cache_bytes_per_token_bf16": len(l2b) * 2 * kv_heads * head_dim * 2}
    names = list(models)
    diff = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ta, tb = models[a]["teacher_layer_executed_at"], models[b]["teacher_layer_executed_at"]
            diff[f"{a} vs {b}"] = {"logical_layers_differing": sum(1 for x, y in zip(ta, tb) if x != y),
                                   "kept_shared": len(set(models[a]["kept_teacher_layers"]) &
                                                      set(models[b]["kept_teacher_layers"])),
                                   "executions_differing_blocks": sum(1 for x, y in zip(
                                       models[a]["executions_per_block"], models[b]["executions_per_block"]) if x != y)}
    return {"models": models, "differences": diff,
            "kv_rule": f"one K and one V per logical layer (each its own cache): 36 x 2 x {kv_heads} KV heads x "
                       f"{head_dim} x 2 bytes; R's 16-layer student: 16 x the same",
            "compute_rule": "36 block executions per token for every model (the teacher's depth); the physical "
                            "parameters are the 16 blocks', the same count for all three"}


# ---- 3. the inits -------------------------------------------------------------------------------------------------------

def inits(run: str) -> dict:
    from stages.depth_recurrence import v3_mse_fl as FL
    ev = evidence(run)
    out = {}
    for arm in (UFL, RFL):
        rec = read(ev / "inits" / f"init_record_{arm}.json")
        chk = read(ev / "inits" / f"checks_{arm}.json")
        t, rl, fw = chk["tensors"], chk["reload"], chk["forward"]
        relay = rec["relay"]["init"]
        out[arm] = {"weights_sha256": rec["checkpoint"]["files_sha256"]["model.safetensors"],
                    "config_sha256": rec["checkpoint"]["files_sha256"]["config.json"],
                    "artifact_digest": rec["checkpoint"]["artifact_digest"],
                    "selection_identity_sha256": rec["search"]["identity_sha256"],
                    "kept": rec["checkpoint"]["kept"], "status": rec["status"],
                    "parameters": t["parameters"], "tensors": {k: t[k] for k in (
                        "tensors_expected", "tensors_in_file", "equal", "missing", "unexpected", "dtype_mismatch",
                        "shape_mismatch", "content_mismatch", "mapping_ok", "mapping_found_by_content", "head_ok",
                        "depth_ok", "config_is_reference")},
                    "endpoints": t["endpoints"], "reload": {k: rl.get(k) for k in (
                        "ok", "loading_info", "parameters_loaded", "not_teacher_bytes", "head_not_tied")},
                    "forward": fw, "check_binding_sha256": chk["binding_sha256"],
                    "relay": {"prefix": relay["prefix"], "files_sha256": relay["files_sha256"],
                              "bytes": relay.get("bytes"), "verified_by_fresh_download": relay.get("verified"),
                              "verify_seconds": relay.get("verify_seconds"),
                              "handoff_verified": (relay.get("handoff") or {}).get("verified")},
                    "bytes_gib": round(sum(int(v) for v in (relay.get("bytes") or {}).values()) / GIB, 3)}
        rarm = {UFL: "depth_loop_ufl_mse", RFL: "depth_loop_rfl_mse"}[arm]
        try:                                  #: the recurrent init's identity, once the selection record is adopted
            out[arm]["execution_digest"] = FL.init_record(rarm)["checkpoint"]["artifact_digest"]
        except Exception as exc:  # noqa: BLE001
            out[arm]["execution_digest"] = f"not derivable yet: {type(exc).__name__}"
    return out


def result(run: str) -> dict:
    s = search(run)
    r_kept = s["versus_R"]["R_kept"]
    ufl = read(evidence(run) / "fl_selection.json")[UFL]["kept"]
    return {"schema": "aadistill.stage1.depth_recurrence.fl_phase_a_result/v1", "run": run,
            "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "search": s, "structure": structure({"V3-MSE-R": r_kept, "V3-MSE-R-FL": s["kept"], "V3-MSE-U-FL": ufl}),
            "inits": inits(run), "authorizes": "nothing"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    doc = result(a.run)
    print(json.dumps(doc, indent=1, default=str))
    if a.write:
        OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
