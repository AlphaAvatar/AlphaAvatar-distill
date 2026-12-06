#!/usr/bin/env python3
"""On-pod driver of the selection session (``ders_select``): the end-residual greedy search 36 -> 16 and its
initialization, each product persisted the moment it exists and reused on a takeover.

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1 /opt/train/bin/python \\
        scripts/stages/stage-1/depth_end_residual_selection/driver.py --run-id <id> --out <evidence> --work <dir> \\
        --status <file> --device cuda [--resume <earlier attempt's secured evidence archive>]

Order, each step refusing before the expensive one after it:

1. ``--resume``: an earlier attempt's journal, its per-round sums and the init record copied into ``out`` (never over
   a file).
2. The calibration stream (`data.load`): the items file, D's packing identity and counts, the frozen weights, checked
   against this design -- all before any teacher is loaded.
3. The teacher actually staged (`teacher.load`: every shard and config / tokenizer file against the pinned identity;
   bf16, SDPA attention, no cache).
4. The preflight (`preflight`), on the first packed row in the session's own dtype:
   * the readout: the captured end of stack is the final norm's input, and the final norm of it is BIT FOR BIT the
     model's own last hidden state;
   * the prefix reuse: the end of stack with a first, a middle and a last candidate of the full teacher bypassed, with
     a middle candidate after one removal, and with the NEW last block after the last one was removed, each equal BIT
     FOR BIT to the same end from a full bypass forward of the model.
   Refused otherwise, with the differences, a reading of them and the execution conditions.
5. The search (`search.run`): every committed round persisted with its sums; a restart replays the journal of the
   same identity after the greedy-rule check, re-scores the last replayed choice exactly, and continues.
6. The initialization (`inits`): reused when the secured record is COMPLETE for this search; otherwise built from the
   teacher (D's construction), described with its per-tensor digests BEFORE the upload, put on the relay with a
   verified download, handed off; COMPLETE only then.
7. Diagnostics, never a gate: the response preference margin of the full teacher and of the selected student by pair
   type (depth_margin_selection's frozen dms_pref@v1 pairs and scorer, as reported for the other arms), apart.
8. ``selection.json`` and ``report.json`` (COMPLETE when the init is), ``MARKER:ALL_DONE``.

Nothing here trains, evaluates or touches eval-set-1.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_end_residual_selection.common import ARM, REPO, DERSError, design, rel, sha256_file  # noqa: E402
#: depth_residual_selection's session helpers, unchanged (that experiment is closed; its code is frozen by its records)
from stages.depth_residual_selection.driver import (Status, _difference, compute_conditions,  # noqa: E402,F401
                                                    execution_conditions, margin_diagnostic, restore, tensor_digests,
                                                    write_json)

SCHEMA = "aadistill.stage1.depth_end_residual_selection.selection_report/v1"
#: every file whose code decides a score, a choice or an initialization (the search identity binds their bytes)
CODE = ("src/aadistill/initialization/statistics/end_residual.py",
        "src/aadistill/initialization/statistics/contribution.py",
        "src/aadistill/initialization/adapters/qwen3.py",
        "src/aadistill/initialization/specs/arch.py",
        "src/aadistill/initialization/calibration/packing.py",
        "src/aadistill/initialization/calibration/items.py",
        "src/aadistill/initialization/scoring/positions.py",
        "src/aadistill/initialization/planning/frozen_mapping.py",
        "scripts/stages/stage-1/depth_margin_selection/rows.py",
        "scripts/stages/stage-1/depth_margin_selection/contract.py",
        "scripts/stages/stage-1/depth_margin_selection/pairs.py",
        "scripts/stages/stage-1/depth_margin_selection/teacher.py",
        "scripts/stages/stage-1/depth_margin_selection/inits.py",
        "scripts/stages/stage-1/depth_residual_selection/data.py",
        "scripts/stages/stage-1/depth_residual_selection/driver.py",
        "scripts/stages/stage-1/depth_end_residual_selection/data.py",
        "scripts/stages/stage-1/depth_end_residual_selection/metric.py",
        "scripts/stages/stage-1/depth_end_residual_selection/search.py",
        "scripts/stages/stage-1/depth_end_residual_selection/inits.py",
        "scripts/stages/stage-1/depth_end_residual_selection/teacher.py",
        "scripts/stages/stage-1/depth_end_residual_selection/driver.py")


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def identity_terms(summary: dict, teacher: dict, device: str, d: dict) -> dict:
    """What every journal round is bound to: the metric and its numerical rules, the data (items, packing, weights,
    positions), the teacher as loaded, the code's bytes and the execution conditions that can change the numbers
    (`compute_conditions`); a takeover under any other value of any of them is refused."""
    from stages.depth_end_residual_selection import metric as M
    return {"metric": M.RULES,
            "data": {"items_sha256": d["calibration"]["items_sha256"],
                     "packing_identity": summary["packing"]["packing_identity"],
                     "weights_sha256": summary["weights_sha256"], "scored_positions": summary["scored_positions"],
                     "positions_rule": summary["positions_rule"]},
            "teacher": {k: teacher[k] for k in ("root_teacher_id", "root_teacher_sha256", "files_sha256")},
            "code": {p: sha256_file(REPO / p) for p in CODE},
            "execution": {**compute_conditions(device), "dtype": "bfloat16",
                          "attention": teacher["loaded"]["attention"],
                          "max_length": int(d["calibration"]["forward_context"]["sequence_length"]),
                          "keep": int(d["selection"]["keep"])}}


def preflight_cases(n: int) -> list[tuple[frozenset, int, str]]:
    """(removed, candidate, what it exercises) on the first packed row; ``n`` from the loaded model."""
    mid = n // 2
    return [(frozenset(), 0, "first block of the full teacher: every other block re-runs"),
            (frozenset(), mid, "a middle block of the full teacher"),
            (frozenset(), n - 1, "the last block of the full teacher: the end is its input"),
            (frozenset({mid}), mid + 1, "a middle block after one removal (the current student, not the teacher)"),
            (frozenset({n - 1}), n - 2, "the NEW last block after the last one was removed")]


def preflight(adapter, model, rows, device: str) -> dict:
    """The readout position and the prefix reuse against full bypass forwards on the first packed row, BITWISE. A
    mismatch is recorded with its differences, a reading of them and the execution conditions, and refuses the
    session; the standard is never relaxed here. The final-normed ends are compared too and recorded (diagnostics: they
    do not gate)."""
    import torch
    from aadistill.initialization.statistics import end_residual as ER
    n = len(adapter.blocks(model))
    norm = adapter.final_norm(model)
    ids = torch.tensor([rows[0].ids], dtype=torch.long, device=device)

    def fwd():
        return adapter.final_hidden_states(model, ids)
    out = []
    with torch.no_grad():
        with ER.captured_end(model, norm, frozenset()) as store:
            own = fwd()
        last_out = None

        def keep(module, args, kwargs, o):
            nonlocal last_out
            last_out = o[0] if isinstance(o, tuple) else o
        h = adapter.blocks(model)[n - 1].register_forward_hook(keep, with_kwargs=True)
        try:
            fwd()
        finally:
            h.remove()
        normed_again = norm(store["end"])
        readout = {"end_is_the_last_block_output_bitwise": bool(torch.equal(store["end"], last_out)),
                   "final_norm_of_end_is_the_model_output_bitwise": bool(torch.equal(normed_again, own)),
                   "final_norm_output_recorded_bitwise": bool(torch.equal(store["end_normed"], own)),
                   "final_norm": type(norm).__name__}
        readout["ok"] = all(v for k, v in readout.items() if k != "final_norm")
        del store, own, last_out, normed_again
        for skip, b, what in preflight_cases(n):
            with ER.captured_end(model, norm, skip) as store:
                fwd()
            cached, cached_n = ER.end_without(fwd, model, norm, skip, b, store)
            full, full_n = ER.bypassed_end(fwd, model, norm, skip, b)
            row = {"removed": sorted(skip), "candidate": b, "what": what,
                   "rerun": ER.surviving_after(n, skip, b), "bitwise_equal": bool(torch.equal(cached, full)),
                   "final_normed_bitwise_equal": bool(torch.equal(cached_n, full_n))}
            if not row["bitwise_equal"]:
                again_c, _ = ER.end_without(fwd, model, norm, skip, b, store)
                again_f, _ = ER.bypassed_end(fwd, model, norm, skip, b)
                row["difference"] = _difference(cached, full, again_c, again_f)
            out.append(row)
            del store, cached, full, cached_n, full_n
    return {"row": 0, "tokens": len(rows[0].ids), "readout": readout, "cases": out,
            "ok": readout["ok"] and all(c["bitwise_equal"] for c in out),
            "standard": "bitwise (torch.equal): the captured end is the final norm's input; the prefix-reuse end equals "
                        "a full bypass forward's",
            "execution": execution_conditions(model, device)}


def init_for(search, out, work, model, adapter, trec, run_id, status) -> dict:
    from stages.depth_end_residual_selection import inits as I
    p = out / "inits" / f"init_record_{ARM}.json"
    rec = I.read(p)
    st = I.state(rec, search)
    ckpt = Path(work) / "init" / ARM
    if st == "complete":
        return {"status": "COMPLETE", "reused": True, "record": str(p)}
    if st in ("none", "other"):
        I.build(adapter, model, search["kept"], ckpt, seed=int(design()["selection"]["init_seed"]))
        rec = I.describe(ARM, search, ckpt, trec, adapter)
        rec["checkpoint"]["tensor_sha256"] = tensor_digests(ckpt)
        I.write(p, rec)                                          #: the descriptor before the risky step
        status.mark(f"INIT_BUILT_{ARM}")
    elif st == "built" and not I.local_matches(rec, ckpt):
        held = I.relay_holds(rec)                         #: an upload that finished before the attempt was lost
        if held is not None:
            rec["relay"]["init"] = held
            rec["status"] = "ON_RELAY"
            I.write(p, rec)
            status.mark(f"INIT_RECOVERED_ON_RELAY_{ARM}")
        else:
            I.build(adapter, model, search["kept"], ckpt, seed=int(design()["selection"]["init_seed"]))
            if not I.local_matches(rec, ckpt):
                raise DERSError(f"{ARM}: the rebuilt init is not the recorded one")
    if rec["status"] == "BUILT":
        rec["relay"]["init"] = I.put(rec, ckpt, Path(work), run_id)
        rec["status"] = "ON_RELAY"
        I.write(p, rec)
        status.mark(f"INIT_ON_RELAY_{ARM}")
    rec["relay"]["init"]["handoff"] = I.hand_off(rec, Path(work), run_id)
    if rec["relay"]["init"]["handoff"].get("verified") is True:
        rec["status"] = "COMPLETE"
    I.write(p, rec)
    return {"status": rec["status"], "reused": st != "none", "record": str(p)}


def run(out: Path, work: Path, device: str, status: Status, run_id: str) -> dict:
    from aadistill.initialization.adapters import register_builtin_adapters
    from aadistill.initialization.specs.arch import get_adapter
    from stages.depth_end_residual_selection import data as DA
    from stages.depth_end_residual_selection import metric as M
    from stages.depth_end_residual_selection import search as S
    from stages.depth_end_residual_selection import teacher as T
    d = design()
    items, rows, w, m, summary = DA.load()                       #: 2. before any teacher is loaded
    write_json(out / "materialization.json", summary)
    register_builtin_adapters()
    adapter = get_adapter("qwen3")
    model, trec = T.load(device)                                 #: 3.
    status.mark("TEACHER_LOADED")
    pf = out / "preflight.json"
    pdoc = preflight(adapter, model, rows, device)                #: 4.
    write_json(pf, pdoc)
    if not pdoc["ok"]:
        status.mark("PREFLIGHT_MISMATCH")
        raise DERSError(f"the readout or the prefix reuse is not bitwise the bypass forward: "
                        f"{pdoc['readout']} {pdoc['cases']}")
    status.mark("PREFLIGHT_OK")
    terms = identity_terms(summary, trec, device, d)
    ident = S.identity(terms)
    j = out / "journals" / "journal_end_residual.json"
    j.parent.mkdir(parents=True, exist_ok=True)
    progress = out / "progress.json"
    rnd = {"n": None}

    def on_row(done, total):
        write_json(progress, {"round_removed_before": rnd["n"], "rows_done": done, "rows": total, "utc": utc()})
    try:
        scorer = M.EndResidualScorer(adapter, model, rows, w, m, device=device, domains=DA.domains(items),
                                     teacher_sha256=trec["root_teacher_sha256"],
                                     item_ids={i: it["item_id"] for i, it in enumerate(items)}, on_row=on_row)

        def on_round(r):
            rnd["n"] = len(r["removed_before"]) + 1
            status.mark(f"ROUND_end_residual_{r['round']}")
        res = S.run(scorer, j, ident, keep=int(d["selection"]["keep"]), on_round=on_round)    #: 5.
    except M.Refusal as exc:
        done = json.loads(j.read_text())["rounds"] if j.is_file() else []
        write_json(out / "refusal.json", {**exc.record, "round": len(done), "rounds_committed": len(done),
                                          "journal": str(j), "identity_sha256": ident["identity_sha256"],
                                          "execution": execution_conditions(model, device), "utc": utc()})
        status.mark("NUMERICAL_REFUSAL" if isinstance(exc, M.NumericalRefusal) else "INPUT_REFUSAL")
        raise
    search = {**res, "identity_sha256": ident["identity_sha256"], "journal": rel(j) if j.is_relative_to(REPO)
              else str(j), "journal_sha256": sha256_file(j)}
    report = {"run_id": run_id, "teacher": trec, "preflight": rel(pf) if pf.is_relative_to(REPO) else str(pf),
              "search": {"arm": ARM, "kept": res["kept"], "removal_order": res["removal_order"],
                         "rounds_resumed": res["rounds_resumed"], "resume_anchor": res["resume_anchor"],
                         "identity_sha256": ident["identity_sha256"]}}
    write_json(out / "selection.json", report["search"])
    report["init"] = init_for(search, out, work, model, adapter, trec, run_id, status)  #: 6.
    try:                                                          #: 7. a diagnostic never fails the session
        diag = margin_diagnostic(adapter, model, res["removal_order"])
    except Exception as exc:  # noqa: BLE001
        diag = {"error": f"{type(exc).__name__}: {exc}"}
    write_json(out / "response_preference_margin.json", diag)
    report["status"] = "COMPLETE" if report["init"]["status"] == "COMPLETE" else "INCOMPLETE"
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default="check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default=None)
    a = ap.parse_args(argv)
    status, out = Status(Path(a.status)), Path(a.out)
    Path(a.work).mkdir(parents=True, exist_ok=True)
    try:
        restored = restore(Path(a.resume), out) if a.resume else []
        status.mark("SELECTION_STARTED")
        rep = run(out, Path(a.work), a.device, status, a.run_id)
        rep.update(schema=SCHEMA, restored=restored, finished_utc=utc())
        write_json(out / "report.json", rep)
        status.mark("ALL_DONE" if rep["status"] == "COMPLETE" else "RUN_FAILED")
        return 0 if rep["status"] == "COMPLETE" else 1
    except Exception as exc:  # noqa: BLE001
        write_json(out / "error.json", {"error": f"{type(exc).__name__}: {exc}",
                                        "traceback": traceback.format_exc()[-8000:], "utc": utc()})
        status.mark("RUN_FAILED")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
