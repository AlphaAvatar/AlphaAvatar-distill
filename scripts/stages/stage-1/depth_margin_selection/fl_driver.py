#!/usr/bin/env python3
"""On-pod driver of the endpoint-preserving selection session (``dms_select_fl``): U-FL-16 and R-FL, each init
checked tensor by tensor against the teacher and persisted the moment it exists (maintainer brief 2026-12-14).

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1 /opt/train/bin/python \\
        scripts/stages/stage-1/depth_margin_selection/fl_driver.py --run-id <id> --out <evidence> --work <dir> \\
        --status <file> --device cuda [--resume <earlier attempt's secured evidence archive>]

Order (`fl_design.json :: order`), each step refusing before the expensive one after it:

1. ``--resume``: an earlier attempt's journals and init records into ``out`` (`driver.restore`, never over a file).
2. The data contract (`contract.require`), before any teacher is loaded; the teacher by its bytes (`teacher.load`).
3. U-FL-16: `depth_selection.uniform_endpoint_kept` (checked against the design's registered table), built from the
   teacher and CHECKED before anything leaves the pod (`secure_init`, `init_check.verify`: the expected tensors derived
   from the teacher both ways, bytes, block sources by content, endpoints, counted parameters, the reload by the
   teacher's class, the forward on the frozen probe under `init_check.FORWARD_RULE`); only a passed, bound check is
   put on the relay, handed off and marked COMPLETE. A U-FL-16 that is not COMPLETE stops the session before the paid
   search.
4. R-FL: the materialization and R's identity terms (`driver.identity_terms`); the import record's terms
   (`inherit.seed_problems`: the pod's execution, data and teacher are R's); R-FL's own journal seeded with the
   inherited rounds under R-FL's identity (`inherit.seed_journal`); `search.run(protect=...)`: the replay check under
   the protection, the fork round's choice re-scored bit for bit, rounds 14-20 scored; the init built, checked and
   made durable as U-FL-16's.
5. ``fl_selection.json`` and ``report.json`` (COMPLETE when both inits are COMPLETE with passed checks bound to them,
   `completion_problems`), ``MARKER:ALL_DONE``.

Nothing here trains, evaluates or reads eval-set-1.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_margin_selection.common import REPO, DMSError, canonical, design, rel, sha256_bytes, sha256_file  # noqa: E402

FL_DESIGN = REPO / "configs/stages/stage-1/depth_margin_selection/fl_design.json"
SCHEMA = "aadistill.stage1.depth_margin_selection.fl_selection_report/v1"
UFL, RFL = "depth_uniform_fl", "depth_margin_real_fl"
#: the files this session adds to the base search's bound code (the identity binds their bytes too)
FL_CODE = ("scripts/stages/stage-1/depth_margin_selection/inherit.py",
           "scripts/stages/stage-1/depth_margin_selection/fl_driver.py",
           "scripts/stages/stage-1/depth_margin_selection/init_check.py",
           "src/aadistill/initialization/planning/depth_selection.py")


def fl_design() -> dict:
    return json.loads(FL_DESIGN.read_text())


def fl_design_problems(root: Path = REPO) -> list[str]:
    """Why the FL design does not bind this tree (empty when it does): the base design's and the import record's
    bytes, the U-FL-16 derivation against the registered table, the protection against the endpoints."""
    from aadistill.initialization.planning.depth_selection import endpoint_layers, groups_of, uniform_endpoint_kept
    fd = json.loads((Path(root) / rel(FL_DESIGN)).read_text())
    d = json.loads((Path(root) / fd["base_design"]["path"]).read_text())
    bad = []
    if sha256_file(Path(root) / fd["base_design"]["path"]) != fd["base_design"]["sha256"]:
        bad.append("the base design is not the bytes the FL design binds")
    inh = fd["arms"][RFL]["inherits"]
    if sha256_file(Path(root) / inh["path"]) != inh["sha256"]:
        bad.append("the import record is not the bytes the FL design binds")
    n, k = int(d["selection"]["n_layers"]), int(d["selection"]["keep"])
    u = fd["arms"][UFL]
    kept = uniform_endpoint_kept(n, k)
    if kept != u["expected_kept"] or [x + 1 for x in kept] != u["expected_kept_1based"]:
        bad.append(f"the uniform selection {kept} is not the registered table")
    if [len(g) for g in groups_of(n, kept)] != u["expected_executions_per_block"]:
        bad.append("the uniform selection's executions are not the registered ones")
    if fd["arms"][RFL]["protect"] != list(endpoint_layers(n)):
        bad.append("R-FL's protection is not the endpoints")
    return bad


def uniform_selection(n_layers: int, keep: int) -> dict:
    """U-FL-16's selection record (`inits.state` reads ``identity_sha256`` and ``kept``)."""
    from aadistill.initialization.planning.depth_selection import uniform_endpoint_kept
    kept = uniform_endpoint_kept(n_layers, keep)
    body = {"method": "uniform_endpoint_v1", "n_layers": int(n_layers), "keep": int(keep), "kept": kept,
            "code_sha256": sha256_file(REPO / "src/aadistill/initialization/planning/depth_selection.py")}
    return {**body, "identity_sha256": sha256_bytes(canonical(body).encode())}


def fetch_init(rec: dict, src: dict, ckpt: Path, work: Path) -> dict:
    """The recorded init's verified relay copy into ``ckpt`` (a takeover that must check it again: P1-A3), each file
    re-hashed against the record."""
    import shutil
    from stages.teacher_parent_initialization import relay as RL
    tmp = Path(work) / "fetch" / rec["arm"]
    shutil.rmtree(tmp, ignore_errors=True)
    res = RL.run_online("get", {"record": src, "dest": str(tmp)}, timeout_s=3600)
    if res.get("verified") is not True:
        raise DMSError(f"{rec['arm']}: the relay copy could not be fetched: {str(res)[:300]}")
    ckpt.mkdir(parents=True, exist_ok=True)
    for n in ("model.safetensors", "config.json"):
        (tmp / "init" / n).replace(ckpt / n)
    from stages.depth_margin_selection import inits as I
    if not I.local_matches(rec, ckpt):
        raise DMSError(f"{rec['arm']}: the fetched files are not the recorded init")
    return {"from": res.get("from"), "files": res.get("files")}


def secure_init(arm, search, out, work, model, adapter, trec, run_id, status, *, ref_cfg, ids, device) -> dict:
    """Build (or take over), CHECK, and only then put, hand off and mark COMPLETE (maintainer review 2026-12-15,
    P1-A2): build -> the BUILT descriptor -> the full check (`init_check.verify`: tensors both ways, reload, forward on
    the frozen probe) bound to the record -> refused here, before any upload, when it does not pass -> the record
    carries the passed check -> put (verified by a fresh download) -> handoff -> COMPLETE.

    A takeover reuses a check document only when its binding is this record's (artifact, teacher, kept blocks,
    selection identity, the check's code, the probe); otherwise it checks again -- from this pod's files when they are
    the record's, else from the verified relay copy (fetched and re-hashed), and rebuilds only a BUILT init that is
    nowhere else (P1-A3)."""
    from stages.depth_margin_selection import init_check as IC
    from stages.depth_margin_selection import inits as I
    p = out / "inits" / f"init_record_{arm}.json"
    cp = out / "inits" / f"checks_{arm}.json"
    ckpt = Path(work) / "init" / arm
    rec = json.loads(p.read_text()) if p.is_file() else None
    st = I.state(rec, search)
    seed = int(design()["selection"]["init_seed"])
    if st in ("none", "other"):
        I.build(adapter, model, search["kept"], ckpt, seed=seed)
        rec = I.describe(arm, search, ckpt, trec, adapter)
        I.write(p, rec)                                                  #: the descriptor before the risky step
        status.mark(f"INIT_BUILT_{arm}")
    ids_sha = sha256_bytes(canonical(list(map(int, ids))).encode())
    bind = IC.binding(rec, ids_sha, IC.code_identity())
    doc = json.loads(cp.read_text()) if cp.is_file() else None
    reuse = bool(doc) and doc.get("binding") == bind and doc.get("binding_sha256") == IC.binding_sha256(bind)
    fetched = None
    if not reuse:
        if not I.local_matches(rec, ckpt):
            src = (rec.get("relay") or {}).get("init")
            src = src if (src or {}).get("verified") is True else I.relay_holds(rec)
            if src is not None:
                fetched = fetch_init(rec, src, ckpt, Path(work))
                status.mark(f"INIT_FETCHED_{arm}")
            elif rec["status"] == "BUILT":
                I.build(adapter, model, search["kept"], ckpt, seed=seed)
                if not I.local_matches(rec, ckpt):
                    raise DMSError(f"{arm}: the rebuilt init is not the recorded one")
            else:
                raise DMSError(f"{arm}: the init is {rec['status']} but neither here nor on the relay")
        doc = IC.verify(adapter, model, ckpt, search["kept"], rec=rec, reference_config_sha256=ref_cfg, ids=ids,
                        device=device)
        if fetched:
            doc["checked_from"] = {"relay_copy": fetched}
        IC.write_doc(cp, doc)
    if not doc.get("ok"):
        status.mark(f"INIT_CHECK_FAILED_{arm}")
        raise DMSError(f"{arm}: the init check did not pass ({cp.name}); nothing handed off: "
                       f"{IC.document_problems(doc, rec)}")
    status.mark(f"INIT_CHECKED_{arm}")
    rec["checks"] = {"path": f"inits/{cp.name}", "sha256": sha256_file(cp), "binding": doc["binding"],
                     "binding_sha256": doc["binding_sha256"], "ok": True}
    I.write(p, rec)
    if rec["status"] == "BUILT":
        if not I.local_matches(rec, ckpt):
            held = I.relay_holds(rec)                  #: an upload that finished before the attempt was lost
            if held is None:
                raise DMSError(f"{arm}: a BUILT init with a passed check is neither here nor on the relay")
            rec["relay"]["init"], rec["status"] = held, "ON_RELAY"
            I.write(p, rec)
            status.mark(f"INIT_RECOVERED_ON_RELAY_{arm}")
        else:
            rec["relay"]["init"] = I.put(rec, ckpt, Path(work), run_id)
            rec["status"] = "ON_RELAY"
            I.write(p, rec)
            status.mark(f"INIT_ON_RELAY_{arm}")
    if rec["status"] != "COMPLETE":
        rec["relay"]["init"]["handoff"] = I.hand_off(rec, Path(work), run_id)
        if rec["relay"]["init"]["handoff"].get("verified") is True:
            rec["status"] = "COMPLETE"
        I.write(p, rec)
    return {"status": rec["status"], "reused": st != "none", "check_reused": reuse, "record": str(p)}


def run(out: Path, work: Path, device: str, status, run_id: str) -> dict:
    from aadistill.initialization.adapters import register_builtin_adapters
    from aadistill.initialization.specs.arch import get_adapter
    from stages.depth_margin_selection import contract as C
    from stages.depth_margin_selection import driver as DRV
    from stages.depth_margin_selection import inherit as INH
    from stages.depth_margin_selection import rows as R
    from stages.depth_margin_selection import search as S
    from stages.depth_margin_selection import teacher as T
    from stages.depth_margin_selection.pairs import load_items
    bad = fl_design_problems()
    if bad:
        raise DMSError(f"the FL design does not bind this tree: {bad}")
    d, fd = design(), fl_design()
    n, keep = int(d["selection"]["n_layers"]), int(d["selection"]["keep"])
    r_rec = json.loads((REPO / rel(INH.R_INIT_RECORD)).read_text())
    ref_cfg = r_rec["checkpoint"]["files_sha256"]["config.json"]
    fz = DRV.frozen_path(d)
    C.require(load_items(), fz)                                          #: 2. before any teacher is loaded
    register_builtin_adapters()
    adapter = get_adapter("qwen3")
    model, trec = T.load(device)
    status.mark("TEACHER_LOADED")
    items, specs, coef, w, summary = R.materialize(fz, formal=True)
    DRV.write_json(out / "materialization.json", summary)
    probe_ids = list(specs[0].ids)
    report = {"schema": SCHEMA, "run_id": run_id, "teacher": trec, "selections": {}, "inits": {}, "checks": {}}
    #: 3. U-FL-16
    sel = uniform_selection(n, keep)
    if sel["kept"] != fd["arms"][UFL]["expected_kept"]:
        raise DMSError(f"U-FL-16 derives {sel['kept']}, not the registered table")
    report["selections"][UFL] = sel
    report["inits"][UFL] = secure_init(UFL, sel, out, work, model, adapter, trec, run_id, status, ref_cfg=ref_cfg,
                                       ids=probe_ids, device=device)
    if report["inits"][UFL]["status"] != "COMPLETE":                     #: no paid search after a failed U-FL-16
        raise DMSError(f"U-FL-16's init is {report['inits'][UFL]['status']}, not COMPLETE: the search does not start")
    #: 4. R-FL
    imp_p = REPO / fd["arms"][RFL]["inherits"]["path"]
    imp = json.loads(imp_p.read_text())
    terms = DRV.identity_terms(summary, trec, device, d)
    terms["code"] = {**terms["code"], **{p: sha256_file(REPO / p) for p in FL_CODE}}
    why = INH.seed_problems(terms, imp)
    if why:
        raise DMSError(f"R's rounds may not be imported on this pod: {why}")
    ident = S.identity("real", INH.identity_terms(terms, imp, sha256_file(imp_p)))
    j = out / "journals" / "journal_real_fl.json"
    j.parent.mkdir(parents=True, exist_ok=True)
    status.mark(f"JOURNAL_{INH.seed_journal(j, ident, imp).upper()}")
    scorer = S.MarginScorer(adapter, model, specs, coef, chunk=int(d["selection"]["head_chunk"]),
                            max_length=int(d["calibration"]["forward_context"]["sequence_length"]))
    res = S.run(scorer, "real", j, ident, keep=keep, protect=imp["protect"],
                on_round=lambda r: status.mark(f"ROUND_real_fl_{r['round']}"))
    status.mark("FORK_ANCHOR_REPRODUCED")
    search = {**res, "identity_sha256": ident["identity_sha256"],
              "journal": rel(j) if j.is_relative_to(REPO) else str(j), "journal_sha256": sha256_file(j),
              "inherited": {"import_record": {"path": rel(imp_p), "sha256": sha256_file(imp_p)},
                            "rounds": len(imp["rounds"]), "fork_round": imp["fork_round"]}}
    report["selections"][RFL] = {k: search[k] for k in ("kept", "removal_order", "protect", "rounds_resumed",
                                                         "resume_anchor", "identity_sha256", "journal_sha256",
                                                         "inherited")}
    report["inits"][RFL] = secure_init(RFL, search, out, work, model, adapter, trec, run_id, status, ref_cfg=ref_cfg,
                                       ids=probe_ids, device=device)
    report["checks"] = {a: check_summary(out, a) for a in (UFL, RFL)}
    done = not completion_problems(out, require_report=False)
    DRV.write_json(out / "fl_selection.json", report["selections"])
    report["status"] = "COMPLETE" if done else "INCOMPLETE"
    return report


def check_summary(out: Path, arm: str) -> dict:
    c = json.loads((Path(out) / "inits" / f"checks_{arm}.json").read_text())
    t, r, f = c["tensors"], c["reload"], c["forward"]
    return {"ok": c["ok"], "binding_sha256": c["binding_sha256"], "tensors": {k: t[k] for k in (
                "ok", "tensors_expected", "tensors_in_file", "equal", "mapping_ok", "endpoints_ok", "parameters")},
            "reload": {k: r.get(k) for k in ("ok", "parameters_loaded", "loading_info")},
            "forward": {k: f.get(k) for k in ("ok", "rule", "tokens", "bitwise_equal", "max_abs_diff")}}


def completion_problems(out: Path, require_report: bool = True) -> dict:
    """What the session's closeout asks of the evidence (empty when complete): the report COMPLETE, both init records
    trainable (`inits.record_problems`), each carrying a passed check bound to it (`init_check.record_check_problems`)
    and its check document the same passed, bound check (`init_check.document_problems`, the file's sha256 the
    record's) -- the binding re-derived here from the record, never taken from the document."""
    from stages.depth_margin_selection import init_check as IC
    from stages.depth_margin_selection import inits as I
    bad = {}
    rep = Path(out) / "report.json"
    if require_report and (not rep.is_file() or json.loads(rep.read_text()).get("status") != "COMPLETE"):
        bad["report"] = "the driver's report is not COMPLETE"
    for arm in (UFL, RFL):
        p = Path(out) / "inits" / f"init_record_{arm}.json"
        if not p.is_file():
            bad[f"init:{arm}"] = [f"no {p.name}"]
            continue
        rec = json.loads(p.read_text())
        probs = list(I.record_problems(arm, rec)) + IC.record_check_problems(rec)
        c = Path(out) / "inits" / f"checks_{arm}.json"
        doc = json.loads(c.read_text()) if c.is_file() else None
        probs += [f"{c.name}: {x}" for x in IC.document_problems(doc, rec)]
        if doc is not None and sha256_file(c) != (rec.get("checks") or {}).get("sha256"):
            probs.append(f"{c.name} is not the check the record names")
        if doc is not None and doc.get("binding") != (rec.get("checks") or {}).get("binding"):
            probs.append(f"{c.name}'s binding is not the record's")
        if probs:
            bad[f"init:{arm}"] = probs
    return bad


def main(argv=None) -> int:
    from stages.depth_margin_selection.driver import Status, restore, write_json
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default="check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default=None)
    a = ap.parse_args(argv)
    status, out = Status(Path(a.status)), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        if a.resume:
            write_json(out / "restored.json", {"from": a.resume, "files": restore(Path(a.resume), out)})
        rep = run(out, Path(a.work), a.device, status, a.run_id)
        write_json(out / "report.json", rep)
        status.mark("ALL_DONE" if rep["status"] == "COMPLETE" else "RUN_FAILED")
        return 0 if rep["status"] == "COMPLETE" else 1
    except Exception as exc:                                             # noqa: BLE001
        write_json(out / "failure.json", {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        status.mark("RUN_FAILED")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
