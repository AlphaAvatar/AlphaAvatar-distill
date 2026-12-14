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
   teacher, checked (`tensor_check`), described, put on the relay and handed off (`driver.init_for`) -- before the
   search, so it never waits on it.
4. R-FL: the materialization and R's identity terms (`driver.identity_terms`); the import record's terms
   (`inherit.seed_problems`: the pod's execution, data and teacher are R's); R-FL's own journal seeded with the
   inherited rounds under R-FL's identity (`inherit.seed_journal`); `search.run(protect=...)`: the replay check under
   the protection, the fork round's choice re-scored bit for bit, rounds 14-20 scored; the init built, checked and
   made durable as U-FL-16's.
5. ``fl_selection.json`` and ``report.json`` (COMPLETE when both inits are COMPLETE and both checks pass),
   ``MARKER:ALL_DONE``.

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


def tensor_check(adapter, teacher_model, ckpt: Path, kept: list[int], reference_config_sha256: str | None = None) -> dict:
    """Every tensor of the saved init against its teacher tensor (block b <- teacher block kept[b], the embedding and
    the final norm; the head tied), compared byte for byte on the host; the endpoints named apart."""
    import torch
    from safetensors.torch import load_file
    student = load_file(str(Path(ckpt) / "model.safetensors"))
    teacher = {k: v for k, v in teacher_model.state_dict().items()}
    prefix = "model." if any(k.startswith("model.") for k in teacher) else ""
    n_teacher = len(adapter.blocks(teacher_model))

    def source(name: str) -> str:
        bare = name.removeprefix("model.")
        if bare.startswith("layers."):
            b, rest = bare.split(".", 2)[1:]
            return f"{prefix}layers.{kept[int(b)]}.{rest}"
        return f"{prefix}{bare}"
    mism, missing, by_block = [], [], {}
    for name, t in sorted(student.items()):
        src = source(name)
        if src not in teacher:
            missing.append(name)
            continue
        same = t.dtype == teacher[src].dtype and t.shape == teacher[src].shape and torch.equal(t, teacher[src].cpu())
        if not same:
            mism.append(name)
        if name.removeprefix("model.").startswith("layers."):
            b = int(name.removeprefix("model.").split(".")[1])
            by_block.setdefault(b, []).append(same)
    blocks = sorted(by_block)
    out = {"tensors": len(student), "equal": len(student) - len(mism) - len(missing), "mismatched": mism,
           "missing_in_teacher": missing, "mapping": [[b, int(kept[b])] for b in blocks],
           "blocks_verbatim": [b for b in blocks if all(by_block[b])],
           "endpoints": {"first": {"block": blocks[0], "teacher_block": int(kept[blocks[0]]),
                                   "verbatim": all(by_block[blocks[0]])} if blocks else None,
                         "last": {"block": blocks[-1], "teacher_block": int(kept[blocks[-1]]),
                                  "verbatim": all(by_block[blocks[-1]]),
                                  "is_teacher_last": int(kept[blocks[-1]]) == n_teacher - 1} if blocks else None},
           "head": "tied to the embedding (no lm_head tensor)" if not any("lm_head" in k for k in student) else "saved"}
    cfg = sha256_file(Path(ckpt) / "config.json")
    out["config_sha256"] = cfg
    if reference_config_sha256 is not None:
        out["config_is_reference"] = cfg == reference_config_sha256
    out["ok"] = (not mism and not missing and len(blocks) == len(kept) and blocks == list(range(len(kept)))
                 and out.get("config_is_reference", True))
    return out


def forward_check(adapter, teacher_model, ckpt: Path, kept: list[int], ids, device) -> dict:
    """The saved init's logits on ``ids`` against the teacher with the removed blocks bypassed (recorded)."""
    import torch
    from aadistill.initialization.statistics.contribution import bypassed_blocks
    from transformers import Qwen3ForCausalLM
    n = len(adapter.blocks(teacher_model))
    skip = frozenset(i for i in range(n) if i not in set(kept))
    #: the teacher's own class and loading terms (`teacher.load`: bf16, its attention implementation)
    attn = getattr(teacher_model.config, "_attn_implementation", None) or "sdpa"
    child = Qwen3ForCausalLM.from_pretrained(str(ckpt), dtype=torch.bfloat16, attn_implementation=attn).to(device).eval()
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        a = child(input_ids=x, use_cache=False).logits.float()
        with bypassed_blocks(teacher_model, skip):
            b = teacher_model(input_ids=x, use_cache=False).logits.float()
    d = (a - b).abs()
    del child
    return {"tokens": len(ids), "bitwise_equal": bool(torch.equal(a, b)), "max_abs_diff": float(d.max()),
            "reloaded": f"Qwen3ForCausalLM.from_pretrained(the saved init), bf16, attention {attn} (the teacher's)"}


def _check_for(arm, rec_status, out, work, adapter, model, kept, ref_cfg, ids, device) -> dict:
    """The checks of an init built in THIS attempt (its files are here); a takeover keeps the earlier record's."""
    p = out / "inits" / f"checks_{arm}.json"
    ckpt = Path(work) / "init" / arm
    if (ckpt / "model.safetensors").is_file():
        from stages.depth_margin_selection.driver import write_json
        doc = {"arm": arm, "tensors": tensor_check(adapter, model, ckpt, kept, ref_cfg)}
        try:
            doc["forward"] = forward_check(adapter, model, ckpt, kept, ids, device)
        except Exception as exc:                                         # noqa: BLE001  (recorded, not a gate)
            doc["forward"] = {"error": f"{type(exc).__name__}: {exc}"}
        write_json(p, doc)
        return doc
    if p.is_file():
        return json.loads(p.read_text())
    raise DMSError(f"{arm}: the init is {rec_status} from an earlier attempt and its checks were not secured")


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
    report["inits"][UFL] = DRV.init_for(UFL, sel, out, work, model, adapter, trec, run_id, status)
    report["checks"][UFL] = _check_for(UFL, report["inits"][UFL]["status"], out, work, adapter, model, sel["kept"],
                                       ref_cfg, probe_ids, device)
    status.mark(f"INIT_CHECKED_{UFL}")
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
    report["inits"][RFL] = DRV.init_for(RFL, search, out, work, model, adapter, trec, run_id, status)
    report["checks"][RFL] = _check_for(RFL, report["inits"][RFL]["status"], out, work, adapter, model, search["kept"],
                                       ref_cfg, probe_ids, device)
    status.mark(f"INIT_CHECKED_{RFL}")
    done = (all(report["inits"].get(a, {}).get("status") == "COMPLETE" for a in (UFL, RFL))
            and all(report["checks"][a]["tensors"]["ok"] for a in (UFL, RFL)))
    DRV.write_json(out / "fl_selection.json", report["selections"])
    report["status"] = "COMPLETE" if done else "INCOMPLETE"
    return report


def completion_problems(out: Path) -> dict:
    """What the session's closeout asks of the evidence (empty when complete): the report COMPLETE, both init records
    trainable (`inits.record_problems`), both tensor checks passed."""
    from stages.depth_margin_selection import inits as I
    bad = {}
    rep = Path(out) / "report.json"
    if not rep.is_file() or json.loads(rep.read_text()).get("status") != "COMPLETE":
        bad["report"] = "the driver's report is not COMPLETE"
    for arm in (UFL, RFL):
        p = Path(out) / "inits" / f"init_record_{arm}.json"
        probs = I.record_problems(arm, json.loads(p.read_text())) if p.is_file() else [f"no {p.name}"]
        c = Path(out) / "inits" / f"checks_{arm}.json"
        if not c.is_file() or not json.loads(c.read_text()).get("tensors", {}).get("ok"):
            probs = list(probs) + [f"{c.name}: the tensor check did not pass"]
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
