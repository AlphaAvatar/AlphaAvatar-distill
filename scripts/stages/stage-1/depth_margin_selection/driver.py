#!/usr/bin/env python3
"""On-pod driver of the selection session (``dms_select``): both greedy 36 -> 16 searches and both initializations,
each product persisted the moment it exists and reused on a takeover.

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1 /opt/train/bin/python \\
        scripts/stages/stage-1/depth_margin_selection/driver.py --run-id <id> --out <evidence> --work <dir> \\
        --status <file> --device cuda [--resume <earlier attempt's secured evidence archive>]

Order, each step refusing before the expensive one after it:

1. ``--resume``: an earlier attempt's journals and init records copied into ``out`` (never over a file).
2. The data contract (`contract.require`): APPROVED by the maintainer, naming this frozen pair set by sha256, every
   one of the 558 turns ready under the full set's weights. Refused here, before any teacher is loaded: no partial
   set is ever searched, and no flag lets one through.
3. The teacher actually staged (`teacher.load`: every shard and config / tokenizer file against the pinned identity;
   bf16, SDPA attention, no cache).
4. The materialization (`rows.materialize(formal=True)`): D's packing identity and counts, every turn's responses.
5. Per objective (``real`` then ``grad``): the search's identity (`identity_terms`: data, teacher, code, execution),
   its journal (`search.run`: every committed round persisted; a restart replays the journal of the same identity
   after the greedy-rule check and continues).
6. Per arm: the initialization (`inits`): reused when the secured record is COMPLETE for this search; otherwise
   built from the teacher (only when its weights are not already on this pod), described BEFORE the upload, put on
   the relay with a verified download, handed off; the record is COMPLETE only then.
7. ``selection.json`` and ``report.json`` (COMPLETE when both inits are), ``MARKER:ALL_DONE``.

Nothing here trains, evaluates or touches eval-set-1.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import tarfile
import time
import traceback
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_margin_selection.common import REPO, DMSError, design, rel, sha256_file  # noqa: E402

SCHEMA = "aadistill.stage1.depth_margin_selection.selection_report/v1"
#: every file whose code decides a score, a choice or an initialization (the search identity binds their bytes)
CODE = ("src/aadistill/initialization/statistics/response_margin.py",
        "src/aadistill/initialization/statistics/contribution.py",
        "src/aadistill/initialization/statistics/layer_importance.py",
        "src/aadistill/initialization/adapters/qwen3.py",
        "src/aadistill/initialization/specs/arch.py",
        "src/aadistill/initialization/calibration/packing.py",
        "src/aadistill/initialization/calibration/items.py",
        "src/aadistill/initialization/scoring/positions.py",
        "src/aadistill/initialization/planning/frozen_mapping.py",
        "scripts/stages/stage-1/depth_margin_selection/rows.py",
        "scripts/stages/stage-1/depth_margin_selection/search.py",
        "scripts/stages/stage-1/depth_margin_selection/contract.py",
        "scripts/stages/stage-1/depth_margin_selection/inits.py",
        "scripts/stages/stage-1/depth_margin_selection/teacher.py",
        "scripts/stages/stage-1/depth_margin_selection/driver.py")
ORDER = ("real", "grad")


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Status:
    def __init__(self, path: Path):
        self.path = Path(path)

    def mark(self, m: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(f"{utc()} MARKER:{m}\n")
        print(f"MARKER:{m}", flush=True)


def write_json(p: Path, doc: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + p.name + ".partial")
    tmp.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    tmp.replace(p)


def restore(src: Path, out: Path) -> list[str]:
    """An earlier attempt's secured journals and init records into ``out`` (never over a file)."""
    src = Path(src)
    if src.is_file():
        tmp = out.parent / "resume_extract"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        with tarfile.open(src) as t:
            t.extractall(tmp, filter="data")
        src = tmp
    got = []
    for pat in ("journals/*.json", "inits/*.json"):
        for p in sorted(src.rglob(pat)):
            dest = out / p.parent.name / p.name
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dest)
                got.append(f"{p.parent.name}/{p.name}")
    return got


def frozen_path(d: dict | None = None) -> Path | None:
    from stages.depth_margin_selection import contract as C
    fz = C.load().get("frozen") or {}
    return REPO / fz["path"] if fz.get("path") else None


def identity_terms(summary: dict, teacher: dict, device: str, d: dict) -> dict:
    """What every journal round is bound to: the data (contract, frozen set, weights, calibration, packing), the
    teacher as loaded, the code's bytes and the execution conditions."""
    import torch
    import transformers
    from stages.depth_margin_selection import contract as C
    sel = d["selection"]
    fz = frozen_path(d)
    return {"data": {"contract_sha256": sha256_file(C.CONTRACT), "frozen_sha256": sha256_file(fz),
                     "weights_sha256": summary["weights_sha256"], "items_sha256": d["calibration"]["items_sha256"],
                     "packing_identity": summary["packing"]["packing_identity"]},
            "teacher": {k: teacher[k] for k in ("root_teacher_id", "root_teacher_sha256", "files_sha256")},
            "code": {p: sha256_file(REPO / p) for p in CODE},
            "execution": {"torch": torch.__version__, "transformers": transformers.__version__,
                          "dtype": "bfloat16", "attention": teacher["loaded"]["attention"],
                          "device": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else "cpu",
                          "python": platform.python_version(), "head_chunk": int(sel["head_chunk"]),
                          "max_length": int(d["calibration"]["forward_context"]["sequence_length"]),
                          "grad_checkpoint": True, "keep": int(sel["keep"])}}


def pair_type_groups(items: list[dict], frozen: Path) -> dict[str, set[int]]:
    """Item index -> its pair's type (correct_vs_wrong, wrong_vs_wrong, ...), from the frozen pair set."""
    from stages.depth_margin_selection.pairs import load as load_pairs
    pairs = load_pairs(frozen)
    groups: dict[str, set[int]] = {}
    for i, it in enumerate(items):
        t = (pairs[it["item_id"]].get("pair") or {}).get("type")
        if not t:
            raise DMSError(f"{it['item_id']}: a pair without a type")
        groups.setdefault(t, set()).add(i)
    return groups


def run(out: Path, work: Path, device: str, status: Status, run_id: str) -> dict:
    from aadistill.initialization.adapters import register_builtin_adapters
    from aadistill.initialization.specs.arch import get_adapter
    from stages.depth_margin_selection import contract as C
    from stages.depth_margin_selection import inits as I
    from stages.depth_margin_selection import rows as R
    from stages.depth_margin_selection import search as S
    from stages.depth_margin_selection import teacher as T
    from stages.depth_margin_selection.pairs import load_items
    d = design()
    fz = frozen_path(d)
    C.require(load_items(), fz)                                  #: 2. before any teacher is loaded
    register_builtin_adapters()
    adapter = get_adapter("qwen3")
    model, trec = T.load(device)                                 #: 3.
    status.mark("TEACHER_LOADED")
    items, specs, coef, w, summary = R.materialize(fz, formal=True)  #: 4.
    write_json(out / "materialization.json", summary)
    terms = identity_terms(summary, trec, device, d)
    scorer = S.MarginScorer(adapter, model, specs, coef, chunk=int(d["selection"]["head_chunk"]),
                            max_length=int(d["calibration"]["forward_context"]["sequence_length"]))
    groups = pair_type_groups(items, fz)
    #: the RESPONSE PREFERENCE MARGIN by pair type (reported apart; never read as a correct-answer margin)
    report = {"run_id": run_id, "teacher": trec, "searches": {}, "inits": {},
              "response_preference_margin": {"metric": "response preference margin (dms_pref@v1 pairs)",
                                             "turns_by_type": {g: len(v) for g, v in groups.items()},
                                             "full": scorer.objective_by(groups)}}
    for objective in ORDER:                                      #: 5.
        ident = S.identity(objective, terms)
        j = out / "journals" / f"journal_{objective}.json"
        j.parent.mkdir(parents=True, exist_ok=True)
        res = S.run(scorer, objective, j, ident, keep=int(d["selection"]["keep"]),
                    on_round=lambda r, _o=objective: status.mark(f"ROUND_{_o}_{r['round']}"))
        arm = d["selection"]["arms_by_objective"][objective]
        search = {**res, "identity_sha256": ident["identity_sha256"], "journal": rel(j) if j.is_relative_to(REPO)
                  else str(j), "journal_sha256": sha256_file(j)}
        report["searches"][objective] = {"arm": arm, "kept": res["kept"], "removal_order": res["removal_order"],
                                         "rounds_resumed": res["rounds_resumed"], "resume_anchor": res["resume_anchor"]}
        report["response_preference_margin"][objective] = scorer.objective_by(groups,
                                                                              frozenset(res["removal_order"]))
        report["inits"][arm] = init_for(arm, search, out, work, model, adapter, trec, run_id, status)  #: 6.
    done = all(v["status"] == "COMPLETE" for v in report["inits"].values()) and len(report["inits"]) == 2
    write_json(out / "selection.json", {k: report["searches"][k] for k in ORDER})
    write_json(out / "response_preference_margin.json", report["response_preference_margin"])
    report["status"] = "COMPLETE" if done else "INCOMPLETE"
    return report


def init_for(arm, search, out, work, model, adapter, trec, run_id, status) -> dict:
    from stages.depth_margin_selection import inits as I
    p = out / "inits" / f"init_record_{arm}.json"
    rec = json.loads(p.read_text()) if p.is_file() else None
    st = I.state(rec, search)
    ckpt = Path(work) / "init" / arm
    if st == "complete":
        return {"status": "COMPLETE", "reused": True, "record": str(p)}
    if st in ("none", "other"):
        I.build(adapter, model, search["kept"], ckpt, seed=int(design()["selection"]["init_seed"]))
        rec = I.describe(arm, search, ckpt, trec, adapter)
        I.write(p, rec)                                          #: the descriptor before the risky step
        status.mark(f"INIT_BUILT_{arm}")
    elif st == "built" and not I.local_matches(rec, ckpt):
        held = I.relay_holds(rec)                         #: an upload that finished before the attempt was lost
        if held is not None:
            rec["relay"]["init"] = held
            rec["status"] = "ON_RELAY"
            I.write(p, rec)
            status.mark(f"INIT_RECOVERED_ON_RELAY_{arm}")
        else:
            I.build(adapter, model, search["kept"], ckpt, seed=int(design()["selection"]["init_seed"]))
            if not I.local_matches(rec, ckpt):
                raise DMSError(f"{arm}: the rebuilt init is not the recorded one")
    if rec["status"] == "BUILT":
        rec["relay"]["init"] = I.put(rec, ckpt, Path(work), run_id)
        rec["status"] = "ON_RELAY"
        I.write(p, rec)
        status.mark(f"INIT_ON_RELAY_{arm}")
    rec["relay"]["init"]["handoff"] = I.hand_off(rec, Path(work), run_id)
    if rec["relay"]["init"]["handoff"].get("verified") is True:
        rec["status"] = "COMPLETE"
    I.write(p, rec)
    return {"status": rec["status"], "reused": st != "none", "record": str(p)}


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
