#!/usr/bin/env python3
"""FAA's initialization records: what makes one a legal training-pre initialization of its arm, and its adoption on
the dev box after the build session's closeout ($0).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/ffn_attention_allocation/inits.py adopt --run-id <faa_build run> [--evidence <dir>]
    ... inits.py check                 # every adopted record stands

A record is adopted (copied to ``logs/stages/stage-1/ffn_attention_allocation/inits/<arm>/init_record.json``, the
path the expected plan already names) only when `record_problems` finds nothing; the formal plan is then derived from
it (`depth_merge/plan.py --arm <arm> --init-record <adopted>`), and `plans.py formal-check` shows that it differs from
the expected plan in the initialization's identity alone.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.ffn_attention_allocation import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.ffn_attention_allocation.init_record/v1"
GATES = ("FFN@3072", "FFN@3840", "ATTENTION@16")


def adopted_path(arm: str) -> str:
    return C.rel(C.INITS / arm / "init_record.json")


@contextlib.contextmanager
def bound(root: Path = REPO):
    from stages.single_operator_budget import common as SC
    before = SC.bind(design=Path(root) / C.rel(C.DESIGN), logs=Path(root) / C.rel(C.LOGS),
                     structures=Path(root) / C.rel(C.STRUCTURES), selection=Path(root) / C.rel(C.SELECTION))
    try:
        yield SC
    finally:
        SC.restore(before)


def record_problems(arm: str, rec: dict, root: Path = REPO) -> list[str]:
    """Why ``rec`` is not a legal training-pre initialization of ``arm`` (empty when it is)."""
    if arm not in C.arm_names(root):
        return [f"{arm} is not an arm of this round"]
    bad = []
    if rec.get("schema") != SCHEMA or rec.get("status") != "COMPLETE" or rec.get("arm") != arm:
        return [f"the record is {rec.get('schema')} / {rec.get('status')} / {rec.get('arm')}, not a COMPLETE {SCHEMA} "
                f"of {arm}"]
    with bound(root) as SC:
        prod = SC.product_problems(rec, arm)
    bad += [f"{k}: {v}" for k, v in sorted(prod.items())]
    d = C.read_json(Path(root) / C.rel(C.DESIGN))
    st = C.read_json(Path(root) / C.rel(C.STRUCTURES))["arms"][arm]
    sel = C.read_json(Path(root) / C.rel(C.SELECTION))
    ck = rec.get("checkpoint") or {}
    if ck.get("geometry") != st["geometry"] or ck.get("num_parameters_counted") != st["num_parameters"]:
        bad.append(f"the checkpoint is {ck.get('geometry')} with {ck.get('num_parameters_counted')} parameters, not "
                   "structures.json's arm")
    if not ck.get("reload_forward_finite"):
        bad.append("the reloaded checkpoint's forward was not finite")
    rt = rec.get("root_teacher") or {}
    if (rt.get("root_teacher_id"), rt.get("root_teacher_sha256")) != (d["teacher"]["root_teacher_id"],
                                                                       d["teacher"]["root_teacher_sha256"]):
        bad.append(f"the root teacher is {rt.get('root_teacher_id')}, not the design's")
    g = rec.get("gates") or {}
    for name in GATES:
        if not (g.get(name) or {}).get("equal"):
            bad.append(f"gate {name} did not pass: {g.get(name)}")
    att = rec.get("attention") or {}
    want = C.sha256_text(json.dumps(sel["attention"]["arms"][arm]["query_heads"], sort_keys=True))
    if att.get("query_heads_sha256") != want or att.get("re_measured_equal") is not True:
        bad.append("the attention heads are not selection.json's, or the re-measured table did not reproduce them")
    if rec.get("selection_sha256") != C.sha256_file(Path(root) / C.rel(C.SELECTION)):
        bad.append("the record was built under another selection.json")
    if (rec.get("ffn") or {}).get("intermediate_size") != st["geometry"]["intermediate_size"]:
        bad.append("the FFN size is not the arm's")
    if not (rec.get("vllm_smoke") or {}).get("ok"):
        bad.append(f"the vLLM smoke check did not pass: {str(rec.get('vllm_smoke'))[:300]}")
    return bad


def evidence_of(run_id: str) -> Path:
    """The build session's secured evidence on the dev box (``<scr>/store/out``, the closeout's copy)."""
    store = Path(C.round_doc()["storage"]["local_store"]).expanduser()
    return store / run_id / "store" / "out"


def adopt(run_id: str, evidence: Path | None = None, root: Path = REPO) -> dict:
    ev = Path(evidence) if evidence else evidence_of(run_id)
    out = {}
    for arm in C.arm_names(root):
        p = ev / arm / "init_record.json"
        if not p.is_file():
            raise C.FAAError(f"{p} does not exist: the build session made no durable initialization of {arm}")
        rec = C.read_json(p)
        if rec.get("run_id") != run_id:
            raise C.FAAError(f"{p} names run {rec.get('run_id')}, not {run_id}")
        bad = record_problems(arm, rec, root)
        if bad:
            raise C.FAAError(f"{arm}: the init record is not legal: {bad}")
        dest = Path(root) / adopted_path(arm)
        if dest.is_file() and dest.read_bytes() != p.read_bytes():
            raise C.FAAError(f"{adopted_path(arm)} already holds another record: an adopted init is never replaced")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
        out[arm] = {"adopted": adopted_path(arm), "sha256": C.sha256_file(dest),
                    "model_safetensors_sha256": rec["checkpoint"]["files_sha256"]["model.safetensors"]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("adopt")
    s.add_argument("--run-id", required=True)
    s.add_argument("--evidence", default=None)
    sub.add_parser("check")
    a = ap.parse_args(argv)
    if a.cmd == "adopt":
        print(json.dumps(adopt(a.run_id, a.evidence), indent=1))
        return 0
    bad = {}
    for arm in C.arm_names():
        p = REPO / adopted_path(arm)
        bad[arm] = record_problems(arm, C.read_json(p)) if p.is_file() else ["not adopted yet (no build has run)"]
    print(json.dumps(bad, indent=1))
    return 0 if not any(bad.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
