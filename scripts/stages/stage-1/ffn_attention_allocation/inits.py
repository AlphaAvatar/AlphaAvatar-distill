#!/usr/bin/env python3
"""FAA's initialization records: what makes one a legal training-pre initialization of its arm, and its adoption on
the dev box after the build session's closeout ($0).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/ffn_attention_allocation/inits.py adopt --run-id <faa_build run> [--evidence <dir|archive>]
    ... inits.py check                 # every adopted record stands

An arm is adopted -- its init record and its vLLM smoke record copied to
``logs/stages/stage-1/ffn_attention_allocation/inits/<arm>/`` (the path the expected plan already names) -- only when
`record_problems` finds nothing. ``--evidence`` is the final build attempt's secured evidence: a directory
(``<scr>/store/out``) or the staged resume archive of it (a ``.tgz``, read into a temporary directory). An arm a
TAKEN-OVER earlier attempt built keeps that attempt's run id: it is adopted only when that run is in the final
report's attempt chain and the record is byte-identical to that run's own secured copy (`provenance_problems`).
Adoption writes every arm or none: all are checked first, an existing different record refuses, and a write that
fails half way is undone, so no half-adopted state is left. The formal plan is then derived from the adopted record
(`depth_merge/plan.py --arm <arm> --init-record <adopted> --write`) and `plans.py formal-check` shows it differs from
the expected plan in the initialization's identity alone.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.ffn_attention_allocation import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.ffn_attention_allocation.init_record/v1"
GATES = ("FFN@3072", "FFN@3840", "ATTENTION@16")
SMOKE = "vllm_smoke.json"


def adopted_path(arm: str) -> str:
    return C.rel(C.INITS / arm / "init_record.json")


def adopted_smoke_path(arm: str) -> str:
    return C.rel(C.INITS / arm / SMOKE)


@contextlib.contextmanager
def bound(root: Path = REPO):
    from stages.single_operator_budget import common as SC
    before = SC.bind(design=Path(root) / C.rel(C.DESIGN), logs=Path(root) / C.rel(C.LOGS),
                     structures=Path(root) / C.rel(C.STRUCTURES), selection=Path(root) / C.rel(C.SELECTION))
    try:
        yield SC
    finally:
        SC.restore(before)


def record_problems(arm: str, rec: dict, root: Path = REPO, smoke: dict | None = None) -> list[str]:
    """Why ``rec`` is not a legal training-pre initialization of ``arm`` (empty when it is). ``smoke``: its vLLM smoke
    record; None reads the adopted one beside the adopted init record (the plan derivation's case)."""
    from stages.ffn_attention_allocation import build_driver as BD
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
    if smoke is None:
        p = Path(root) / adopted_smoke_path(arm)
        smoke = C.read_json(p) if p.is_file() else None
    bad += [f"vLLM smoke: {b}" for b in BD.smoke_problems(smoke, rec, int(d["evaluation"]["protocol"]["context"]["tokens"]))]
    return bad


@contextlib.contextmanager
def evidence_root(evidence: Path):
    """The evidence as a directory: itself, or a staged archive (``.tgz``) read into a temporary one."""
    p = Path(evidence).expanduser()
    if p.is_dir():
        yield p
        return
    if not p.is_file():
        raise C.FAAError(f"{p} is neither the secured evidence directory nor its archive")
    with tempfile.TemporaryDirectory(prefix="faa_adopt_") as tmp:
        with tarfile.open(p) as t:
            t.extractall(tmp, filter="data")
        yield Path(tmp)


def secured_copies(run_id: str, arm: str, root: Path = REPO) -> list[Path]:
    """Where an earlier attempt's own record of ``arm`` is kept on the dev box: its committed evidence, its secured
    store."""
    store = Path(C.round_doc(root)["storage"]["local_store"]).expanduser()
    return [p for p in (Path(root) / C.rel(C.LOGS) / "runs" / run_id / "evidence" / arm / "init_record.json",
                        store / run_id / "store" / "out" / arm / "init_record.json") if p.is_file()]


def provenance_problems(arm: str, raw: bytes, final_run: str, chain: list[str], root: Path = REPO) -> list[str]:
    """A record built by an EARLIER attempt (a takeover): its run is in the final attempt's chain and its bytes are
    that run's own secured copy; a record of the final attempt itself is its own source."""
    rid = json.loads(raw).get("run_id")
    if rid == final_run:
        return []
    if rid not in chain:
        return [f"{arm}'s record was built by {rid}, which is not in {final_run}'s attempt chain {chain}"]
    copies = secured_copies(rid, arm, root)
    if not copies:
        return [f"no secured copy of {rid}'s {arm} init record on the dev box to check the takeover against"]
    if any(c.read_bytes() != raw for c in copies):
        return [f"{arm}'s record differs from {rid}'s own secured copy"]
    return []


def adopt(run_id: str, evidence: Path | None = None, root: Path = REPO) -> dict:
    """Every arm adopted, or none (module docstring)."""
    store = Path(C.round_doc(root)["storage"]["local_store"]).expanduser()
    ev = Path(evidence) if evidence else store / run_id / "store" / "out"
    staged, problems = {}, {}
    with evidence_root(ev) as er:
        rep = C.read_json(er / "report.json") if (er / "report.json").is_file() else {}
        if rep.get("run_id") != run_id or rep.get("status") != "COMPLETE":
            raise C.FAAError(f"{ev}: the report is {rep.get('run_id')} / {rep.get('status')}, not {run_id} COMPLETE")
        chain = list(rep.get("attempt_chain") or [])
        for arm in C.arm_names(root):
            rp, sp = er / arm / "init_record.json", er / arm / "checks" / SMOKE
            if not rp.is_file():
                problems[arm] = [f"no {arm}/init_record.json in the evidence"]
                continue
            raw = rp.read_bytes()
            smoke_raw = sp.read_bytes() if sp.is_file() else None
            bad = record_problems(arm, json.loads(raw), root, smoke=json.loads(smoke_raw) if smoke_raw else None)
            bad += provenance_problems(arm, raw, run_id, chain, root)
            if bad:
                problems[arm] = bad
            staged[arm] = {adopted_path(arm): raw, adopted_smoke_path(arm): smoke_raw}
    if problems:
        raise C.FAAError(f"nothing adopted: {problems}")
    for files in staged.values():
        for rel, raw in files.items():
            dest = Path(root) / rel
            if dest.is_file() and dest.read_bytes() != raw:
                raise C.FAAError(f"nothing adopted: {rel} already holds another record (an adopted init is never "
                                 "replaced)")
    written, out = [], {}
    try:
        for arm, files in staged.items():
            for rel, raw in files.items():
                dest = Path(root) / rel
                if dest.is_file():
                    continue                       #: the same bytes, adopted before
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name("." + dest.name + ".partial")
                tmp.write_bytes(raw)
                os.replace(tmp, dest)
                written.append(dest)
            rec = json.loads(files[adopted_path(arm)])
            out[arm] = {"adopted": adopted_path(arm), "sha256": C.sha256_file(Path(root) / adopted_path(arm)),
                        "built_by": rec["run_id"], "model_safetensors_sha256": rec["checkpoint"]["files_sha256"][
                            "model.safetensors"], "smoke": adopted_smoke_path(arm)}
    except BaseException:
        for dest in written:                       #: undo this call's writes: never a half-adopted state
            dest.unlink(missing_ok=True)
        raise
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
