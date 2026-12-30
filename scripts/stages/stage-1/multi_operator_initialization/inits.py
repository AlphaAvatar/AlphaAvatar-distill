#!/usr/bin/env python3
"""The hybrid's untrained initialization record ($0, dev box): where it is adopted, what a legal one binds, and its
adoption from a prep session's secured evidence.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/inits.py {check|adopt --run-id <moi_prep run>}

A legal record (`record_problems`) is COMPLETE and names the hybrid; its root teacher is the design's; its checkpoint
is ONE safetensors shard of the 22 kept blocks as a stock Qwen3 (the names a recurrent model of those blocks loads)
whose geometry and parameter count are ``structure.json``'s final; it was built from THIS tree's selection and
structure (their sha256); its execution binds the design's recurrent config and schedule exactly; the width step's
parameter count is the structure's intermediate (counted on the built model, never saved); every equality gate against
FAA's untrained Q24 init passed (the kept blocks' attention, the Q24 neurons inside the FFN, the embedding and final
norm); the reloaded recurrent model's forward is finite; the vLLM smoke check (with the recurrent plugin) passed at the
formal context; the weights, config and mapping are on the relay, re-downloaded and re-hashed. Nothing is ever replaced
once adopted.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.multi_operator_initialization.init_record/v1"
EXECUTION_KEYS = ("layer_to_block", "root_layer_of_layer", "n_logical_layers", "n_parameter_blocks")
GATES = ("attention_equals_q24", "q24_neurons_equal_q24", "outside_blocks_equal_q24")


def adopted_path(arm: str) -> str:
    return C.rel(C.INITS / arm / "init_record.json")


def design_execution(d: dict, arm: str, root: Path = C.REPO) -> tuple[dict, dict]:
    """The recurrent config (path, sha256) and execution the design fixes for ``arm``, each checked against the files:
    the config's bytes, and the structure's schedule (`structure.py`; a round-2 arm's: `round2.design_execution`)."""
    from stages.multi_operator_initialization import round2 as R2
    if R2.is_arm(arm, root):
        return R2.design_execution(d, arm, root)
    ex = (d["arms"].get(arm) or {}).get("execution") or {}
    ref = ex.get("recurrent_config") or {}
    p = Path(root) / str(ref.get("path"))
    if not p.is_file() or C.sha256_file(p) != ref.get("sha256"):
        raise C.MOIError(f"{arm}: {ref.get('path')} is not the recurrent config the design binds")
    dep = C.read_json(Path(root) / C.rel(C.STRUCTURE))["hybrid"]["depth"]
    if list(ex.get("layer_to_block") or []) != list(dep["layer_to_block"]):
        raise C.MOIError(f"{arm}: the design's schedule is not structure.json's")
    return {"path": ref["path"], "sha256": ref["sha256"]}, {k: dep[k] for k in EXECUTION_KEYS}


def record_problems(arm: str, rec: dict, root: Path = C.REPO, *, smoke: dict | None = None) -> list[str]:
    """Why ``rec`` is not a legal adopted init of ``arm`` (module docstring; a round-2 arm's:
    `round2.record_problems`); empty when it is."""
    from stages.multi_operator_initialization import round2 as R2
    if R2.is_arm(arm, root):
        return R2.record_problems(arm, rec, root, smoke=smoke)
    bad = []
    if rec.get("schema") != SCHEMA or rec.get("status") != "COMPLETE" or rec.get("arm") != arm:
        return [f"not a COMPLETE {SCHEMA} record of {arm}"]
    d = C.read_json(Path(root) / C.rel(C.DESIGN))
    st = C.read_json(Path(root) / C.rel(C.STRUCTURE))["hybrid"]
    t = d["teacher"]
    if (rec.get("root_teacher") or {}).get("root_teacher_id") != t["root_teacher_id"] or \
            (rec.get("root_teacher") or {}).get("root_teacher_sha256") != t["root_teacher_sha256"]:
        bad.append("another root teacher")
    for key, path in (("selection_sha256", C.SELECTION), ("structure_sha256", C.STRUCTURE),
                      ("round_sha256", C.ROUND)):
        if rec.get(key) != C.sha256_file(Path(root) / C.rel(path)):
            bad.append(f"built under another {C.rel(path)}")
    ck = rec.get("checkpoint") or {}
    files = ck.get("files_sha256") or {}
    if set(files) != {"model.safetensors", "config.json"} or len(ck.get("shards") or []) != 1:
        bad.append("the checkpoint is not one safetensors shard and its config")
    g = st["final"]["geometry"]
    want_geo = {k: v for k, v in g.items() if k != "num_parameter_blocks"} | {"num_hidden_layers": g["num_parameter_blocks"]}
    if ck.get("geometry") != want_geo:
        bad.append(f"the checkpoint's geometry {ck.get('geometry')} is not the structure's blocks {want_geo}")
    if ck.get("num_parameters") != st["final"]["num_parameters"]:
        bad.append(f"{ck.get('num_parameters')} parameters, the structure's final is {st['final']['num_parameters']}")
    if (rec.get("intermediate") or {}).get("num_parameters") != st["intermediate"]["num_parameters"] or \
            (rec.get("intermediate") or {}).get("persisted") is not False:
        bad.append("the width step's counted model is not the structure's (unsaved) intermediate")
    try:
        ref, ex = design_execution(d, arm, root)
    except C.MOIError as exc:
        return bad + [str(exc)]
    got = rec.get("execution") or {}
    if got.get("config") != ref or {k: got.get(k) for k in EXECUTION_KEYS} != ex:
        bad.append("the execution is not the design's recurrent config and schedule")
    gates = rec.get("gates") or {}
    for k in GATES:
        if (gates.get(k) or {}).get("equal") is not True:
            bad.append(f"gate {k} did not pass")
    if (rec.get("reload") or {}).get("recurrent_forward_finite") is not True:
        bad.append("the reloaded recurrent model's forward is not finite")
    if (rec.get("mapping") or {}).get("files_sha256") is None:
        bad.append("no mapping")
    relay = rec.get("relay") or {}
    if not relay or not all((v or {}).get("verified") is True for v in relay.values()):
        bad.append("the relay copies are not all verified")
    elif (relay.get("init") or {}).get("files_sha256") != {f"init/{k}": v for k, v in files.items()}:
        bad.append("the relay's init copy is not the checkpoint's files")
    sm = smoke if smoke is not None else rec.get("vllm_smoke")
    if not sm or sm.get("returncode") != 0 or not isinstance(sm.get("rows"), list) or len(sm["rows"]) != 2 or \
            not all(int(r.get("tokens") or 0) > 0 and r.get("finite") is True for r in sm["rows"]):
        bad.append("the vLLM smoke check (recurrent plugin) did not load and generate")
    elif int(sm.get("context") or 0) != int(d["evaluation"]["protocol"]["context"]["tokens"]) or \
            (sm.get("weights_sha256"), sm.get("config_sha256")) != (files.get("model.safetensors"), ref["sha256"]):
        bad.append("the smoke check ran on other weights, another config or another context")
    return bad


def adopt(run_id: str, evidence: Path | None = None, root: Path = C.REPO) -> dict:
    """The prep session's init record adopted at `adopted_path` when it is legal; never replaces an adopted record."""
    arm = C.hybrid_arm(root)
    ev = Path(evidence) if evidence else C.local_store() / run_id / "store" / "out"
    rep_p = ev / "report.json"
    rep = C.read_json(rep_p) if rep_p.is_file() else {}
    if rep.get("run_id") != run_id or (rep.get("build") or {}).get("status") != "COMPLETE":
        raise C.MOIError(f"{ev}: the report is {rep.get('run_id')} with build {(rep.get('build') or {}).get('status')}, "
                         f"not {run_id}'s COMPLETE build")
    rp = ev / arm / "init_record.json"
    sp = ev / arm / "checks" / "vllm_smoke.json"
    raw = rp.read_bytes()
    rec = json.loads(raw)
    #: the driver writes the init record before the smoke check (persist) and the smoke record beside it; the adopted
    #: record carries both, each source file bound by sha256, so every later reader checks the smoke too
    doc = {**rec, "vllm_smoke": C.read_json(sp) if sp.is_file() else None,
           "adopted": {"run_id": run_id, "evidence": str(ev),
                       "init_record_sha256": C.sha256_file(rp),
                       "vllm_smoke_sha256": C.sha256_file(sp) if sp.is_file() else None}}
    bad = record_problems(arm, doc, root)
    if rec.get("run_id") not in {run_id, *(rep.get("attempt_chain") or [])}:
        bad.append(f"the record names run {rec.get('run_id')}, not {run_id} or a run it took over")
    if bad:
        raise C.MOIError(f"nothing adopted: {bad}")
    dest = Path(root) / adopted_path(arm)
    if dest.is_file():
        old = json.loads(dest.read_text())
        if {k: v for k, v in old.items() if k != "adopted"} != {k: v for k, v in doc.items() if k != "adopted"}:
            raise C.MOIError(f"{adopted_path(arm)} already holds another record (an adopted init is never replaced)")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name("." + dest.name + ".partial")
        tmp.write_text(C.dumps(doc))
        os.replace(tmp, dest)
    return {"adopted": adopted_path(arm), "sha256": C.sha256_file(dest), "built_by": rec["run_id"],
            "model_safetensors_sha256": rec["checkpoint"]["files_sha256"]["model.safetensors"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("check", "adopt"))
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--evidence", default=None)
    a = ap.parse_args(argv)
    arm = C.hybrid_arm()
    if a.cmd == "check":
        p = C.REPO / adopted_path(arm)
        if not p.is_file():
            print(f"{adopted_path(arm)}: NOT BUILT (no adopted record; moi_prep builds it)")
            return 1
        bad = record_problems(arm, C.read_json(p))
        print("legal" if not bad else f"REFUSED: {bad}")
        return 1 if bad else 0
    if not a.run_id:
        ap.error("adopt needs --run-id")
    print(C.dumps(adopt(a.run_id, Path(a.evidence) if a.evidence else None)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
