"""Whether the residual arm's built initialization is an existing condition's, tensor for tensor -- in which case,
with the same protocol and seed, that condition's training and evaluation are reused and no training session runs.

* D: the same kept blocks and every tensor equal to D's init (`configs/stages/stage-1/depth_merge/
  depth_init_tensor_digests.json`, `frozen_mapping.tensor_sha256` of every tensor of D's init 76c8ca19...);
* a margin arm (depth_margin_selection): the same kept blocks and the same ``model.safetensors`` sha256 (the bytes
  of the one shard, so every tensor) as its COMPLETE init record.

Same kept blocks with an identity not proven equal is reported as such and decides nothing: the arm trains unless
the maintainer rules otherwise.
"""
from __future__ import annotations

import json
from pathlib import Path

from stages.depth_residual_selection.common import REPO, design

D_DIGESTS = REPO / "configs/stages/stage-1/depth_merge/depth_init_tensor_digests.json"


def match(rec: dict) -> dict:
    """``{"reuse": condition or None, "checked": [...]}`` for the residual arm's init record ``rec``."""
    d = design()
    ck = rec["checkpoint"]
    kept = [int(k) for k in ck["kept"]]
    checked, reuse = [], None
    dk = [int(k) for k in d["arms"]["D"]["kept"]]
    if kept == dk:
        ref = json.loads(D_DIGESTS.read_text())
        mine = ck.get("tensor_sha256") or {}
        same = bool(mine) and mine == ref["tensors"]
        checked.append({"condition": "D", "kept_equal": True, "tensor_identical": same,
                        "basis": f"{D_DIGESTS.relative_to(REPO)} ({ref['n_tensors']} tensors)"})
        reuse = "D" if same else None
    else:
        checked.append({"condition": "D", "kept_equal": False})
    for arm in ("depth_margin_grad", "depth_margin_real"):
        p = REPO / d["arms"][arm]["init_record"]
        other = json.loads(p.read_text())
        ok_kept = [int(k) for k in other["checkpoint"]["kept"]] == kept
        row = {"condition": arm, "kept_equal": ok_kept}
        if ok_kept:
            same = other["checkpoint"]["files_sha256"]["model.safetensors"] == ck["files_sha256"]["model.safetensors"]
            row.update(tensor_identical=same, basis=f"{p.relative_to(REPO)} :: model.safetensors sha256")
            reuse = reuse or (arm if same else None)
        checked.append(row)
    unproven = [c["condition"] for c in checked if c["kept_equal"] and not c.get("tensor_identical")]
    return {"reuse": reuse, "checked": checked, "kept_equal_identity_unproven": unproven,
            "rule": "reuse only a tensor-identical init under the same protocol and seed; otherwise train"}


def write(rec_path: Path, out: Path) -> dict:
    """The reuse decision for the committed init record: the match, and when it reuses a condition, the full reuse
    record (`record`) beside it (``reuse_record.json``) for the analysis."""
    doc = {"init_record": _rel(rec_path), **match(json.loads(Path(rec_path).read_text()))}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(doc, indent=1) + "\n")
    if doc["reuse"]:
        full = record(rec_path)
        (Path(out).parent / "reuse_record.json").write_text(json.dumps(full, indent=1) + "\n")
    return doc


# ---- the reuse record: what a reused condition's results are bound to -------------------------------------------

RECORD_SCHEMA = "aadistill.stage1.depth_residual_selection.reuse/v1"
SEED = 20260726
MODES_DIRS = ("evaluation_thinking", "evaluation_non_thinking")


def _sha(p: Path) -> str:
    from stages.depth_residual_selection.common import sha256_file
    return sha256_file(p)


def source_evidence(cond: str, root: Path = REPO) -> dict:
    """Where the reused condition's completed training and evaluation are recorded (committed evidence): its unit's
    final record and both modes' formal reports, and the plan it trained under."""
    d = design()
    if cond == "D":
        ev = root / d["arms"]["D"]["training_run"] / "evidence" / f"depth_only-s{SEED}"
        plan = root / d["training"]["source_plan"]["path"]
        final_sha = d["arms"]["D"]["final_sha256"]
    else:
        runs = sorted((root / "logs/stages/stage-1/depth_margin_selection/runs").glob("dms_train_*"))
        hits = [r / "evidence" / f"{cond}-s{SEED}" for r in runs if (r / "evidence" / f"{cond}-s{SEED}" / "final.json").is_file()]
        if not hits:
            raise FileNotFoundError(f"no committed training evidence of {cond}")
        ev = hits[-1]
        plan = root / f"logs/stages/stage-1/depth_margin_selection/plans/training_plan_{cond}.json"
        final_sha = (json.loads((ev / "final.json").read_text()).get("files_sha256") or {}).get("model.safetensors")
    got = (json.loads((ev / "final.json").read_text()).get("files_sha256") or {}).get("model.safetensors")
    if got != final_sha:
        raise ValueError(f"{cond}'s final record names {str(got)[:12]}, the registered final is {str(final_sha)[:12]}")
    return {"evidence_dir": ev, "plan": plan, "final_sha256": final_sha}


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def record(rec_path: Path, root: Path = REPO) -> dict | None:
    """The reuse record for the residual init at ``rec_path`` when it is an existing condition's, tensor for tensor;
    None when it is not (the arm then trains). Every bound file is named with its sha256."""
    rec = json.loads(Path(rec_path).read_text())
    m = match(rec)
    if not m["reuse"]:
        return None
    cond = m["reuse"]
    d = design()
    src = source_evidence(cond, root)
    ev = src["evidence_dir"]
    files = {"final.json": ev / "final.json", **{f"{md}/formal_report.json": ev / md / "formal_report.json"
                                                for md in MODES_DIRS}}
    missing = [k for k, p in files.items() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{cond}'s evaluation evidence is incomplete: {missing}")
    if cond == "D":
        init_id = {"model_safetensors_sha256": d["arms"]["D"]["init_sha256"],
                   "tensor_digests": {"path": str(D_DIGESTS.relative_to(REPO)), "sha256": _sha(D_DIGESTS)}}
    else:
        ip = REPO / d["arms"][cond]["init_record"]
        init_id = {"init_record": {"path": d["arms"][cond]["init_record"], "sha256": _sha(ip)},
                   "model_safetensors_sha256": json.loads(ip.read_text())["checkpoint"]["files_sha256"]["model.safetensors"]}
    return {"schema": RECORD_SCHEMA, "reuses": cond,
            "statement": f"E reuses {cond}: the residual selection built an initialization tensor-identical to "
                         f"{cond}'s; under the same seed and training and evaluation protocols, {cond}'s completed "
                         "training and evaluation ARE the residual arm's. No new training or evaluation was run and "
                         "none is billed; no historical record is relabelled",
            "match": m,
            "residual_init": {"record": _rel(rec_path),
                              "record_sha256": _sha(Path(rec_path)),
                              "model_safetensors_sha256": rec["checkpoint"]["files_sha256"]["model.safetensors"]},
            "source_init": init_id,
            "checkpoint": {"final_sha256": src["final_sha256"]},
            "seed": SEED,
            "training_protocol": {"plan": _rel(src["plan"]), "plan_sha256": _sha(src["plan"]),
                                  "residual_template": "logs/stages/stage-1/depth_residual_selection/plans/"
                                                       "training_plan_template_depth_residual.json (differs only in "
                                                       "the run name, paths and the init lineage)"},
            "evaluation_protocol": d["evaluation"],
            "evidence": {k: {"path": _rel(p), "sha256": _sha(p)} for k, p in files.items()},
            "evidence_store": "the source condition's secured store/out (its sealed sets), read by analysis.run"}


def record_problems(doc: dict, root: Path = REPO) -> list[str]:
    """Why a reuse record does not hold (empty when it does): every bound file re-hashed, the condition known."""
    bad = []
    if doc.get("schema") != RECORD_SCHEMA:
        bad.append("not a reuse record")
    if doc.get("reuses") not in ("D", "depth_margin_grad", "depth_margin_real"):
        bad.append(f"reuses {doc.get('reuses')!r}")
    for k, v in (doc.get("evidence") or {}).items():
        p = Path(root) / v["path"]
        if not p.is_file() or _sha(p) != v["sha256"]:
            bad.append(f"evidence {k} ({v['path']}) is not the recorded bytes")
    tp = doc.get("training_protocol") or {}
    if not tp.get("plan") or _sha(Path(root) / tp["plan"]) != tp.get("plan_sha256"):
        bad.append("the training plan is not the recorded bytes")
    ri = doc.get("residual_init") or {}
    if not ri.get("record") or _sha(Path(root) / ri["record"]) != ri.get("record_sha256"):
        bad.append("the residual init record is not the recorded bytes")
    if int(doc.get("seed", -1)) != SEED:
        bad.append("another seed")
    return bad
