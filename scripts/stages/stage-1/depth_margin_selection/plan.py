"""Each new arm's training plan, derived from its REAL initialization record (after selection; refuses before).

The unit is SOB1's depth-only unit of seed 20260726 (the plan the design pins by sha256) with only the design's
``training.changed_fields`` replaced: the run name, the student path, the output directory and the initialization's
lineage (its ``model.safetensors`` sha256 and the init record's path and sha256). Every other field -- pack, data
order, packing, context, losses, optimizer, schedule, batch, trainable parameters, evaluation, save-point cadence --
must equal D's (`teacher_parent_initialization.plan.differences`). No field is filled with a placeholder: until the
init record exists and is COMPLETE, there is no plan.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from stages.depth_margin_selection.common import ARMS, LOGS, REPO, DMSError, design, rel, sha256_file


def source_unit(d: dict | None = None) -> dict:
    d = d or design()
    src = REPO / d["training"]["source_plan"]["path"]
    if not sha256_file(src).startswith(d["training"]["source_plan"]["sha256_prefix"]):
        raise DMSError(f"{rel(src)} is not the depth plan the design pins")
    plan = json.loads(src.read_text())
    seed = int(d["training"]["seed"])
    units = [u for u in plan["units"] if int(u["seed"]) == seed]
    if len(units) != 1:
        raise DMSError(f"the source plan has {len(units)} units of seed {seed}")
    return units[0]


def init_problems(arm: str, rec: dict) -> list[str]:
    bad = []
    if rec.get("status") != "COMPLETE":
        bad.append(f"the init record is {rec.get('status')!r}, not COMPLETE")
    if rec.get("arm") != arm:
        bad.append(f"the init record is {rec.get('arm')!r}'s, not {arm}'s")
    ck = rec.get("checkpoint") or {}
    if len(ck.get("kept") or []) != int(design()["selection"]["keep"]):
        bad.append("the init does not keep the registered number of blocks")
    if not (ck.get("files_sha256") or {}).get("model.safetensors"):
        bad.append("the init record names no model.safetensors sha256")
    if not all((v or {}).get("verified") for v in (rec.get("relay") or {}).values()) or not rec.get("relay"):
        bad.append("the initialization's durable copies are not all verified")
    return bad


def _where(p: Path) -> str:
    try:
        return rel(p)
    except ValueError:                       #: a record outside the repository is named by its absolute path
        return str(Path(p).resolve())


def derive(arm: str, init_record: Path) -> dict:
    from stages.teacher_parent_initialization.plan import differences
    if arm not in ARMS:
        raise DMSError(f"{arm!r} is not an arm of this experiment ({ARMS})")
    d = design()
    rec_path = Path(init_record)
    rec = json.loads(rec_path.read_text())
    bad = init_problems(arm, rec)
    if bad:
        raise DMSError("; ".join(bad))
    u = source_unit(d)
    a = copy.deepcopy(u)
    name = f"{arm}-s{int(u['seed'])}"
    pod = d["storage"]["pod_root"]
    a["unit"], a["arm"] = name, arm
    c = a["config"]
    c["run_name"], c["student_path"], c["out_dir"] = f"dms_{name}", f"{pod}/init/{arm}", f"{pod}/units/{name}/train"
    sha = rec["checkpoint"]["files_sha256"]["model.safetensors"]
    c["lineage"]["initialization"] = {"root_teacher": {"model_id": d["teacher"]["model"],
                                                       "revision": d["teacher"]["revision"]},
                                      "model_safetensors_sha256": sha,
                                      "provenance": {"record": _where(rec_path), "record_sha256": sha256_file(rec_path)}}
    diff = differences(u["config"], c)
    allowed = {f.removeprefix("config.") for f in d["training"]["changed_fields"] if f.startswith("config.")}
    outside = [x for x in diff if not any(x == f or x.startswith(f + ".") for f in allowed)]
    if outside:
        raise DMSError(f"{name}: fields outside the declared changes differ from D's unit: {outside[:6]}")
    return {"schema": "aadistill.stage1.depth_margin_selection.training_plan/v1", "arm": arm, "units": [a],
            "derived_from": d["training"]["source_plan"], "init_record": {"path": _where(rec_path),
                                                                         "sha256": sha256_file(rec_path)},
            "seed_policy": d["training"]["single_seed"], "differences": diff, "authorizes": "nothing"}


def out_path(arm: str) -> Path:
    return LOGS / "plans" / f"training_plan_{arm}.json"
