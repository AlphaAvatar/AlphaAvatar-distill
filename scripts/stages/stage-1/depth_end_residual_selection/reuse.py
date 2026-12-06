"""Whether the end-residual arm's built initialization is an existing condition's, tensor for tensor -- and, when it
is, whether that condition trained and was evaluated under this arm's protocol and seed: then its final and
evaluation are reused, no training session runs, and this method keeps its own search trajectory and identity.

Conditions (the design's ``arms``):

* D: the same kept blocks and every tensor equal to D's init (`configs/stages/stage-1/depth_merge/
  depth_init_tensor_digests.json`, `frozen_mapping.tensor_sha256` of every tensor of D's init 76c8ca19...);
* a margin arm (depth_margin_selection) and the local window residual arm (depth_residual_selection): the same kept
  blocks and the same ``model.safetensors`` sha256 (the bytes of the one shard, so every tensor) as its COMPLETE init
  record (and the same per-tensor digests where both records hold them).

Same kept blocks with an identity not proven equal is reported as such and decides nothing: the arm trains unless the
maintainer rules otherwise. A tensor-identical init whose condition's recipe, seed or evaluation protocol differs from
this arm's template (`protocol_problems`) is not reused either.
"""
from __future__ import annotations

import json
from pathlib import Path

from stages.depth_end_residual_selection.common import ARM, REPO, design, sha256_file

D_DIGESTS = REPO / "configs/stages/stage-1/depth_merge/depth_init_tensor_digests.json"
SEED = 20260726
MODES_DIRS = ("evaluation_thinking", "evaluation_non_thinking")
#: condition -> (its experiment's logs, its training runs' prefix)
SOURCES = {"depth_margin_grad": ("logs/stages/stage-1/depth_margin_selection", "dms_train_"),
           "depth_margin_real": ("logs/stages/stage-1/depth_margin_selection", "dms_train_"),
           "depth_residual": ("logs/stages/stage-1/depth_residual_selection", "drs_train_")}
LABEL = {"D": "D", "depth_margin_grad": "G", "depth_margin_real": "R", "depth_residual": "E"}


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def match(rec: dict) -> dict:
    """``{"reuse": condition or None, "checked": [...]}`` for the end-residual arm's init record ``rec``."""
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
    for arm in SOURCES:
        p = REPO / d["arms"][arm]["init_record"]
        other = json.loads(p.read_text())
        ok_kept = [int(k) for k in other["checkpoint"]["kept"]] == kept
        row = {"condition": arm, "kept_equal": ok_kept}
        if ok_kept:
            same = other["checkpoint"]["files_sha256"]["model.safetensors"] == ck["files_sha256"]["model.safetensors"]
            a, b = other["checkpoint"].get("tensor_sha256"), ck.get("tensor_sha256")
            if a and b:
                same = same and a == b
            row.update(tensor_identical=same, basis=f"{p.relative_to(REPO)} :: model.safetensors sha256"
                       + (" and per-tensor digests" if a and b else ""))
            reuse = reuse or (arm if same else None)
        checked.append(row)
    unproven = [c["condition"] for c in checked if c["kept_equal"] and not c.get("tensor_identical")]
    return {"reuse": reuse, "checked": checked, "kept_equal_identity_unproven": unproven,
            "rule": "reuse only a tensor-identical init whose condition trained and was evaluated under this arm's "
                    "recipe, seed and evaluation protocol; otherwise train"}


def source_evidence(cond: str, root: Path = REPO) -> dict:
    """Where the reused condition's completed training and evaluation are recorded (committed evidence): its unit's
    final record and both modes' formal reports, and the plan it trained under."""
    d = design()
    if cond == "D":
        ev = root / d["arms"]["D"]["training_run"] / "evidence" / f"depth_only-s{SEED}"
        plan = root / d["training"]["source_plan"]["path"]
        final_sha = d["arms"]["D"]["final_sha256"]
    else:
        logs, prefix = SOURCES[cond]
        runs = sorted((root / logs / "runs").glob(f"{prefix}*"))
        hits = [r / "evidence" / f"{cond}-s{SEED}" for r in runs
                if (r / "evidence" / f"{cond}-s{SEED}" / "final.json").is_file()]
        if not hits:
            raise FileNotFoundError(f"no committed training evidence of {cond}")
        ev = hits[-1]
        plan = root / logs / "plans" / f"training_plan_{cond}.json"
        final_sha = (json.loads((ev / "final.json").read_text()).get("files_sha256") or {}).get("model.safetensors")
        reg = (d["arms"][cond].get("final_sha256"))
        if reg and reg != final_sha:
            raise ValueError(f"{cond}'s final record names {str(final_sha)[:12]}, the design registers {reg[:12]}")
    got = (json.loads((ev / "final.json").read_text()).get("files_sha256") or {}).get("model.safetensors")
    if got != final_sha:
        raise ValueError(f"{cond}'s final record names {str(got)[:12]}, the registered final is {str(final_sha)[:12]}")
    return {"evidence_dir": ev, "plan": plan, "final_sha256": final_sha}


def _unit(plan: dict, seed: int) -> dict:
    units = [u for u in plan["units"] if int(u["seed"]) == int(seed)]
    if len(units) != 1:
        raise ValueError(f"the plan holds {len(units)} units of seed {seed}")
    return units[0]


def protocol_differences(cond: str, theirs: dict, mine: dict, want_ep: dict) -> list[str]:
    """Why ``theirs`` (a condition's committed training plan) is not ``mine`` (this arm's template) in protocol: pure."""
    from stages.depth_merge import plan as PL
    from stages.teacher_parent_initialization.plan import differences
    if mine.get("arm") != ARM:
        return ["the template is not this arm's"]
    bad = []
    try:
        u, v = _unit(theirs, SEED), _unit(mine, SEED)
    except ValueError as exc:
        return [f"{cond}: {exc}"]
    if theirs.get("evaluation_protocol") != want_ep:
        bad.append(f"{cond}'s evaluation protocol is not D's (the arm's)")
    for k in ("evaluations", "effective_schedule", "data"):
        if u.get(k) != v.get(k):
            bad.append(f"{cond}'s unit {k} differs from this arm's")
    diff = differences(u["config"], v["config"])
    allowed = {x.removeprefix("config.") for x in design()["training"]["changed_fields"] if x.startswith("config.")}
    out = PL.outside(diff, allowed)
    if out:
        bad.append(f"{cond}'s unit config differs outside the declared fields: {out}")
    return bad


def protocol_problems(cond: str, root: Path = REPO) -> list[str]:
    """Why ``cond``'s committed training plan is not this arm's protocol (empty when it is): the same seed, the same
    evaluation protocol, schedule, data and evaluations, and a unit config differing from this arm's template only in
    the declared fields (run name, paths, the initialization's lineage)."""
    from stages.depth_end_residual_selection import plan as P
    src = source_evidence(cond, root)
    want_ep = json.loads((root / design()["training"]["source_plan"]["path"]).read_text())["evaluation_protocol"]
    return protocol_differences(cond, json.loads(Path(src["plan"]).read_text()), json.loads(P.TEMPLATE.read_text()),
                                want_ep)


def write(rec_path: Path, out: Path) -> dict:
    """The reuse decision for the committed init record: the match, and when it reuses a condition, the full reuse
    record (`record`) beside it (``reuse_record.json``) for the analysis."""
    doc = {"init_record": _rel(rec_path), **match(json.loads(Path(rec_path).read_text()))}
    if doc["reuse"]:
        doc["protocol_problems"] = protocol_problems(doc["reuse"])
        if doc["protocol_problems"]:
            doc["reuse_refused"], doc["reuse"] = doc["reuse"], None
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(doc, indent=1) + "\n")
    if doc["reuse"]:
        full = record(rec_path)
        (Path(out).parent / "reuse_record.json").write_text(json.dumps(full, indent=1) + "\n")
    return doc


# ---- the reuse record: what a reused condition's results are bound to -------------------------------------------

RECORD_SCHEMA = "aadistill.stage1.depth_end_residual_selection.reuse/v1"


def record(rec_path: Path, root: Path = REPO) -> dict | None:
    """The reuse record for the end-residual init at ``rec_path`` when it is an existing condition's, tensor for
    tensor, under the same protocol and seed; None when it is not (the arm then trains). Every bound file is named
    with its sha256. The search journal and the init record stay this method's own."""
    rec = json.loads(Path(rec_path).read_text())
    m = match(rec)
    if not m["reuse"]:
        return None
    cond = m["reuse"]
    probs = protocol_problems(cond, root)
    if probs:
        return None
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
                   "tensor_digests": {"path": str(D_DIGESTS.relative_to(REPO)), "sha256": sha256_file(D_DIGESTS)}}
    else:
        ip = REPO / d["arms"][cond]["init_record"]
        init_id = {"init_record": {"path": d["arms"][cond]["init_record"], "sha256": sha256_file(ip)},
                   "model_safetensors_sha256": json.loads(ip.read_text())["checkpoint"]["files_sha256"]["model.safetensors"]}
    from stages.depth_end_residual_selection import plan as P
    return {"schema": RECORD_SCHEMA, "reuses": cond,
            "statement": f"F reuses {cond}: the end-residual selection built an initialization tensor-identical to "
                         f"{cond}'s; under the same seed and training and evaluation protocols, {cond}'s completed "
                         "training and evaluation ARE the end-residual arm's final and evaluation. No new training or "
                         "evaluation was run and none is billed; the end-residual search trajectory and init record "
                         "stay this method's own; no historical record is relabelled",
            "match": m, "protocol_problems": [],
            "end_residual_init": {"record": _rel(rec_path), "record_sha256": sha256_file(Path(rec_path)),
                                  "model_safetensors_sha256": rec["checkpoint"]["files_sha256"]["model.safetensors"],
                                  "search_identity_sha256": (rec.get("search") or {}).get("identity_sha256")},
            "source_init": init_id,
            "checkpoint": {"final_sha256": src["final_sha256"]},
            "seed": SEED,
            "training_protocol": {"plan": _rel(src["plan"]), "plan_sha256": sha256_file(src["plan"]),
                                  "end_residual_template": {"path": _rel(P.TEMPLATE), "sha256": sha256_file(P.TEMPLATE)},
                                  "checked": "seed, evaluation protocol, schedule, data, evaluations equal; the unit "
                                             "config differs only in the declared fields"},
            "evaluation_protocol": d["evaluation"],
            "evidence": {k: {"path": _rel(p), "sha256": sha256_file(p)} for k, p in files.items()},
            "evidence_store": "the source condition's secured store/out (its sealed sets), read by analysis.run"}


def record_problems(doc: dict, root: Path = REPO) -> list[str]:
    """Why a reuse record does not hold (empty when it does): every bound file re-hashed, the condition known."""
    bad = []
    if doc.get("schema") != RECORD_SCHEMA:
        bad.append("not a reuse record")
    if doc.get("reuses") not in LABEL:
        bad.append(f"reuses {doc.get('reuses')!r}")
    for k, v in (doc.get("evidence") or {}).items():
        p = Path(root) / v["path"]
        if not p.is_file() or sha256_file(p) != v["sha256"]:
            bad.append(f"evidence {k} ({v['path']}) is not the recorded bytes")
    tp = doc.get("training_protocol") or {}
    if not tp.get("plan") or sha256_file(Path(root) / tp["plan"]) != tp.get("plan_sha256"):
        bad.append("the training plan is not the recorded bytes")
    t = tp.get("end_residual_template") or {}
    if not t.get("path") or sha256_file(Path(root) / t["path"]) != t.get("sha256"):
        bad.append("the end-residual template is not the recorded bytes")
    ri = doc.get("end_residual_init") or {}
    if not ri.get("record") or sha256_file(Path(root) / ri["record"]) != ri.get("record_sha256"):
        bad.append("the end-residual init record is not the recorded bytes")
    if int(doc.get("seed", -1)) != SEED:
        bad.append("another seed")
    return bad
