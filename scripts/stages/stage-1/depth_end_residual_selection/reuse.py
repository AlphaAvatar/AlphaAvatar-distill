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

Before any of that, the candidate itself is checked (`search_source`, review of 2026-12-07): the record must be THIS
experiment's init record for its arm, and its search source bound -- the selection run its journal names, that run's
committed journal by sha256 under the same search identity and objective, whose rounds removed exactly the record's
blocks, and that run's evidence holding this init record byte for byte. A candidate that fails is refused outright:
neither reused nor trained.
"""
from __future__ import annotations

import json
from pathlib import Path

from stages.depth_end_residual_selection.common import ARM, LOGS, REPO, design, sha256_file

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


#: the run kind whose committed evidence is an end-residual init's search source
SELECTION_RUN_PREFIX = "ders_select_"


def _rel_to(p: Path, root: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(p)


def search_source(rec_path: Path, root: Path = REPO) -> tuple[dict | None, list[str]]:
    """``(binding, problems)`` for the candidate init record at ``rec_path``: whether it is this experiment's own init
    record for its arm (`inits.record_problems`) and which search produced it. The search source is the selection run
    its ``search.journal`` names; that run's COMMITTED journal must be the recorded bytes (``journal_sha256``), of this
    experiment's journal schema and objective, under the record's search identity, its rounds' choices exactly the
    record's removal order and the blocks they leave exactly the checkpoint's; the run's evidence must hold this init
    record byte for byte and its closeout be COMPLETE. ``binding`` is None whenever a problem exists."""
    from stages.depth_end_residual_selection import inits as I
    from stages.depth_end_residual_selection import search as SR
    root = Path(root)
    try:
        rec = json.loads(Path(rec_path).read_text())
    except (OSError, ValueError) as exc:
        return None, [f"{_rel_to(rec_path, root)} is not a readable init record: {exc}"]
    bad = [f"not this experiment's init record: {b}" for b in I.record_problems(ARM, rec)]
    s = rec.get("search") or {}
    run = next((p for p in Path(str(s.get("journal") or "")).parts if p.startswith(SELECTION_RUN_PREFIX)), None)
    if run is None:
        return None, bad + [f"its search names no {SELECTION_RUN_PREFIX}* run ({s.get('journal')!r})"]
    run_dir = root / LOGS.relative_to(REPO) / "runs" / run
    j = run_dir / "evidence" / "journals" / Path(s["journal"]).name
    if not j.is_file():
        return None, bad + [f"the selection run {run} has no committed journal {_rel_to(j, root)}"]
    if sha256_file(j) != s.get("journal_sha256"):
        bad.append(f"{_rel_to(j, root)} is not the journal the record names (sha256)")
    doc = json.loads(j.read_text())
    ident = doc.get("identity") or {}
    if doc.get("schema") != SR.JOURNAL_SCHEMA or ident.get("objective") != SR.OBJECTIVE:
        bad.append(f"{_rel_to(j, root)} is not an end-residual search journal")
    if not s.get("identity_sha256") or ident.get("identity_sha256") != s.get("identity_sha256"):
        bad.append("the journal's search identity is not the record's")
    chosen = [int(r["record"]["chosen"]) for r in doc.get("rounds") or []]
    if chosen != [int(x) for x in s.get("removal_order") or []]:
        bad.append("the journal's rounds did not remove the record's blocks in its order")
    n = int(design()["selection"]["n_layers"])
    if [i for i in range(n) if i not in chosen] != [int(k) for k in (rec.get("checkpoint") or {}).get("kept") or []]:
        bad.append("the blocks the journal's rounds leave are not the checkpoint's")
    mine = run_dir / "evidence" / "inits" / f"init_record_{ARM}.json"
    if not mine.is_file() or sha256_file(mine) != sha256_file(Path(rec_path)):
        bad.append(f"the selection run {run}'s evidence does not hold this init record byte for byte")
    comp = run_dir / "closeout" / "session_completion.json"
    c = json.loads(comp.read_text()) if comp.is_file() else {}
    if (c.get("status"), c.get("kind")) != ("COMPLETE", "ders_select"):
        bad.append(f"the selection run {run} is not a COMPLETE ders_select session")
    if bad:
        return None, bad
    return {"selection_run": run, "journal": _rel_to(j, root), "journal_sha256": s["journal_sha256"],
            "search_identity_sha256": s["identity_sha256"], "objective": SR.OBJECTIVE, "removal_order": chosen,
            "init_record_in_run": {"path": _rel_to(mine, root), "sha256": sha256_file(mine)}}, []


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


#: the evidence a reused condition must hold, complete, in its registered training run's evidence directory
EVIDENCE_FILES = ("final.json", "evaluation_thinking/formal_report.json", "evaluation_thinking/completion.json",
                  "evaluation_non_thinking/formal_report.json", "evaluation_non_thinking/completion.json")


def registered(cond: str, root: Path = REPO) -> dict:
    """One existing condition as THIS design registers it: its arm and unit, the training run whose evidence is its
    evidence, its final's sha256, its training plan and its initialization's identity. Everything a reuse binds is
    derived from here, so a record naming one condition and another's files cannot hold."""
    d = design()
    if cond not in LABEL:
        raise ValueError(f"{cond!r} is not a condition this experiment may reuse ({sorted(LABEL)})")
    a = d["arms"][cond]
    arm = "depth_only" if cond == "D" else cond
    unit = f"{arm}-s{SEED}"
    plan = (root / d["training"]["source_plan"]["path"] if cond == "D"
            else root / SOURCES[cond][0] / "plans" / f"training_plan_{cond}.json")
    if cond == "D":
        init = {"model_safetensors_sha256": a["init_sha256"],
                "tensor_digests": {"path": str(D_DIGESTS.relative_to(REPO)), "sha256": sha256_file(D_DIGESTS)}}
    else:
        ip = root / a["init_record"]
        init = {"init_record": {"path": a["init_record"], "sha256": sha256_file(ip)},
                "model_safetensors_sha256": json.loads(ip.read_text())["checkpoint"]["files_sha256"]["model.safetensors"]}
    return {"condition": cond, "arm": arm, "unit": unit, "training_run": a["training_run"],
            "evidence_dir": root / a["training_run"] / "evidence" / unit, "plan": plan,
            "final_sha256": a["final_sha256"], "source_init": init}


def evidence_problems(cond: str, root: Path = REPO) -> list[str]:
    """Why ``cond``'s registered evidence is not a complete final and two complete evaluation modes bound to its
    registered final (empty when it is)."""
    reg = registered(cond, root)
    ev, want = reg["evidence_dir"], reg["final_sha256"]
    bad = [f"{cond}: {f} missing from {_rel(ev)}" for f in EVIDENCE_FILES if not (ev / f).is_file()]
    if bad:
        return bad
    fin = json.loads((ev / "final.json").read_text())
    if (fin.get("files_sha256") or {}).get("model.safetensors") != want:
        bad.append(f"{cond}: final.json names {str((fin.get('files_sha256') or {}).get('model.safetensors'))[:12]}, "
                   f"the registered final is {want[:12]}")
    if fin.get("verified") is not True:
        bad.append(f"{cond}: its final is not recorded as verified")
    for md in MODES_DIRS:
        c = json.loads((ev / md / "completion.json").read_text())
        if c.get("complete") is not True:
            bad.append(f"{cond}: {md} is not complete")
        if ((c.get("binding") or {}).get("weights_sha256") or {}).get("model.safetensors") != want:
            bad.append(f"{cond}: {md} is not bound to the registered final")
        rep = json.loads((ev / md / "formal_report.json").read_text())
        if not rep or not rep.get("units"):
            bad.append(f"{cond}: {md}'s formal report is empty")
    if not reg["plan"].is_file():
        bad.append(f"{cond}: its training plan {_rel(reg['plan'])} is missing")
    return bad


def source_evidence(cond: str, root: Path = REPO) -> dict:
    """The reused condition's registered evidence directory, plan and final, refused unless complete
    (`evidence_problems`)."""
    bad = evidence_problems(cond, root)
    if bad:
        raise ValueError(f"{cond}'s evidence is not complete: {bad}")
    reg = registered(cond, root)
    return {"evidence_dir": reg["evidence_dir"], "plan": reg["plan"], "final_sha256": reg["final_sha256"]}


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
    plan = registered(cond, root)["plan"]
    if not plan.is_file():
        return [f"{cond}'s training plan {_rel(plan)} is missing"]
    want_ep = json.loads((root / design()["training"]["source_plan"]["path"]).read_text())["evaluation_protocol"]
    return protocol_differences(cond, json.loads(plan.read_text()), json.loads(P.TEMPLATE.read_text()), want_ep)


def decision(rec_path: Path, root: Path = REPO) -> dict:
    """THE reuse decision for the end-residual init record at ``rec_path`` (the plan derivation, the issue and the
    launch all ask this): reuse only when the init is a condition's tensor for tensor AND that condition trained and
    was evaluated under this arm's recipe, seed and evaluation protocol AND its evidence is complete and verified
    (`record`, `record_problems`); otherwise train, with a plan derived as for any new initialization. An identical
    init under another protocol trains; it is never refused for its identity alone.

    First the candidate (`search_source`): a record that is not this experiment's own init, or whose search source
    does not bind, is REFUSED -- ``train`` and ``reuse`` both empty, the problems under ``refused`` -- before any
    tensor is compared."""
    src, refused = search_source(Path(rec_path), root)
    if refused:
        return {"init_record": _rel(rec_path), "match": None, "reuse": None, "train": False, "refused": refused,
                "why": "the candidate is not this experiment's init record, or its search source does not bind: "
                       "neither reused nor trained"}
    rec = json.loads(Path(rec_path).read_text())
    m = match(rec)
    out = {"init_record": _rel(rec_path), "search_source": src, "match": m, "reuse": None, "train": True}
    if not m["reuse"]:
        return {**out, "why": "the init is no existing condition's, tensor for tensor: train"}
    cond = m["reuse"]
    probs = protocol_problems(cond, root)
    if probs:
        return {**out, "identical_to": cond, "protocol_problems": probs,
                "why": f"tensor-identical to {cond}, whose protocol differs from this arm's: train"}
    try:
        doc = record(rec_path, root)
    except (OSError, ValueError, KeyError) as exc:
        return {**out, "identical_to": cond, "why": f"tensor-identical to {cond} under the same protocol, but its "
                                                    f"evidence is not complete ({exc}): train"}
    bad = record_problems(doc, root) if doc else ["no reuse record"]
    if bad:
        return {**out, "identical_to": cond, "record_problems": bad,
                "why": f"tensor-identical to {cond} under the same protocol, but its reuse record does not hold: train"}
    return {**out, "reuse": cond, "train": False, "record": doc,
            "why": f"tensor-identical to {cond}, same recipe, seed and evaluation protocol, its evidence complete and "
                   "verified: reuse its final and evaluation; no training"}


def write(rec_path: Path, out: Path) -> dict:
    """The reuse decision for the committed init record (`decision`), and when it reuses a condition the full reuse
    record beside it (``reuse_record.json``) for the analysis."""
    doc = decision(rec_path)
    full = doc.pop("record", None)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(doc, indent=1) + "\n")
    if full:
        (Path(out).parent / "reuse_record.json").write_text(json.dumps(full, indent=1) + "\n")
    return doc


# ---- the reuse record: what a reused condition's results are bound to -------------------------------------------

RECORD_SCHEMA = "aadistill.stage1.depth_end_residual_selection.reuse/v1"


def record(rec_path: Path, root: Path = REPO) -> dict | None:
    """The reuse record for the end-residual init at ``rec_path`` when it is an existing condition's, tensor for
    tensor, under the same protocol and seed; None when it is not. Raises when that condition's evidence is not
    complete, and when the candidate's search source does not bind (`search_source`). Every bound file is named with
    its sha256; the search journal and the init record stay this method's."""
    bound, refused = search_source(Path(rec_path), root)
    if refused:
        raise ValueError(f"the candidate init record does not bind its search source: {refused}")
    rec = json.loads(Path(rec_path).read_text())
    m = match(rec)
    if not m["reuse"]:
        return None
    cond = m["reuse"]
    if protocol_problems(cond, root):
        return None
    src = source_evidence(cond, root)
    reg = registered(cond, root)
    ev = src["evidence_dir"]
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
            "search_source": bound,
            "source_init": reg["source_init"],
            "source": {"training_run": reg["training_run"], "unit": reg["unit"], "evidence_dir": _rel(ev)},
            "checkpoint": {"final_sha256": src["final_sha256"]},
            "seed": SEED,
            "training_protocol": {"plan": _rel(src["plan"]), "plan_sha256": sha256_file(src["plan"]),
                                  "end_residual_template": {"path": _rel(P.TEMPLATE), "sha256": sha256_file(P.TEMPLATE)},
                                  "checked": "seed, evaluation protocol, schedule, data, evaluations equal; the unit "
                                             "config differs only in the declared fields"},
            "evaluation_protocol": design()["evaluation"],
            "evidence": {f: {"path": _rel(ev / f), "sha256": sha256_file(ev / f)} for f in EVIDENCE_FILES},
            "evidence_store": "the source condition's secured store/out (its sealed sets), read by analysis.run"}


def record_problems(doc: dict, root: Path = REPO) -> list[str]:
    """Why a reuse record does not hold (empty when it does). Nothing in it is trusted: the condition is re-derived
    from this design (`registered`), the source's evidence must be complete (`evidence_problems`), every bound file
    must be that condition's own (its registered evidence directory, plan, final and init) and the bytes recorded,
    and the init match and the protocol are checked again."""
    bad = []
    if not isinstance(doc, dict) or doc.get("schema") != RECORD_SCHEMA:
        return ["not a reuse record"]
    cond = doc.get("reuses")
    if cond not in LABEL:
        return [f"reuses {cond!r}"]
    reg = registered(cond, root)
    bad += evidence_problems(cond, root)
    ev = doc.get("evidence") or {}
    if set(ev) != set(EVIDENCE_FILES):
        bad.append(f"the evidence binds {sorted(ev)}, not the complete set {list(EVIDENCE_FILES)}")
    for f in EVIDENCE_FILES:
        v = ev.get(f) or {}
        want_path = _rel(reg["evidence_dir"] / f)
        if v.get("path") != want_path:
            bad.append(f"evidence {f} is {v.get('path')!r}, not {cond}'s own {want_path}")
            continue
        p = Path(root) / v["path"]
        if not v.get("sha256") or not p.is_file() or sha256_file(p) != v["sha256"]:
            bad.append(f"evidence {f} ({v.get('path')}) is not the recorded bytes")
    if (doc.get("checkpoint") or {}).get("final_sha256") != reg["final_sha256"]:
        bad.append(f"the record's final is not {cond}'s registered final {reg['final_sha256'][:12]}")
    if doc.get("source_init") != reg["source_init"]:
        bad.append(f"the record's source init is not {cond}'s")
    if (doc.get("source") or {}).get("training_run") != reg["training_run"]:
        bad.append(f"the record's source run is not {cond}'s registered training run")
    tp = doc.get("training_protocol") or {}
    if tp.get("plan") != _rel(reg["plan"]):
        bad.append(f"the training plan {tp.get('plan')!r} is not {cond}'s {_rel(reg['plan'])}")
    elif sha256_file(Path(root) / tp["plan"]) != tp.get("plan_sha256"):
        bad.append("the training plan is not the recorded bytes")
    t = tp.get("end_residual_template") or {}
    if not t.get("path") or sha256_file(Path(root) / t["path"]) != t.get("sha256"):
        bad.append("the end-residual template is not the recorded bytes")
    ri = doc.get("end_residual_init") or {}
    rp = Path(root) / ri["record"] if ri.get("record") else None
    if rp is None or not rp.is_file() or sha256_file(rp) != ri.get("record_sha256"):
        bad.append("the end-residual init record is not the recorded bytes")
    else:
        src, refused = search_source(rp, root)
        if refused:
            bad.append(f"the end-residual init record does not bind its search source: {refused[:2]}")
        elif doc.get("search_source") != src:
            bad.append("the record's search source is not the one its init record binds")
        again = match(json.loads(rp.read_text()))
        if again["reuse"] != cond:
            bad.append(f"the init record matches {again['reuse']!r} tensor for tensor, not {cond}")
    probs = protocol_problems(cond, root) if not any("training plan" in b for b in bad) else []
    bad += [f"protocol: {x}" for x in probs]
    if int(doc.get("seed", -1)) != SEED:
        bad.append("another seed")
    return bad
