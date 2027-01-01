#!/usr/bin/env python3
"""MOI round 2's per-arm exclusion set and coefficient ($0, dev box): the registered robust MOS rules applied to the
eight batch records an arm's calibration session sealed, frozen once per arm, and re-derived whenever a plan or
launch reads them.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/round2_calibration.py \\
        {adopt --run-id <moi_r2_prep run> | analyze --arm <arm> | freeze --arm <arm> | check --arm <arm>}

The rules are round 1's, unchanged (``robust_calibration.json``: ``outlier_rule`` and ``lambda_rule``, read through
`robust_calibration.rule` and `aadistill.training.module_outliers`), applied to each arm's OWN untrained init:

1. **Outliers** -- from the FULL-term records (``calibration/full/step_<n>.json``: MOS's gradient passes with every
   term built): per batch and point the term errors ``e_(p,l) = module_by_term[l:p] / module_total`` of the whole-term
   pass (`robust_calibration.term_errors`, its consistency checks included); the persistent upper outliers per point.
2. **Coefficient** -- with no persistent outlier the robust term IS the full term: ``rho_b`` from the full records'
   Gram entries (``sqrt(xx) / sqrt(bb)``), measured once. Otherwise from the ROBUST records
   (``calibration/robust/step_<n>.json``: the same passes with the excluded terms not built), which must have been
   built on exactly the set step 1 derives. ``lambda = round_2sf(0.25 / median_b rho_b)``.

**Every record is checked before it is read** (`batch_problems`, the same check on the pod when a record is written
or reused and on the dev box at completion, adoption, freeze and every standing check): round 1's
`recal_driver.step_problems` -- the schema, the registered batch (step, block indices, KD rows), exactly the four
passes with exactly the supervision terms the unit config's points, the candidate's logical positions and the set
derive (set equality), finite non-negative sums whose module sum is the configured weights over its terms, every Gram
entry finite (recomputed, never read from ``nonfinite_tensors``), positive squared norms -- plus the arm and kind, a
run of the session's verified chain, the session's identity of THIS candidate (its legal init's weights, its config,
the pack, the teacher, the issued implementation, the student loaded as its file), the trainer's layout (points,
logical positions, the shared-block schedule, the excluded set, the built terms), the parameters' fingerprint before
and after the passes equal to the session's, the unique trainable parameter count and tensors the structure's, and the
ratio the Gram's. A problem refuses the value: no epsilon, clamp or default replaces a ratio or a coefficient.

**The session context** (`session_context`) is what the records are checked against on the dev box, derived, never
taken from the records: the report COMPLETE, its chain made of issued ``moi_r2_prep`` runs, the implementation the one
the session's authorization's commit holds (`issued_implementation`), the arm's identity the derivable facts of the
candidate's init record, the fingerprint the report's.

0. **Adopt** (``adopt``, $0 after the prep session's closeout): the closeout COMPLETE (`evidence_of`), the secured
   evidence complete (`r2_prep_driver.completion_problems`); each candidate's init record, with its smoke record
   embedded, copied to ``logs/.../inits/<arm>/init_record.json`` (never replaced) and the session's reading per
   candidate (its outliers, lambda, records and engineering completeness) to ``results/moi_round2_calibration.json``.
3. **Freeze** (``configs/.../round2/coefficient_<arm>.json``, refused if it exists): ONLY from the adoption -- the
   adopted init record (by sha256, legal, the session's own), the adoption's run and evidence (its closeout's), the
   records the adoption read (by sha256) re-checked and re-derived -- bound to the rule's identity, the records, the
   report, the init record and the round's structure; ``check`` re-derives it the same way. No value is ever written
   before the records exist: until then the arm's exclusion and coefficient are UNDETERMINED.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from aadistill.training import module_outliers as MOUT  # noqa: E402
from stages.multi_operator_initialization import common as C  # noqa: E402
from stages.multi_operator_initialization import robust_calibration as RCAL  # noqa: E402
from stages.multi_operator_initialization import rounds as R  # noqa: E402

RESULT = C.RESULTS / "moi_round2_calibration.json"


def result_path(rnd: R.Round = R.ROUND2) -> Path:
    """The round's adoption record (``results/moi_round<n>_calibration.json``)."""
    return C.RESULTS / f"moi_round{rnd.n}_calibration.json"
RESULT_SCHEMA = "aadistill.stage1.multi_operator_initialization.round2_calibration/v2"
STEP_SCHEMA = "aadistill.stage1.multi_operator_initialization.r2_calibration_step/v1"
POINTS = RCAL.POINTS
TARGET_RATIO = RCAL.TARGET_RATIO
N_BATCHES = 8
KINDS = ("full", "robust")
#: a block's tensors (the checkpoint's: q/k/v/o, q/k norm, two block norms, gate/up/down) and the outside ones
#: (embedding, final norm): what the loaded student's identity checks and what is trainable (the embedding frozen)
BLOCK_TENSOR_COUNT = 11


class CalibrationError(C.MOIError):
    pass


# ---- what a record must be ------------------------------------------------------------------------------------------

def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def excluded_of(excluded) -> dict:
    """``{point: sorted [logical position]}`` over the points that exclude something (the trainer's layout's form)."""
    return {p: sorted(int(x) for x in v) for p, v in (excluded or {}).items() if v}


def layout_of(arm: str, root: Path = C.REPO) -> dict:
    """The candidate's supervised layout, derived: the expected plan's points, the structure's logical positions and
    the block each executes (D24's shared-block schedule; a width candidate's 36 blocks once each)."""
    from stages.multi_operator_initialization import round2 as R2
    a = R2.arm_entry(arm, root)
    u = C.read_json(Path(root) / C.rel(R2.expected_plan_path(arm)))["units"][0]["config"]
    n = int(a["geometry"]["num_hidden_layers"])
    sched = [int(b) for b in a["depth"]["layer_to_block"]] if "depth" in a else list(range(n))
    if len(sched) != n:
        raise CalibrationError(f"{arm}: a schedule of {len(sched)} entries for {n} logical positions")
    return {"points": list(u["loss"]["module_output"]["points"]), "logical_layers": n, "schedule": sched}


def expected_terms(arm: str, excluded, root: Path = C.REPO) -> dict:
    """``{pass: sorted terms}`` each gradient pass builds (`recal_driver.expected_terms`) for the candidate."""
    from stages.multi_operator_initialization import recal_driver as RD
    return RD.expected_terms(layout_of(arm, root), excluded_of(excluded))


def record_layout(arm: str, excluded, root: Path = C.REPO) -> dict:
    """The layout a record must carry (`recal_driver.trainer_layout`'s form) for the set ``excluded``."""
    lay = layout_of(arm, root)
    return {**lay, "excluded_terms": excluded_of(excluded), "terms": expected_terms(arm, excluded, root)["aux"]}


def trainable(arm: str, root: Path = C.REPO) -> dict:
    """The unique trainable parameters and tensors the structure derives (the embedding frozen: every block tensor and
    the final norm)."""
    from stages.multi_operator_initialization import round2 as R2
    a = R2.arm_entry(arm, root)
    return {"parameters": int(a["final"]["trainable_parameters"]),
            "tensors": int(a["geometry"]["num_parameter_blocks"]) * BLOCK_TENSOR_COUNT + 1}


def init_tensor_count(arm: str, root: Path = C.REPO) -> int:
    """The tensors of the candidate's saved init (every block's, the embedding and the final norm)."""
    from stages.multi_operator_initialization import round2 as R2
    return int(R2.arm_entry(arm, root)["geometry"]["num_parameter_blocks"]) * BLOCK_TENSOR_COUNT + 2


def gram_rho(doc: dict) -> float | None:
    """``sqrt(xx) / sqrt(bb)`` from the record's whole-model Gram entries; None when they cannot give a ratio."""
    w = (doc.get("gram") or {}).get("whole") or {}
    xx, bb = w.get("xx"), w.get("bb")
    if not _num(xx) or not _num(bb) or not float(bb) > 0 or float(xx) < 0:
        return None
    return math.sqrt(float(xx)) / math.sqrt(float(bb))


def expected_inputs(arm: str, init_rec: dict, root: Path = C.REPO) -> dict:
    """The inputs a candidate's calibration reads, derived: its legal init's weights, its config, the pack and the
    teacher its expected plan binds."""
    from stages.multi_operator_initialization import round2 as R2
    u = C.read_json(Path(root) / C.rel(R2.expected_plan_path(arm)))["units"][0]["config"]
    return {"init_model_safetensors_sha256": ((init_rec.get("checkpoint") or {}).get("files_sha256") or {}).get(
                "model.safetensors"),
            "config_sha256": R2.arm_entry(arm, root)["config"]["sha256"],
            "pack_files_sha256": dict(u["lineage"]["data"][0]["files_sha256"]),
            "teacher_weights_sha256": dict(u["lineage"]["teacher"]["weights_sha256"])}


def identity_problems(ident, arm: str, init_rec: dict, implementation: dict, root: Path = C.REPO) -> list[str]:
    """Why ``ident`` is not the calibration identity of ``arm`` (empty when it is): exactly the inputs, the
    implementation and the student; the inputs the derived ones (`expected_inputs`); the implementation
    ``implementation`` (the session's issued files); the student loaded as its file, every tensor of it checked."""
    if not isinstance(ident, dict) or set(ident) != {"inputs", "contract", "student"}:
        return [f"{arm}: the identity is not inputs / contract / student: {sorted(ident) if isinstance(ident, dict) else ident!r}"]
    bad = []
    want = expected_inputs(arm, init_rec, root)
    if not want["init_model_safetensors_sha256"]:
        bad.append(f"{arm}: the init record names no weights")
    for k, v in want.items():
        if ident["inputs"].get(k) != v:
            bad.append(f"{arm}: the identity's {k} is not the candidate's ({str(ident['inputs'].get(k))[:40]})")
    if set(ident["inputs"]) != set(want):
        bad.append(f"{arm}: the identity's inputs are {sorted(ident['inputs'])}, not {sorted(want)}")
    if not implementation or ident["contract"] != implementation:
        bad.append(f"{arm}: the identity's implementation is not the session's issued implementation")
    n = init_tensor_count(arm, root)
    st = ident["student"] or {}
    if st != {"tensors_checked": n, "equal": n, "tied_head": True}:
        bad.append(f"{arm}: the loaded student is not its file's {n} tensors with the head tied: {st}")
    return bad


def batch_problems(doc: dict, *, arm: str, kind: str, batch: dict, excluded, ctx: dict,
                   root: Path = C.REPO) -> list[str]:
    """Why one batch record is not a complete, valid measurement of ``arm``'s ``kind`` passes on ``batch`` under the
    session context ``ctx`` (``identity``, ``allowed`` runs, ``fingerprint``) -- empty when it is (module docstring).
    ``excluded`` is the set the passes must have been built without (``{}`` for the full passes)."""
    from stages.multi_operator_initialization import recal_driver as RD
    if not isinstance(doc, dict):
        return [f"{kind} step {batch.get('step')}: not a record"]
    lay = layout_of(arm, root)
    terms = expected_terms(arm, excluded, root)
    s = doc.get("step")
    bad = [f"{kind} {x}" for x in RD.step_problems(doc, batch=batch, terms=terms, points=lay["points"],
                                                    schema=STEP_SCHEMA)]
    if doc.get("arm") != arm or doc.get("kind") != kind:
        bad.append(f"{kind} step {s}: a record of {doc.get('arm')!r} / {doc.get('kind')!r}, not {arm} / {kind}")
    if doc.get("run_id") not in set(ctx.get("allowed") or ()):
        bad.append(f"{kind} step {s}: made by run {doc.get('run_id')!r}, not one of the session's verified chain")
    if doc.get("identity") != ctx.get("identity"):
        bad.append(f"{kind} step {s}: made under another identity (init, config, pack, teacher, implementation or "
                   "student) than the session's for this candidate")
    if doc.get("layout") != record_layout(arm, excluded, root):
        bad.append(f"{kind} step {s}: built on another layout (points, logical positions, shared-block schedule, "
                   "excluded set or terms) than the candidate's config derives")
    pr = doc.get("parameters") or {}
    fp = ctx.get("fingerprint")
    if not (isinstance(fp, str) and len(fp) == 64 and pr.get("before") == fp and pr.get("after") == fp
            and pr.get("unchanged") is True):
        bad.append(f"{kind} step {s}: the parameters' fingerprint before / after its passes is not the session's "
                   "unchanged one")
    tr = trainable(arm, root)
    if doc.get("unique_trainable_parameters") != tr["parameters"] or doc.get("trainable_tensors") != tr["tensors"]:
        bad.append(f"{kind} step {s}: {doc.get('unique_trainable_parameters')} trainable parameters in "
                   f"{doc.get('trainable_tensors')} tensors, the structure's are {tr['parameters']} in {tr['tensors']}")
    rho = gram_rho(doc)
    if rho is None or not rho > 0:
        bad.append(f"{kind} step {s}: its Gram entries give no positive ratio")
    elif not _num(doc.get("rho")) or abs(float(doc["rho"]) - rho) > 1e-9 * max(1.0, rho):
        bad.append(f"{kind} step {s}: its rho {doc.get('rho')!r} is not its Gram's {rho}")
    return bad


# ---- reading an arm's records -----------------------------------------------------------------------------------------

def registered_batches(root: Path = C.REPO) -> list[dict]:
    from stages.multi_operator_initialization import prep_driver as PD
    return list(PD.mos_diagnostic(root)["batches"]["block_indices"])


def records(evidence: Path, arm: str, kind: str, root: Path = C.REPO) -> tuple[list[dict], list[str]]:
    """The arm's ``kind`` (full / robust) batch records at the registered steps in step order, each with its sha256;
    problems for a missing, unreadable or unregistered file."""
    d = Path(evidence) / arm / "calibration" / kind
    batches = registered_batches(root)
    want = {f"step_{int(b['step']):05d}.json": b for b in batches}
    got = {p.name for p in d.glob("step_*.json")} if d.is_dir() else set()
    bad = [f"{kind}: {n} is not a registered batch's record" for n in sorted(got - set(want))]
    out = []
    for name, b in want.items():
        p = d / name
        if not p.is_file():
            bad.append(f"{kind} step {b['step']}: no record")
            continue
        try:
            doc = C.read_json(p)
        except ValueError as exc:
            bad.append(f"{kind} step {b['step']}: unreadable ({exc})")
            continue
        out.append({"path": C.rel(p, Path(evidence)), "sha256": C.sha256_file(p), "doc": doc, "batch": b})
    out.sort(key=lambda r: int(r["batch"]["step"]))
    return out, bad


def _mean_errors(errs: list[dict]) -> dict:
    return {p: {str(l): statistics.fmean(e[p][l] for e in errs) for l in sorted(errs[0][p])} for p in POINTS}


def outlier_reading(arm: str, evidence: Path, root: Path = C.REPO, *, ctx: dict) -> dict:
    """Step 1 (module docstring) on the arm's checked full records: the persistent set, or ``problems``."""
    r = RCAL.rule(root)
    full, bad = records(evidence, arm, "full", root)
    out = {"arm": arm, "rule": r, "rule_sha256": MOUT.rule_identity(r),
           "records": {"full": {x["path"]: x["sha256"] for x in full}}, "problems": list(bad)}
    for x in full:
        out["problems"] += batch_problems(x["doc"], arm=arm, kind="full", batch=x["batch"], excluded={}, ctx=ctx,
                                          root=root)
    if len(full) != N_BATCHES and not out["problems"]:
        out["problems"].append(f"{len(full)} full-term records, not {N_BATCHES}")
    if out["problems"]:
        return out
    errs = []
    for x in full:
        e, b = RCAL.term_errors(x["doc"])
        out["problems"] += b
        errs.append(e)
    if out["problems"]:
        return out
    try:
        det = {p: MOUT.persistent_upper_outliers([e[p] for e in errs], r) for p in POINTS}
    except MOUT.OutlierInputError as exc:
        out["problems"].append(f"the term errors are not the rule's input: {exc}")
        return out
    excluded = {p: sorted(int(x) for x in det[p]["persistent"]) for p in POINTS}
    sched = layout_of(arm, root)["schedule"]
    out.update(steps=[int(x["batch"]["step"]) for x in full], positions={p: len(errs[0][p]) for p in POINTS},
               counts={p: {str(l): c for l, c in det[p]["counts"].items() if c} for p in POINTS},
               persistent=excluded, retained_counts={p: len(det[p]["retained"]) for p in POINTS},
               excluded_blocks={p: [{"logical_position": l, "parameter_block": sched[l]} for l in v]
                                for p, v in excluded.items() if v},
               scalar=[RCAL.scalar(e, excluded) for e in errs], term_errors_mean_full=_mean_errors(errs),
               per_batch_errors=[{"step": int(x["batch"]["step"]), **{p: {str(l): v for l, v in e[p].items()}
                                                                      for p in POINTS}} for x, e in zip(full, errs)],
               rho_full=[gram_rho(x["doc"]) for x in full])
    out["_full"] = full
    return out


def analyze_arm(arm: str, evidence: Path, root: Path = C.REPO, *, ctx: dict) -> dict:
    """Steps 1-2 (module docstring) on the arm's records, each checked first (`batch_problems`) against the session
    context ``ctx``; ``problems`` names anything that keeps it from a value (never replaced by a default)."""
    out = outlier_reading(arm, evidence, root, ctx=ctx)
    full = out.pop("_full", None)
    if out["problems"]:
        return out
    excluded = out["persistent"]
    any_ex = any(excluded.values())
    out["robust_equals_full"] = not any_ex
    if not any_ex:
        rho = list(out["rho_full"])
        source = "full"
    else:
        rob, bad = records(evidence, arm, "robust", root)
        out["records"]["robust"] = {x["path"]: x["sha256"] for x in rob}
        out["problems"] += bad
        if len(rob) != N_BATCHES and not bad:
            out["problems"].append(f"{len(rob)} robust records, not {N_BATCHES} (the set excludes terms: a real "
                                   "backward of the robust objective is required)")
        for x in rob:
            out["problems"] += batch_problems(x["doc"], arm=arm, kind="robust", batch=x["batch"], excluded=excluded,
                                              ctx=ctx, root=root)
        if out["problems"]:
            return out
        rho = [gram_rho(x["doc"]) for x in rob]
        source = "robust"
        out["rho_robust"] = list(rho)
        out["term_errors_mean_robust"] = {p: {str(l): statistics.fmean(
            float(x["doc"]["passes"]["aux"]["module_by_term"][f"{l}:{p}"]) / int(x["doc"]["passes"]["aux"][
                "module_total"]) for x in rob) for l in range(out["positions"][p]) if l not in set(excluded.get(p, []))}
            for p in POINTS}
    if any(v is None or not math.isfinite(v) or not v > 0 for v in rho):
        out["problems"].append(f"a {source} record gives no finite positive gradient ratio: {rho}")
        return out
    med = statistics.median(rho)
    raw = TARGET_RATIO / med
    if not (math.isfinite(med) and med > 0 and math.isfinite(raw) and raw > 0):
        out["problems"].append(f"the median ratio {med!r} gives no coefficient")
        return out
    lam = RCAL.round_sig(raw)
    out["rho"] = {"source": source, "per_batch": rho, "median": med, "min": min(rho), "max": max(rho)}
    out["lambda"] = {"raw": raw, "value": lam,
                     "rule": "round_2sf(0.25 / median_b rho_b) (robust_calibration.json :: lambda_rule)"}
    out["weighted"] = {"lambda_x_rho_full": RCAL.spread(lam * x for x in out["rho_full"]),
                       "lambda_x_rho_used": RCAL.spread(lam * x for x in rho)}
    out["retained_supervision"] = {p: out["retained_counts"][p] for p in POINTS}
    del full
    return out


# ---- the session context on the dev box --------------------------------------------------------------------------------

def run_dir(run_id: str, root: Path = C.REPO) -> Path:
    return Path(root) / C.rel(C.LOGS / "runs" / run_id)


def issued_implementation(run_id: str, root: Path = C.REPO) -> dict:
    """The calibration's implementation files as the session's authorization issued them: their sha256 at the
    authorization's ``provenance_commit`` (git, dev box). Raises when it cannot be read."""
    from stages.multi_operator_initialization import r2_prep_driver as D
    p = run_dir(run_id, root) / "governance" / "authorization.json"
    if not p.is_file():
        raise CalibrationError(f"{run_id} has no governance/authorization.json")
    commit = C.read_json(p).get("provenance_commit")
    if not isinstance(commit, str) or not commit:
        raise CalibrationError(f"{run_id}'s authorization names no provenance commit")
    out = {}
    for f in D.IMPLEMENTATION_FILES:
        r = subprocess.run(["git", "-C", str(root), "show", f"{commit}:{f}"], capture_output=True)
        if r.returncode != 0:
            raise CalibrationError(f"{f} is not readable at {commit[:12]}: {r.stderr.decode()[:200]}")
        import hashlib
        out[f] = hashlib.sha256(r.stdout).hexdigest()
    return out


def chain_problems(chain: list, root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> list[str]:
    """Every run of a session's chain is an issued run of the round's prep kind (``moi_r<n>_prep``)."""
    bad = []
    for r in chain:
        p = run_dir(str(r), root) / "governance" / "authorization.json"
        if not isinstance(r, str) or not r or not p.is_file():
            bad.append(f"run {r!r} of the chain has no authorization")
            continue
        k = (C.read_json(p).get("stage_conditions") or {}).get("kind")
        if k != rnd.kinds["prep"]:
            bad.append(f"run {r} was issued for {k!r}, not {rnd.kinds['prep']}")
    return bad


def session_context(arm: str, out: Path, init_rec: dict, root: Path = C.REPO) -> tuple[dict, list[str]]:
    """``(ctx, problems)``: what ``arm``'s records are checked against (module docstring), from the session's report
    and the candidate's init record."""
    p = Path(out) / "report.json"
    rep = C.read_json(p) if p.is_file() else {}
    bad = [] if rep.get("status") == "COMPLETE" else [f"the session's report is {rep.get('status')!r}, not COMPLETE"]
    chain = [rep.get("run_id"), *(rep.get("attempt_chain") or [])]
    bad += chain_problems(chain, root, R.of_arm(arm))
    impl = ((rep.get("contract") or {}).get("implementation_sha256")) or {}
    try:
        issued = issued_implementation(str(rep.get("run_id")), root)
        if impl != issued:
            bad.append("the report's implementation is not the one the session's authorization issued")
    except CalibrationError as exc:
        bad.append(str(exc))
    cal = (rep.get("calibration") or {}).get(arm) or {}
    ident, fp = cal.get("identity"), cal.get("fingerprint")
    bad += identity_problems(ident, arm, init_rec, impl, root)
    if not (isinstance(fp, str) and len(fp) == 64):
        bad.append(f"{arm}: the report records no parameters' fingerprint")
    return {"identity": ident, "allowed": {x for x in chain if isinstance(x, str) and x}, "fingerprint": fp}, bad


def evidence_of(run_id: str, root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> Path:
    """A COMPLETE prep session's (the round's ``moi_r<n>_prep``) secured evidence on the dev box (its closeout's
    ``scr``/store/out)."""
    p = run_dir(run_id, root) / "closeout" / "session_completion.json"
    if not p.is_file():
        raise CalibrationError(f"{run_id} has no closeout session_completion.json")
    doc = C.read_json(p)
    if doc.get("kind") != rnd.kinds["prep"] or doc.get("status") != "COMPLETE" or doc.get("run_id") != run_id:
        raise CalibrationError(f"{run_id} is a {doc.get('kind')!r} session closed {doc.get('status')!r}, not a "
                               f"COMPLETE {rnd.kinds['prep']}")
    return Path(doc["scr"]) / "store" / "out"


def _session_record(out: Path, arm: str) -> dict:
    rec = C.read_json(Path(out) / arm / "init_record.json")
    rec["vllm_smoke"] = C.read_json(Path(out) / arm / "checks" / "vllm_smoke.json")
    return rec


# ---- adopt / freeze / check --------------------------------------------------------------------------------------------

def _readout(a: dict) -> dict:
    keep = ("persistent", "counts", "excluded_blocks", "retained_counts", "positions", "rho_full", "rho_robust", "rho",
            "lambda", "weighted", "scalar", "term_errors_mean_full", "term_errors_mean_robust", "robust_equals_full",
            "records", "rule_sha256", "steps")
    return {k: a[k] for k in keep if k in a}


def adopt(run_id: str, root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict:
    """Step 0 (module docstring): never replaces an adopted record; refused unless the closeout is COMPLETE and the
    evidence complete on every check."""
    from stages.multi_operator_initialization import r2_prep_driver as D
    from stages.multi_operator_initialization import round2 as R2
    out = evidence_of(run_id, root, rnd)
    rep = C.read_json(out / "report.json")
    if rep.get("run_id") != run_id:
        raise CalibrationError(f"the evidence's report is run {rep.get('run_id')!r}'s, not {run_id}")
    bad = D.completion_problems(out, root, rnd)
    if bad:
        raise CalibrationError(f"{run_id}: the session's evidence is not complete: {dict(list(bad.items())[:4])}")
    arms = {}
    for arm in R2.arm_names(root, rnd):
        rec = _session_record(out, arm)
        probs = R2.record_problems(arm, rec, root)
        if probs:
            raise CalibrationError(f"{arm}: the record is not legal: {probs}")
        dest = Path(root) / C.rel(R2.adopted_path(arm))
        if dest.exists():
            if C.read_json(dest) != rec:
                raise CalibrationError(f"{C.rel(dest)} exists with other content: an adopted record is never replaced")
        else:
            C.write_json(dest, rec)
        ctx, cb = session_context(arm, out, rec, root)
        a = analyze_arm(arm, out, root, ctx=ctx) if not cb else {"problems": cb}
        if a["problems"]:
            raise CalibrationError(f"{arm}: the calibration does not stand: {a['problems'][:4]}")
        eng = C.read_json(out / arm / "calibration" / "engineering.json")
        ep = D.engineering_problems(eng, arm=arm, ctx=ctx, weight=a["lambda"]["value"], excluded=a["persistent"],
                                    root=root)
        arms[arm] = {"init_record": {"path": C.rel(dest), "sha256": C.sha256_file(dest)},
                     "report_sha256": C.sha256_file(out / "report.json"), **_readout(a),
                     "engineering": D.engineering_summary(eng), "engineering_problems": ep,
                     "engineering_sha256": C.sha256_file(out / arm / "calibration" / "engineering.json")}
    doc = {"schema": RESULT_SCHEMA, "run_id": run_id, "attempt_chain": rep.get("attempt_chain") or [],
           "evidence": str(out), "report_sha256": C.sha256_file(out / "report.json"), "computed_utc": C.utc(),
           "arms": arms, "memory_trace": rep.get("memory_trace"), "host": rep.get("host"),
           "next": f"round2_calibration.py freeze --arm <arm> per candidate, then {R2.cli(rnd)} write, then "
                   f"{R2.cli(rnd)} formal --arm <arm>", "authorizes": "nothing"}
    C.write_json(Path(root) / C.rel(result_path(rnd)), doc)
    return doc


def adopted(arm: str, root: Path = C.REPO) -> tuple[dict, dict, Path, dict, list[str]]:
    """``(adoption, adopted init record, evidence, ctx, problems)``: the adoption's entry for ``arm`` with the adopted
    record it names (by sha256, legal, the session's own) and the session context of its evidence (its closeout's)."""
    from stages.multi_operator_initialization import round2 as R2
    rnd = R.of_arm(arm)
    p = Path(root) / C.rel(result_path(rnd))
    if not p.is_file():
        return {}, {}, Path(), {}, [f"no {C.rel(result_path(rnd))}: the prep session has not been adopted"]
    res = C.read_json(p)
    entry = (res.get("arms") or {}).get(arm)
    if res.get("schema") != RESULT_SCHEMA or not entry:
        return res, {}, Path(), {}, [f"{C.rel(result_path(rnd))} is not an adoption of {arm}"]
    bad = []
    try:
        ev = evidence_of(str(res.get("run_id")), root, rnd)
    except CalibrationError as exc:
        return res, {}, Path(), {}, [str(exc)]
    if str(ev) != str(res.get("evidence")):
        bad.append(f"the adoption names evidence {res.get('evidence')}, its run's closeout {ev}")
    ip = Path(root) / C.rel(R2.adopted_path(arm))
    if not ip.is_file():
        return res, {}, ev, {}, bad + [f"{arm}'s init is not adopted"]
    rec = C.read_json(ip)
    if C.sha256_file(ip) != (entry.get("init_record") or {}).get("sha256"):
        bad.append(f"{C.rel(ip)} is not the record the adoption bound")
    bad += R2.record_problems(arm, rec, root)
    if not ev.is_dir():
        return res, rec, ev, {}, bad + [f"the adoption's evidence {ev} is not on this machine"]
    if _session_record(ev, arm) != rec:
        bad.append(f"the adopted record is not the session's own {arm}/init_record.json")
    if C.sha256_file(ev / "report.json") != entry.get("report_sha256"):
        bad.append("the session's report is not the one the adoption read")
    ctx, cb = session_context(arm, ev, rec, root)
    return res, rec, ev, ctx, bad + cb


def _bound(arm: str, root: Path) -> dict:
    from stages.multi_operator_initialization import round2 as R2
    from stages.multi_operator_initialization import round2_structure as R2S
    return {"design": {"path": C.rel(R2.design_path(arm)), "sha256_at_freeze": C.sha256_file(Path(root) / C.rel(
                R2.design_path(arm)))},
            "structure": {"path": C.rel(R2S.structure_path(R.of_arm(arm))),
                          "sha256": C.sha256_file(Path(root) / C.rel(R2S.structure_path(R.of_arm(arm))))},
            "calibration_design": {"path": C.rel(RCAL.DESIGN), "sha256": C.sha256_file(Path(root) / C.rel(RCAL.DESIGN))}}


def freeze(arm: str, root: Path = C.REPO) -> dict:
    """Step 3: the arm's record written once, from the adoption only (refused if it exists, the adoption does not
    stand, or the re-derived reading has a problem or is not the adoption's)."""
    from stages.multi_operator_initialization import round2 as R2
    p = Path(root) / C.rel(R2.coefficient_path(arm))
    if p.exists():
        raise CalibrationError(f"{C.rel(p)} exists: a frozen record is never replaced")
    res, rec, ev, ctx, bad = adopted(arm, root)
    if bad:
        raise CalibrationError(f"{arm}: not freezable: {bad[:4]}")
    a = analyze_arm(arm, ev, root, ctx=ctx)
    entry = res["arms"][arm]
    if a["problems"]:
        raise CalibrationError(f"{arm}: not freezable: {a['problems'][:4]}")
    if a["records"] != entry.get("records") or a["persistent"] != entry.get("persistent") or \
            a["lambda"] != entry.get("lambda"):
        raise CalibrationError(f"{arm}: the evidence re-derives other records, another set or another lambda than "
                               "the adoption read")
    ex = {k: v for k, v in a["persistent"].items() if v} or None
    doc = {"schema": R2.COEFFICIENT_SCHEMA, "status": "FROZEN", "arm": arm, "run_id": res["run_id"],
           "attempt_chain": res.get("attempt_chain") or [], "frozen_utc": C.utc(),
           "by": f"the registered rules (round{R.of_arm(arm).n}.json :: objective), no discretion",
           "excluded_terms": ex, "weight": a["lambda"]["value"], "lambda": a["lambda"], "rho": a["rho"],
           "persistent": a["persistent"], "counts": a["counts"], "excluded_blocks": a["excluded_blocks"],
           "retained_counts": a["retained_counts"], "rule": a["rule"], "rule_sha256": a["rule_sha256"],
           "evidence": str(ev), "records": a["records"], "report_sha256": entry["report_sha256"],
           "init_record": dict(entry["init_record"]), "bound": _bound(arm, root),
           "role": "the arm's training objective for all 9,701 steps: 0.25 CE + KD + weight x L_MOS^robust over the "
                   "terms not excluded; the excluded terms diagnosed without gradient"}
    C.write_json(p, doc)
    return doc


def standing_problems(rec: dict, root: Path = C.REPO) -> list[str]:
    """A frozen record stands when its adoption still stands (`adopted`) and its records -- each re-checked -- still
    hash to what it froze and re-derive its set and weight under the same rule and structure."""
    arm = rec.get("arm")
    res, init, ev, ctx, bad = adopted(arm, root)
    if bad:
        return bad
    if res.get("run_id") != rec.get("run_id") or str(ev) != rec.get("evidence") or \
            (res["arms"][arm].get("init_record") or {}) != rec.get("init_record") or \
            res["arms"][arm].get("report_sha256") != rec.get("report_sha256"):
        bad.append("the frozen record is not the adoption's run, evidence, init record and report")
    a = analyze_arm(arm, ev, root, ctx=ctx)
    bad += list(a["problems"])
    if a.get("records") != rec.get("records"):
        bad.append("the evidence's records are not the ones the record froze")
    if a.get("rule_sha256") != rec.get("rule_sha256"):
        bad.append("the outlier rule changed since the freeze")
    ex = {k: v for k, v in (a.get("persistent") or {}).items() if v} or None
    if ex != rec.get("excluded_terms") or (a.get("lambda") or {}).get("value") != rec.get("weight"):
        bad.append("the records re-derive another set or weight than the frozen one")
    st = rec.get("bound", {}).get("structure", {})
    if st.get("sha256") != C.sha256_file(Path(root) / st.get("path", "")):
        bad.append(f"the round-{R.of_arm(arm).n} structure changed since the freeze")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("adopt", "analyze", "freeze", "check"))
    ap.add_argument("--arm", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--round", type=int, default=2, help="the numbered round of the session to adopt (default 2)")
    a = ap.parse_args(argv)
    if a.cmd == "adopt":
        if not a.run_id:
            ap.error("adopt needs --run-id")
        d = adopt(a.run_id, rnd=R.get(a.round))
        print(json.dumps({k: {x: v.get(x) for x in ("persistent", "lambda", "engineering_problems")}
                          for k, v in d["arms"].items()}, indent=1, default=str))
        return 0
    if not a.arm:
        ap.error(f"{a.cmd} needs --arm")
    if a.cmd == "analyze":
        _res, _rec, ev, ctx, bad = adopted(a.arm)
        doc = {"problems": bad} if bad else analyze_arm(a.arm, ev, ctx=ctx)
        print(json.dumps(doc, indent=1, default=str)[:20000])
        return 1 if doc["problems"] else 0
    if a.cmd == "freeze":
        d = freeze(a.arm)
        print(f"FROZEN {a.arm}: excluded {d['excluded_terms']}, weight {d['weight']}")
        return 0
    from stages.multi_operator_initialization import round2 as R2
    p = C.REPO / C.rel(R2.coefficient_path(a.arm))
    if not p.is_file():
        print(f"UNDETERMINED: {C.rel(p)} does not exist")
        return 1
    bad = standing_problems(C.read_json(p))
    print("REFUSED: " + "; ".join(bad) if bad else "the frozen record stands")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
