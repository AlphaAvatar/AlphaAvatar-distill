#!/usr/bin/env python3
"""Multi-operator initialization's sessions (study MOI): grant, one-use artifact, launch, closeout, resume staging
($0 except a granted launch).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/launch.py \\
        {budget|grant|issue|launch|closeout|position|stage-resume} --kind <kind> [--arm <arm>] ...

Two kinds on DMR1's session mechanism (`stages.depth_merge.session`; the container disk, no network volume), each
funded by its own grant (``logs/stages/stage-1/multi_operator_initialization/budget/approvals/<kind>_grant.json``) --
NONE EXISTS; the round is READY_FOR_REVIEW:

* ``moi_prep`` (one L40S, `prep_driver`): the hybrid's untrained init built once from the original teacher (width ->
  depth), gated against FAA's Q24 bytes, durable on the relay with its record, smoke-loaded in vLLM with the recurrent
  plugin; then its coefficient's measurement on MOS's eight registered batches and its engineering steps (memory,
  step time). The coefficient is computed and frozen on the dev box afterwards (`calibration.py`).
* ``moi_train`` (two L40S on ONE pod, a pair kind): the hybrid (GPU 0, its own design) and Q24 + MOS seed 20260801
  (GPU 1, the registered second-seed design: ``kind_designs`` per arm) trained at the same time, one independent
  single-GPU training process each (`depth_merge.pair_driver` around `depth_merge.train_driver`), released together by
  the start barrier once both are READY (the hybrid's READY includes its own engine check); each arm's final durable and
  evaluated in both modes on its own GPU. With ``--arm`` the kind runs one arm alone -- only a later attempt that resumes
  an arm the pair released, never the first training.

The issue runs each kind's own pre-issue checks (``Variant.issue_checks``): ``moi_prep`` refuses once the init is
adopted and the coefficient frozen; ``moi_train`` refuses until the hybrid's init is adopted and legal, its coefficient
frozen and standing, its formal plan the derivation and different from the expected plan only in those fields, the
second seed's plan the derivation and MOS's 3.8 standing for it (`coefficients`), and the prep session's engineering
complete: every registered case OK with its registered number of valid measured steps on the registered worst-case
batch (`prep_driver.engineering_problems`, re-derived from the secured record). An expected plan is never issued. Dollar amounts live in
the proposals and grants, never here. ``issue`` and ``launch`` are authorization actions: a preparation round runs
``budget`` only.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from shared import study_engineering as SE  # noqa: E402
from stages.depth_merge import session as S  # noqa: E402
from stages.multi_operator_initialization import common as C  # noqa: E402

ROUND = C.rel(C.ROUND)
DESIGN = C.rel(C.DESIGN)
SEED2_DESIGN = C.rel(C.SEED2_DESIGN)
PREP, TRAIN = C.kinds()["prep"], C.kinds()["train"]
RECAL = C.recal_session()["kind"]
ROBUST = C.robust_train_session()["kind"]
ROBUST_DESIGN = C.rel(C.ROBUST_RECIPE)
ARMS = C.pair_arms()
HYBRID = C.hybrid_arm()
GIB = 2 ** 30
DEV_BOX_RESERVE_BYTES = 2 * GIB
SCRIPTS = tuple(f"scripts/stages/stage-1/multi_operator_initialization/{n}" for n in (
    "__init__.py", "common.py", "structure.py", "design.py", "compat.py", "coefficients.py", "plans.py", "inits.py",
    "calibration.py", "prep_driver.py", "quote.py", "analysis.py", "launch.py", "robust_calibration.py",
    "recal_driver.py", "recal_analysis.py", "takeover.py", "robust_recipe.py", "compat_tree.py")) + tuple(
    f"scripts/stages/stage-1/module_output_supervision/{n}" for n in (
        "__init__.py", "common.py", "design.py", "plans.py", "driver.py", "diagnostic.py", "numerics_resources.py",
        "analysis.py", "launch.py")) + (
    "scripts/stages/stage-1/ffn_attention_allocation/__init__.py",
    "scripts/stages/stage-1/ffn_attention_allocation/common.py",
    "scripts/stages/stage-1/ffn_attention_allocation/inits.py",
    "scripts/stages/stage-1/ffn_attention_allocation/build_driver.py",
    "scripts/stages/stage-1/ffn_attention_allocation/analysis.py",
    "scripts/stages/stage-1/single_operator_budget/phase1_driver.py",
    "scripts/stages/stage-1/single_operator_budget/structures.py",
    "scripts/stages/stage-2/teacher_modes/full_search.py", "scripts/shared/pod/teacher_cache.py")


def prep_conditions(root: Path) -> dict:
    """The records the prep artifact binds by sha256 (setup re-derives them from the pod's checkout): the hybrid's
    expected plan (its unit config), MOS's design (the registered batches), FAA's Q24 init record (the gates' bytes)
    and the selection, structure and recurrent config the build reads."""
    from stages.multi_operator_initialization import plans as P
    return {"expected_plan_sha256": SE.sha256_file(Path(root) / C.rel(P.hybrid_expected_path())),
            "mos_design_sha256": SE.sha256_file(C.source_path("design", root)),
            "q24_init_record_sha256": SE.sha256_file(C.source_path("q24_init_record", root))}


def prep_completion(out: Path) -> dict:
    """Why the prep session is not complete on its secured files (empty when it is): the report COMPLETE, the init
    record legal with its smoke record (`inits.record_problems`), every registered batch's record and the engineering
    record present and made under the report's identity and run."""
    from stages.multi_operator_initialization import inits as I
    from stages.multi_operator_initialization import prep_driver as PD
    out = Path(out)
    bad = {}
    rep = C.read_json(out / "report.json") if (out / "report.json").is_file() else {}
    if rep.get("status") != "COMPLETE":
        bad["report"] = f"the driver's report is {rep.get('status')!r}, not COMPLETE"
    rp, sp = out / HYBRID / "init_record.json", out / HYBRID / "checks" / "vllm_smoke.json"
    if not rp.is_file():
        bad["init"] = "no init record"
    else:
        probs = I.record_problems(HYBRID, C.read_json(rp), smoke=C.read_json(sp) if sp.is_file() else None)
        if probs:
            bad["init"] = probs
    allowed = {rep.get("run_id"), *(rep.get("attempt_chain") or [])} - {None}
    for b in PD.mos_diagnostic()["batches"]["block_indices"]:
        p = PD.step_path(out, int(b["step"]))
        r = C.read_json(p) if p.is_file() else {}
        if r.get("identity") != rep.get("identity") or r.get("run_id") not in allowed:
            bad[f"batch:{b['step']}"] = "missing, or made under another identity or run"
    eng = out / "calibration" / "engineering.json"
    doc = C.read_json(eng) if eng.is_file() else None
    if doc is None or doc.get("identity") != rep.get("identity"):
        bad["engineering"] = "missing or made under another identity"
    elif PD.engineering_problems(doc):
        bad["engineering"] = PD.engineering_problems(doc)
    return bad


def prep_admission(image_digest: str, *, scr: Path, provider=None) -> tuple[bool, str]:
    """The drawn container's memory before setup (MOS `numerics_resources.container_admission`) against
    `prep_driver.resource_plan`'s ``container_min_bytes``: setup's measured footprint plus the driver gate's own need,
    so a container admitted here is one the gate admits after setup."""
    from stages.module_output_supervision import numerics_resources as NR
    from stages.multi_operator_initialization import prep_driver as PD
    need = int(PD.resource_plan()["container_min_bytes"])
    return NR.container_admission(image_digest, scr=scr, min_bytes=need, provider=provider)


def resources_problems(root: Path = REPO) -> list[str]:
    """The prep kind's Container Disk against the plan's disk quota need (the one quota known before a pod exists)."""
    from stages.multi_operator_initialization import prep_driver as PD
    plan = PD.resource_plan(root)
    disk = int(C.round_doc(root)["gpu"]["container_disk_gb"]["prep"])
    q = int(plan["disk"]["quota_need_bytes"])
    return [] if disk * 10 ** 9 >= q else [f"the prep kind's {disk} GB Container Disk is less than setup's bound plus "
                                           f"the driver's disk need ({q / 1e9:.1f} GB)"]


def _account(pos: dict) -> list[str]:
    if not pos:
        return ["no live position read"]

    def n(x) -> int:
        return len(x) if isinstance(x, (list, tuple)) else int(x or 0)
    bad = []
    if n(pos.get("account_pods")):
        bad.append(f"the account holds pod(s) {pos.get('account_pods')}: reconcile before any session")
    if n(pos.get("account_volumes")):
        bad.append(f"the account holds network volume(s) {pos.get('account_volumes')}")
    return bad


def _dev_box(kind: str, dev: dict | None) -> list[str]:
    if dev is None:
        from stages.depth_merge import storage as STO
        dev = STO.dev_box_live()
    need = int(S.evidence_bound_gib(kind, VARIANT) * GIB) + DEV_BOX_RESERVE_BYTES
    return [] if int(dev["free_bytes"]) >= need else [
        f"the dev box has {dev['free_gib']} GiB free, less than the session's evidence bound and the 2 GiB reserve"]


def _derivations(root: Path, formal: bool = True) -> list[str]:
    """The structure, selection, recurrent config, designs and plans are this tree's derivations (``formal=False``:
    the expected plans only -- the recalibration reads the hybrid's expected unit config, never round 1's formal
    plan or its coefficient)."""
    from stages.multi_operator_initialization import design as D
    from stages.multi_operator_initialization import plans as P
    from stages.multi_operator_initialization import structure as ST
    bad = []
    doc, sel, text = ST.build(root)
    for p, t in ((C.STRUCTURE, ST.render(doc)), (C.SELECTION, ST.render(sel)), (C.RECURRENT_CONFIG, text)):
        if (Path(root) / C.rel(p)).read_text() != t:
            bad.append(f"{C.rel(p)} is not the derivation")
    for p, fn in D.FILES.values():
        if (Path(root) / C.rel(p)).read_text() != C.dumps(fn(root)):
            bad.append(f"{C.rel(p)} is not the derivation")
    try:
        files = P.outputs(root, formal_hybrid=formal and P.hybrid_formal_path().is_file())
    except Exception as exc:                                    # noqa: BLE001
        return bad + [f"the plans do not derive: {exc}"]
    if not formal:                                              #: the plans themselves, not round 1's diff records
        files = {p: t for p, t in files.items() if C.rel(p).startswith(C.rel(C.PLANS) + "/")}
    bad += [f"{C.rel(p)} is not the derivation" for p, t in files.items() if not p.is_file() or p.read_text() != t]
    return bad


def prep_ready(arm: str | None, request: dict | None = None, root: Path = REPO, *, dev: dict | None = None) -> dict:
    """``moi_prep``'s pre-issue checks: every derived record is the derivation; the build or the calibration is still
    owed (a session after both decides nothing); no pod or volume; the dev box keeps its reserve."""
    from stages.multi_operator_initialization import inits as I
    request = request or {}
    adopted = (Path(root) / I.adopted_path(HYBRID)).is_file()
    frozen = (Path(root) / C.rel(C.COEFFICIENT)).is_file()
    checks = {"derivations": _derivations(root), "resources": resources_problems(root),
              "owed": ([f"the init is adopted and the coefficient frozen ({C.rel(C.COEFFICIENT)}): nothing is owed"]
                       if adopted and frozen else []),
              "account": _account(request.get("position") or {}), "dev_box": _dev_box(PREP, dev)}
    problems = [f"{k}: {x}" for k, v in checks.items() for x in v]
    return {"schema": "aadistill.stage1.multi_operator_initialization.readiness/v1", "kind": PREP,
            "checked_utc": C.utc(), "ok": not problems, "problems": problems, "checks": checks}


def engineering_problems(root: Path = REPO) -> list[str]:
    """The prep session's engineering steps, from the committed calibration (re-derived from the secured records by
    `calibration.coefficient_problems`): ``engineering_problems`` empty -- every registered case OK with its registered
    number of valid measured steps on the registered worst-case batch (`prep_driver.engineering_problems`). A missing
    field is not a pass."""
    from stages.multi_operator_initialization import calibration as CAL
    p = Path(root) / C.rel(CAL.RESULT)
    if not p.is_file():
        return ["no results/moi_calibration.json: the prep session has not been run and analyzed"]
    doc = C.read_json(p)
    if "engineering_problems" not in doc:
        return ["the calibration states no engineering completeness (engineering_problems): re-analyze"]
    return list(doc["engineering_problems"])


def train_ready(arm: str | None, request: dict | None = None, root: Path = REPO, *, dev: dict | None = None) -> dict:
    """``moi_train``'s pre-issue checks (module docstring)."""
    from stages.multi_operator_initialization import coefficients as K
    from stages.multi_operator_initialization import inits as I
    from stages.multi_operator_initialization import plans as P
    request = request or {}
    ip = Path(root) / I.adopted_path(HYBRID)
    init = (["the hybrid's init is NOT BUILT (no adopted record): moi_prep builds it"] if not ip.is_file() else
            I.record_problems(HYBRID, C.read_json(ip), root))
    formal = []
    if not P.hybrid_formal_path().is_file():
        formal = ["no formal hybrid plan (plans.py write --formal-hybrid, after the adoption and the freeze)"]
    else:
        formal = P.formal_problems(C.read_json(P.hybrid_formal_path()), C.read_json(P.hybrid_expected_path()))
    checks = {"derivations": _derivations(root), "hybrid_init": init,
              "hybrid_coefficient": K.problems(C.read_json(Path(root) / DESIGN), HYBRID, root),
              "hybrid_formal_plan": formal, "seed2_coefficient": K.seed2_problems(root),
              "engineering": engineering_problems(root),
              "account": _account(request.get("position") or {}), "dev_box": _dev_box(TRAIN, dev)}
    problems = [f"{k}: {x}" for k, v in checks.items() for x in v]
    return {"schema": "aadistill.stage1.multi_operator_initialization.readiness/v1", "kind": TRAIN, "arms": list(ARMS),
            "checked_utc": C.utc(), "ok": not problems, "problems": problems, "checks": checks}


def recal_conditions(root: Path) -> dict:
    """The records the recalibration artifact binds by sha256: the hybrid's expected plan (its unit config), MOS's
    design (the registered batches), the adopted init record, Robust MOS Calibration's design and its frozen
    exclusion."""
    from stages.multi_operator_initialization import compat as CO
    from stages.multi_operator_initialization import inits as I
    from stages.multi_operator_initialization import plans as P
    from stages.multi_operator_initialization import recal_driver as RD
    from stages.multi_operator_initialization import robust_calibration as RC
    root = Path(root)
    return {"expected_plan_sha256": SE.sha256_file(root / C.rel(P.hybrid_expected_path())),
            "mos_design_sha256": SE.sha256_file(C.source_path("design", root)),
            "init_record_sha256": SE.sha256_file(root / I.adopted_path(HYBRID)),
            "robust_design_sha256": SE.sha256_file(root / C.rel(C.ROBUST_DESIGN)),
            "robust_exclusion_sha256": SE.sha256_file(root / C.rel(C.ROBUST_EXCLUSION)),
            #: what the pod's contract re-derives the sets from and reuses the full readings by (`recal_driver.contract`):
            #: the derived analysis, the sealed calibration's committed result and the term's compatibility record
            "robust_analysis_sha256": SE.sha256_file(root / C.rel(RC.RESULT)),
            "sealed_calibration_sha256": SE.sha256_file(root / C.rel(RD.SEALED)),
            "recurrent_compat_sha256": SE.sha256_file(root / C.rel(CO.RECURRENT_OUT))}


def recal_completion(out: Path) -> dict:
    """Why the recalibration session is not complete on its secured files (empty when it is): the report COMPLETE, and
    every registered batch's record present, made under the report's identity by a run of its chain, and a complete,
    valid measurement (`recal_driver.step_problems`)."""
    from stages.multi_operator_initialization import prep_driver as PD
    from stages.multi_operator_initialization import recal_driver as RD
    out = Path(out)
    bad = {}
    rep = C.read_json(out / "report.json") if (out / "report.json").is_file() else {}
    if rep.get("status") != "COMPLETE":
        bad["report"] = f"the driver's report is {rep.get('status')!r}, not COMPLETE"
    allowed = {rep.get("run_id"), *(rep.get("attempt_chain") or [])} - {None}
    terms = ((rep.get("contract") or {}).get("expected_terms")) or {}
    points = (((rep.get("contract") or {}).get("layout")) or {}).get("points") or []
    for b in PD.mos_diagnostic()["batches"]["block_indices"]:
        p = RD.step_path(out, int(b["step"]))
        r = C.read_json(p) if p.is_file() else {}
        why = RD.step_problems(r, batch=b, terms=terms, points=points, schema=RD.STEP_SCHEMA) if r and terms else \
            ["missing"]
        if r.get("identity") != rep.get("identity") or r.get("run_id") not in allowed:
            why.append("made under another identity or run")
        if why:
            bad[f"batch:{b['step']}"] = "; ".join(why[:3])
    return bad


def recal_ready(arm: str | None, request: dict | None = None, root: Path = REPO, *, dev: dict | None = None) -> dict:
    """``moi_recal``'s pre-issue checks: the frozen exclusion is this tree's analysis, re-derived from the raw sealed
    records (dev box); the pod's portable contract holds on this tree (it excludes something for the hybrid, the
    bound records re-derive, the implementation and init are the sealed calibration's); the hybrid's init is adopted
    and legal; the measurement is still owed (no committed robust lambda); no
    pod or volume; the dev box keeps its reserve."""
    from stages.multi_operator_initialization import inits as I
    from stages.multi_operator_initialization import recal_analysis as RA
    from stages.multi_operator_initialization import robust_calibration as RC
    from stages.multi_operator_initialization import recal_driver as RD
    request = request or {}
    root = Path(root)
    #: the dev box's check (the raw sealed records re-read and re-hashed, the analysis re-derived from them, the frozen
    #: sets its) beside the pod's portable contract on the same tree (`recal_driver.contract`)
    exclusion = RC.check(root)
    try:
        RD.contract(root)
        pod_contract = []
    except RD.DriverError as exc:
        pod_contract = [str(exc)]
    ip = root / I.adopted_path(HYBRID)
    init = (["the hybrid's init is not adopted"] if not ip.is_file() else I.record_problems(HYBRID, C.read_json(ip), root))
    done = root / C.rel(RA.LAMBDA_RESULT)
    checks = {"derivations": _derivations(root, formal=False), "exclusion": exclusion, "pod_contract": pod_contract,
              "hybrid_init": init,
              "owed": ([f"{C.rel(RA.LAMBDA_RESULT)} exists: the robust lambda is measured"] if done.is_file() else []),
              "account": _account(request.get("position") or {}), "dev_box": _dev_box(RECAL, dev)}
    problems = [f"{k}: {x}" for k, v in checks.items() for x in v]
    return {"schema": "aadistill.stage1.multi_operator_initialization.readiness/v1", "kind": RECAL,
            "checked_utc": C.utc(), "ok": not problems, "problems": problems, "checks": checks}


def robust_plan_problems(root: Path = REPO) -> list[str]:
    """The robust recipe's committed plan binds what the recipe is: the hybrid's adopted init, the frozen coefficient by
    sha256 at its weight, and the design's term (the frozen exclusion, the diagnostic) in the unit config -- a frozen
    7.2 that the config does not apply, or a full-MOS config at 7.2, refuses."""
    from stages.depth_merge import plan as PL
    from stages.multi_operator_initialization import inits as I
    root = Path(root)
    p = PL.out_path(HYBRID, ROBUST_DESIGN)
    if not p.is_file():
        return [f"no robust plan ({C.rel(p)}: plans.py write)"]
    plan, d = C.read_json(p), C.read_json(root / ROBUST_DESIGN)
    rec = C.read_json(root / C.rel(C.ROBUST_COEFFICIENT))
    bad = []
    mo = plan["units"][0]["config"]["loss"]["module_output"]
    want = {**d["arms"][HYBRID]["module_output"]["config"], "weight": float(rec["weight"])}
    if mo != want:
        bad.append(f"the plan's term {mo} is not the design's robust term at the frozen weight {want}")
    if not (mo.get("excluded_terms") or {}) or mo.get("excluded_terms") != rec["objective"]["excluded_terms"]:
        bad.append("the plan's term does not exclude the frozen set: 7.2 is the robust objective's coefficient only")
    c = plan.get("coefficient") or {}
    if c.get("record") != C.rel(C.ROBUST_COEFFICIENT) or c.get("sha256") != SE.sha256_file(root / C.rel(
            C.ROBUST_COEFFICIENT)) or c.get("weight") != rec["weight"]:
        bad.append("the plan does not bind the frozen robust coefficient by sha256 at its weight")
    ir = plan.get("init_record") or {}
    adopted = root / I.adopted_path(HYBRID)
    if ir.get("path") != I.adopted_path(HYBRID) or not adopted.is_file() or ir.get("sha256") != SE.sha256_file(adopted) \
            or ir.get("model_safetensors_sha256") != C.read_json(adopted)["checkpoint"]["files_sha256"]["model.safetensors"]:
        bad.append("the plan does not bind the hybrid's adopted untrained init (its record and its weights' sha256)")
    if plan.get("relay_prefix_root") != d["storage"]["relay_prefix_root"]:
        bad.append("the plan's relay root is not the recipe's own")
    return bad


def robust_measurement_problems(root: Path = REPO) -> list[str]:
    """Dev box: the measurement re-derives from its secured records now exactly as committed (`recal_analysis`)."""
    from stages.multi_operator_initialization import recal_analysis as RA
    from stages.multi_operator_initialization import robust_recipe as RR
    try:
        again = RA.lambda_from_run(RR.MEASURED_RUN, root)
    except (OSError, KeyError, ValueError) as exc:
        return [f"the measurement does not re-derive: {exc}"]
    keep = C.read_json(Path(root) / C.rel(RA.LAMBDA_RESULT))

    def stable(doc):
        return {k: v for k, v in doc.items() if k != "computed_utc"}
    return [] if stable(again) == stable(keep) else ["the committed measurement is not its re-derivation now"]


def robust_relay_problems(root: Path = REPO, live: dict | None = None) -> list[str]:
    """The relay's live headroom against the recipe's peak need (`quote.robust_storage`); nothing on the relay is
    retired or moved to make room without the maintainer's decision."""
    from stages.multi_operator_initialization import quote as Q
    if live is None:
        return []
    need = Q.robust_storage(root)["relay"]["need_bytes"]
    if int(live["headroom_bytes"]) < need:
        return [f"the relay holds {live['headroom_bytes'] / GIB:.2f} GiB free, the recipe's peak needs "
                f"{need / GIB:.2f} GiB: a storage decision (relocation or retirement) is the maintainer's"]
    return []


def robust_ready(arm: str | None, request: dict | None = None, root: Path = REPO, *, dev: dict | None = None,
                 relay: dict | None = None) -> dict:
    """``moi_robust_train``'s pre-issue checks: every derived record (designs, plans) is the derivation; the hybrid's
    init adopted and legal; the frozen 7.2 stands for the recipe's design (`robust_recipe.coefficient_problems`: its
    bindings, the measured objective, the implementation) and its measurement re-derives (dev box); the plan binds the
    init, the coefficient and the robust term; the memory evidence (the full MOS's engineering cases, which bound the
    robust term's: the same 72 term errors, 4 of them outside the graph) OK; the relay's live room; no pod or volume;
    the dev box keeps its reserve."""
    from stages.multi_operator_initialization import coefficients as K
    from stages.multi_operator_initialization import inits as I
    request = request or {}
    root = Path(root)
    ip = root / I.adopted_path(HYBRID)
    init = (["the hybrid's init is not adopted"] if not ip.is_file() else
            I.record_problems(HYBRID, C.read_json(ip), root))
    if relay is None and request.get("position"):
        from stages.depth_merge import storage as STO
        relay = STO.live()
    checks = {"derivations": _derivations(root), "hybrid_init": init,
              "robust_coefficient": K.problems(C.read_json(root / ROBUST_DESIGN), HYBRID, root),
              "measurement": robust_measurement_problems(root), "robust_plan": robust_plan_problems(root),
              "engineering": engineering_problems(root), "relay": robust_relay_problems(root, relay),
              "account": _account(request.get("position") or {}), "dev_box": _dev_box(ROBUST, dev)}
    problems = [f"{k}: {x}" for k, v in checks.items() for x in v]
    return {"schema": "aadistill.stage1.multi_operator_initialization.readiness/v1", "kind": ROBUST, "arms": [HYBRID],
            "checked_utc": C.utc(), "ok": not problems, "problems": problems, "checks": checks}


def init_relay_bytes() -> int:
    """What the prep session adds to the relay: the hybrid's bf16 init, its config and mapping, and the margin."""
    st = C.read_json(C.STRUCTURE)["hybrid"]["final"]
    return int(st["checkpoint_bytes"]["init_bf16"]) + 4 * (1 << 20) + GIB


def _description() -> str:
    g = C.round_doc()["configuration"]
    return (f"MOI prep: the hybrid's untrained init (Q24's attention + FFN {g['intermediate_size']:,} on the teacher's "
            f"{g['logical_layers']} blocks, then U-FL's {g['parameter_blocks']} kept blocks on {g['logical_layers']} "
            "logical positions) built from the original teacher, gated against Q24's bytes, durable on the relay, "
            "smoke-loaded in vLLM; its MOS coefficient's gradient passes on MOS's 8 registered batches and its "
            "engineering steps; nothing trained on")


def _teacher() -> tuple[str, str]:
    t = C.round_doc()["teacher"]
    return t["model"], t["revision"]


VARIANT = S.Variant(
    key="MOI", plan_id="stage1.multi_operator_initialization", logs=Path(C.rel(C.LOGS)),
    session_kind="stage1_multi_operator_initialization",
    build_kinds={PREP: HYBRID, RECAL: HYBRID},
    train_kinds={TRAIN: ARMS, ROBUST: (HYBRID,)},
    pair_kinds={TRAIN: ARMS},
    pair_disk_gb={TRAIN: int(C.round_doc()["gpu"]["container_disk_gb"]["train_pair"])},
    kind_designs={TRAIN: {"mos_q24": SEED2_DESIGN}, ROBUST: ROBUST_DESIGN},
    kind_files={ROBUST: (ROBUST_DESIGN, C.rel(C.ROBUST_COEFFICIENT), C.rel(C.ROBUST_TRAIN_SESSION),
                         C.rel(C.ROBUST_EXCLUSION), "logs/stages/stage-1/multi_operator_initialization/results/"
                                                    "moi_robust_lambda.json",
                         "logs/stages/stage-1/multi_operator_initialization/results/moi_rmos_compat.json")},
    identity_files=(ROUND, DESIGN, SEED2_DESIGN, C.rel(C.SELECTION), C.rel(C.RECURRENT_CONFIG), C.rel(C.STRUCTURE),
                    C.rel(C.EXECUTION), C.rel(C.ROBUST_DESIGN), C.rel(C.RECAL_SESSION)),
    artifact_spec=C.rel(C.ARTIFACTS),
    label="MOI", grant_prefix="", scripts=SCRIPTS,
    issue_checks={PREP: prep_ready, TRAIN: train_ready, RECAL: recal_ready, ROBUST: robust_ready},
    custom={
        PREP: S.CustomKind(
            arm=HYBRID,
            driver="scripts/stages/stage-1/multi_operator_initialization/prep_driver.py",
            description=_description(),
            teacher=_teacher(), conditions=prep_conditions, completion=prep_completion,
            relay_need_bytes=init_relay_bytes(), evidence_bound_gib=0.5, local_assets=(),
            disk_gb=int(C.round_doc()["gpu"]["container_disk_gb"]["prep"]), takes_deadline=True,
            driver_args="--vllm-python /opt/vllm/bin/python", host_admission=prep_admission),
        RECAL: S.CustomKind(
            arm=HYBRID,
            driver=C.recal_session()["driver"],
            description=("MOI robust MOS recalibration: the hybrid's gradient passes on MOS's 8 registered batches at its "
                         "adopted untrained init, the frozen persistent-outlier set excluded from the MOS term; "
                         "nothing built, trained or saved"),
            teacher=_teacher(), conditions=recal_conditions, completion=recal_completion,
            relay_need_bytes=0, evidence_bound_gib=0.2, local_assets=(),
            disk_gb=int(C.recal_session()["container_disk_gb"]), takes_deadline=True, host_admission=prep_admission)})
STUDY = VARIANT.study()


class Authorization(SE.EngineeringAuthorization):
    """The study's artifact type: setup's ``stage1_multi_operator_initialization`` branch loads exactly this."""
    STUDY = STUDY


def kind_conditions(kind: str, root: Path = REPO, arm: str | None = None) -> dict:
    return S.kind_conditions(VARIANT, kind, root, arm)


def launch_spec(kind: str, minutes: float = 0.0, resume_from: str | None = None, arm: str | None = None):
    return S.launch_spec(VARIANT, Authorization, kind, minutes, resume_from, arm)


def grant_supplement(argv) -> int:
    """``grant-supplement --kind moi_prep --name <name> --decision <text> --granted-by <who> --per-session-usd <x>
    --ceiling-usd <y>``: the maintainer's named supplement to the prep kind's grant (`study_engineering.
    write_grant_supplement`: the base grant kept as written, the ceiling counting the kind's every run), its terms the
    committed live quote's (``results/moi_quote.json :: prep``), decided on the repaired driver and that quote (by
    sha256). The per-session cap must be the quote's; the two caps are the decision's, set apart (MOS's form)."""
    import argparse
    ap = argparse.ArgumentParser(prog="MOI grant-supplement")
    ap.add_argument("--kind", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--decision", required=True)
    ap.add_argument("--granted-by", required=True)
    ap.add_argument("--per-session-usd", type=float, required=True)
    ap.add_argument("--ceiling-usd", type=float, required=True)
    a = ap.parse_args(argv)
    if a.kind != PREP:
        print(f"REFUSED at $0: a supplement is written for {PREP} only")
        return 11
    from stages.multi_operator_initialization import quote as Q
    qp = C.rel(Q.OUT)
    pr = C.read_json(REPO / qp)["prep"]
    if abs(float(pr["cap"]["all_in_usd"]) - a.per_session_usd) > 1e-9:
        print(f"REFUSED at $0: the per-session cap ${a.per_session_usd} is not the quote's ${pr['cap']['all_in_usd']}")
        return 11
    g = SE.grant(STUDY, REPO, kind=PREP)
    terms = {"kinds": {PREP: {"driver_minutes": pr["driver_minutes"], "expected_usd": pr["expected_usd"],
                              "per_session_hard_cap_usd": round(a.per_session_usd, 4),
                              "max_price_per_pod_hour": pr["price_per_hour"]}},
             "terms": pr, "teardown_reserve_usd": g["teardown_reserve_usd"], "gpus": g["gpus"],
             "gpu_count_max": g["gpu_count_max"], "project_cumulative_cap_usd": g["project_cumulative_cap_usd"],
             "hardware": g["hardware"], "scope": g["scope"]}
    driver = "scripts/stages/stage-1/multi_operator_initialization/prep_driver.py"
    try:
        print(SE.write_grant_supplement(STUDY, kind=PREP, name=a.name, decision=a.decision, granted_by=a.granted_by,
                                        per_session_hard_cap_usd=a.per_session_usd, ceiling_usd=a.ceiling_usd,
                                        terms=terms, bindings={qp: SE.sha256_file(REPO / qp),
                                                               driver: SE.sha256_file(REPO / driver)}))
    except SE.AuthorizationError as exc:
        print(f"REFUSED at $0: {exc}")
        return 11
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "grant-supplement":
        return grant_supplement(argv[1:])
    return S.main(VARIANT, Authorization, argv, description=__doc__.split("\n")[0])


if __name__ == "__main__":
    raise SystemExit(main())
