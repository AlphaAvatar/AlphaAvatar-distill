#!/usr/bin/env python3
"""Module-output supervision's sessions (study MOS): grant, one-use artifact, launch, closeout, resume staging ($0
except a granted launch).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/module_output_supervision/launch.py \\
        {budget|grant|issue|launch|closeout|position|stage-resume} --kind <kind> ...

Three kinds on DMR1's session mechanism (`stages.depth_merge.session`; the container disk, no network volume), each
funded by its own grant (``logs/stages/stage-1/module_output_supervision/budget/approvals/<kind>_grant.json``):

* ``mos_diag`` (one L40S, `driver`): the coefficient diagnostic at the untrained Q24 init on the registered training
  batches, and the engineering steps (memory and step time of the term, typical and worst-case batches);
* ``mos_numerics`` (one L40S, `numerics_driver`): the minimal GPU check of rule revision r1's open item, registered in
  ``configs/.../numerics.json`` (never in round.json, whose sha256 the design binds); PROPOSED, no grant;
* ``mos_train`` (one L40S, DMR1's train chain around `single_operator_budget.train_driver`): the one arm trained from
  FAA's untrained Q24 init with the frozen coefficient, its final made durable and evaluated in both modes.

The issue runs each kind's pre-issue checks (``Variant.issue_checks``: `diag_ready`, `train_ready`). ``mos_train``
refuses while the coefficient is not frozen, while its formal plan is not the frozen coefficient's derivation, and
while the diagnostic's engineering steps have not measured the term's peak memory without an out-of-memory error. An
expected plan is never issued. ``issue`` and ``launch`` are authorization actions: a preparation round runs
``budget`` only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from shared import study_engineering as SE  # noqa: E402
from stages.depth_merge import session as S  # noqa: E402
from stages.module_output_supervision import common as C  # noqa: E402

ROUND = "configs/stages/stage-1/module_output_supervision/round.json"
DESIGN = "configs/stages/stage-1/module_output_supervision/design.json"
EXECUTION = "configs/stages/stage-1/module_output_supervision/execution.json"
DIAG, TRAIN = C.kinds()["diag"], C.kinds()["train"]
NUMERICS = C.read_json(C.NUMERICS)["kind"]
NUMERICS_DESIGN = "configs/stages/stage-1/module_output_supervision/numerics.json"
ARM = C.arm()
GIB = 2 ** 30
DEV_BOX_RESERVE_BYTES = 2 * GIB
SCRIPTS = tuple(f"scripts/stages/stage-1/module_output_supervision/{n}" for n in (
    "__init__.py", "common.py", "design.py", "plans.py", "driver.py", "numerics_driver.py", "numerics_resources.py",
    "diagnostic.py", "analysis.py", "quote.py", "launch.py")) + ("scripts/stages/stage-1/ffn_attention_allocation/common.py",
                     "scripts/stages/stage-1/ffn_attention_allocation/inits.py",
                     "scripts/stages/stage-1/ffn_attention_allocation/analysis.py")


def diag_conditions(root: Path) -> dict:
    """The records the diagnostic's artifact binds by sha256 (setup re-derives them from the pod's checkout): the
    expected plan the driver's unit config comes from, the source unit's plan and init record it fetches by."""
    from stages.module_output_supervision import plans as P
    return {"expected_plan_sha256": SE.sha256_file(Path(root) / C.rel(P.expected_path())),
            "source_plan_sha256": SE.sha256_file(C.source_path("training_plan", root)),
            "source_init_record_sha256": SE.sha256_file(C.source_path("init_record", root))}


def diag_completion(out: Path) -> dict:
    """Why the diagnostic session is not complete on its secured files (empty when it is): the driver's report
    COMPLETE and every record verified under this tree's identity (`diagnostic.verify`: each batch's record,
    statistics and rows, the engineering record, their bytes and provenance)."""
    from stages.module_output_supervision import diagnostic as G
    dd = Path(out) / "module_output_supervision"
    bad = {}
    rep = dd / "report.json"
    if not rep.is_file() or C.read_json(rep).get("status") != "COMPLETE":
        bad["report"] = "the driver's report is not COMPLETE"
    v = G.verify(Path(out))
    for i, x in enumerate(v["problems"]):
        bad[f"verify:{i}"] = x
    return bad


def numerics_completion(out: Path) -> dict:
    """Why the check's session is not complete on its secured files (empty when it is): its report COMPLETE, made
    under this tree's identity (the check's design and the measured term's), every file it binds present with those
    bytes, and the session level ``report.json`` (the teardown gate's, `numerics_driver.write_report`) the same
    report. COMPLETE is the measurement's completion: the local reference's outcome is the report's
    ``local_reference_passed``, never a condition here."""
    from stages.module_output_supervision import driver as DR
    from stages.module_output_supervision import numerics_driver as ND
    o = ND.out_dir(Path(out))
    rp = o / "report.json"
    if not rp.is_file():
        return {"report": "no report"}
    rep = C.read_json(rp)
    bad = {}
    if rep.get("status") != "COMPLETE":
        bad["report"] = f"the report is {rep.get('status')!r}, not COMPLETE"
    #: this tree's identity: the check's design, and the term's (`driver.run_identity` on the registered inputs)
    want = {"check_design_sha256": ND.check_design_sha256(),
            "term": DR.run_identity(DR.design()["diagnostic"]["inputs"])}
    if rep.get("identity") != want:
        bad["identity"] = "the report was made under another identity than this tree's"
    for n, sha in (rep.get("files_sha256") or {}).items():
        if not (o / n).is_file() or C.sha256_file(o / n) != sha:
            bad[f"file:{n}"] = "missing or not the bytes the report binds"
    mode = ND.check_design()["resources"]["gradient_store"]["mode"]
    if (rep.get("gradient_store") or {}).get("mode") != mode:
        bad["gradient_store"] = f"the gradients were not kept the registered way ({mode})"
    if not rep.get("files_sha256"):
        bad["files"] = "the report binds no file"
    top = Path(out) / "report.json"
    if not top.is_file() or top.read_bytes() != rp.read_bytes():
        bad["session_report"] = "the session level report.json is missing or not the check's report"
    return bad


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
        from stages.depth_merge import storage as ST
        dev = ST.dev_box_live()
    need = int(S.evidence_bound_gib(kind, VARIANT) * GIB) + DEV_BOX_RESERVE_BYTES
    return [] if int(dev["free_bytes"]) >= need else [
        f"the dev box has {dev['free_gib']} GiB free, less than the session's evidence bound and the 2 GiB reserve"]


def diag_ready(arm: str | None, request: dict | None = None, root: Path = REPO, *, dev: dict | None = None) -> dict:
    """``mos_diag``'s pre-issue checks: the design and the expected plan are their derivations, the evidence check
    passed, no coefficient is frozen yet (a diagnostic after the freeze would measure nothing the decision reads), no
    pod or volume, the dev box keeps its reserve after the evidence."""
    from stages.module_output_supervision import design as D
    from stages.module_output_supervision import plans as P
    request = request or {}
    ev = Path(root) / C.rel(C.RESULTS / "mos_evidence.json")
    checks = {"design": D.design_problems(root), "expected_plan": P.check_expected(root),
              "evidence": (C.read_json(ev).get("problems") or []) if ev.is_file() else ["no results/mos_evidence.json"],
              "coefficient": ([f"{C.rel(C.COEFFICIENT)} exists: the coefficient is frozen already"]
                              if C.frozen_coefficient(root) is not None else []),
              "account": _account(request.get("position") or {}), "dev_box": _dev_box(DIAG, dev)}
    problems = [f"{k}: {x}" for k, v in checks.items() for x in v]
    return {"schema": "aadistill.stage1.module_output_supervision.readiness/v1", "kind": DIAG, "checked_utc": C.utc(),
            "ok": not problems, "problems": problems, "checks": checks}


def numerics_ready(arm: str | None, request: dict | None = None, root: Path = REPO, *, dev: dict | None = None) -> dict:
    """``mos_numerics``'s pre-issue checks: the term's design and expected plan are their derivations; the check's
    registration agrees with the design and its cut's KD rows are what the dev box's pack gives
    (`numerics_driver.dev_box_cut_problems`); the revision's open item it measures is still OPEN and the coefficient
    is not frozen (a check after either decides nothing); the evidence check passed; no pod or volume; the dev box
    keeps its reserve."""
    from stages.module_output_supervision import design as D
    from stages.module_output_supervision import diagnostic as G
    from stages.module_output_supervision import numerics_driver as ND
    from stages.module_output_supervision import numerics_resources as NR
    from stages.module_output_supervision import plans as P
    request = request or {}
    ev = Path(root) / C.rel(C.RESULTS / "mos_evidence.json")
    rv = G.revision(root)
    still, malformed = G.open_item_problems(rv, root) if rv else ([], ["no rule revision"])
    checks = {"design": D.design_problems(root), "expected_plan": P.check_expected(root),
              "check_design": ND.design_problems() + ND.dev_box_cut_problems(root),
              #: the resource plan is its derivation, and the Container Disk the session requests at create covers
              #: setup's bound and the plan's disk need (the one quota known before a pod exists)
              "resources": NR.plan_problems(ND.check_design(), int(VARIANT.custom[NUMERICS].disk_gb)),
              #: a grant restated by a named supplement funds the records its decision was made on: this tree's
              "supplement": [f"{k}: this tree's bytes are not the ones the supplement was decided on"
                             for k, sha in (((request.get("grant") or {}).get("supplement") or {})
                                            .get("decided_on") or {}).items()
                             if not (Path(root) / k).is_file() or SE.sha256_file(Path(root) / k) != sha],
              "open_item": ([] if "joint_split_consistency" in still else
                            ["the revision's joint_split_consistency is not OPEN: the check would decide nothing"])
              + [f"revision: {x}" for x in malformed],
              "coefficient": ([f"{C.rel(C.COEFFICIENT)} exists: the coefficient is frozen already"]
                              if C.frozen_coefficient(root) is not None else []),
              "evidence": (C.read_json(ev).get("problems") or []) if ev.is_file() else ["no results/mos_evidence.json"],
              "account": _account(request.get("position") or {}), "dev_box": _dev_box(NUMERICS, dev)}
    problems = [f"{k}: {x}" for k, v in checks.items() for x in v]
    return {"schema": "aadistill.stage1.module_output_supervision.readiness/v1", "kind": NUMERICS,
            "checked_utc": C.utc(), "ok": not problems, "problems": problems, "checks": checks}


def engineering_problems(root: Path = REPO) -> list[str]:
    """The diagnostic's engineering steps, RE-DERIVED from the secured records now (`diagnostic.rederivation_problems`:
    verified under this tree's identity, the four cases OK, the report COMPLETE) -- never read from the committed
    analysis alone, whose OK a corrected record would contradict."""
    from stages.module_output_supervision import diagnostic as G
    p = Path(root) / C.rel(C.RESULTS / "mos_diagnostic.json")
    if not p.is_file():
        return ["no results/mos_diagnostic.json: the diagnostic has not been run and analyzed"]
    bad, _again = G.rederivation_problems(C.read_json(p), root)
    return [x for x in bad if "coefficient" not in x]


def train_ready(arm: str | None, request: dict | None = None, root: Path = REPO, *, dev: dict | None = None) -> dict:
    """``mos_train``'s pre-issue checks: the coefficient is FROZEN and still stands on its diagnostic
    (`diagnostic.coefficient_problems`: the analysis re-derived from the secured records now and verified under this
    tree's identity, its report COMPLETE and its four engineering cases OK); the formal plan exists, is its
    derivation and differs from the expected plan in the coefficient alone (`plans.formal_problems`); the evidence
    check passed; no pod or volume; the dev box keeps its reserve."""
    from stages.module_output_supervision import diagnostic as G
    from stages.module_output_supervision import plans as P
    request = request or {}
    ev = Path(root) / C.rel(C.RESULTS / "mos_evidence.json")
    coef = C.frozen_coefficient(root)
    checks = {"coefficient": (["lambda is NOT FROZEN (no coefficient.json): pending the real diagnostic and the "
                               "maintainer's review; no formal training is issued"] if coef is None else
                              G.coefficient_problems(root)),
              "formal_plan": P.formal_problems(root), "engineering": engineering_problems(root),
              "evidence": (C.read_json(ev).get("problems") or []) if ev.is_file() else ["no results/mos_evidence.json"],
              "account": _account(request.get("position") or {}), "dev_box": _dev_box(TRAIN, dev)}
    problems = [f"{k}: {x}" for k, v in checks.items() for x in v]
    return {"schema": "aadistill.stage1.module_output_supervision.readiness/v1", "kind": TRAIN, "arm": ARM,
            "checked_utc": C.utc(), "ok": not problems, "problems": problems, "checks": checks}


def numerics_admission(image_digest: str, *, scr: Path, provider=None) -> tuple[bool, str]:
    """``mos_numerics``'s host admission before setup (`numerics_resources.container_admission`): the drawn
    container's memory against the registered plan's ``container_min_bytes``."""
    from stages.module_output_supervision import numerics_resources as NR
    need = int(C.read_json(C.NUMERICS)["resources"]["plan"]["container_min_bytes"])
    return NR.container_admission(image_digest, scr=scr, min_bytes=need, provider=provider)


def _teacher() -> tuple[str, str]:
    t = C.round_doc()["teacher"]
    return t["model"], t["revision"]


VARIANT = S.Variant(
    key="MOS", plan_id="stage1.module_output_supervision", logs=Path("logs/stages/stage-1/module_output_supervision"),
    session_kind="stage1_module_output_supervision",
    build_kinds={DIAG: "module_output_supervision", NUMERICS: "module_output_supervision"},
    train_kinds={TRAIN: (ARM,)},
    identity_files=(ROUND, DESIGN, EXECUTION),
    kind_files={NUMERICS: (NUMERICS_DESIGN,)},
    artifact_spec="configs/stages/stage-1/module_output_supervision/artifacts.json",
    label="MOS", grant_prefix="", scripts=SCRIPTS,
    issue_checks={DIAG: diag_ready, NUMERICS: numerics_ready, TRAIN: train_ready},
    custom={
        DIAG: S.CustomKind(
            arm="module_output_supervision",
            driver="scripts/stages/stage-1/module_output_supervision/driver.py",
            description="MOS coefficient diagnostic: the module-output term's gradients against CE + KD at the "
                        "untrained Q24 init on 8 registered training batches, and its engineering steps (memory, step "
                        "time; typical and worst-case batches); nothing trained on, saved or selected",
            teacher=_teacher(), conditions=diag_conditions, completion=diag_completion,
            relay_need_bytes=0, evidence_bound_gib=0.5, local_assets=(),
            disk_gb=int(C.round_doc()["gpu"]["container_disk_gb"]["diag"]), takes_deadline=True),
        NUMERICS: S.CustomKind(
            arm="module_output_supervision",
            driver="scripts/stages/stage-1/module_output_supervision/numerics_driver.py",
            description="MOS minimal numerics check of rule revision r1's open item: batch 1212, the diagnostic's "
                        "four passes repeated at full length (M1), a float32 student reference on a 4,096-position "
                        "cut (M2), and the term's value and injected gradient at every module output against a "
                        "float64 autograd reference; nothing trained on, saved or selected",
            teacher=_teacher(), conditions=diag_conditions, completion=numerics_completion,
            relay_need_bytes=0, evidence_bound_gib=0.5, local_assets=(),
            disk_gb=int(C.round_doc()["gpu"]["container_disk_gb"]["diag"]), takes_deadline=True,
            host_admission=numerics_admission)})
STUDY = VARIANT.study()


class Authorization(SE.EngineeringAuthorization):
    """The study's artifact type: setup's ``stage1_module_output_supervision`` branch loads exactly this."""
    STUDY = STUDY


def kind_conditions(kind: str, root: Path = REPO, arm: str | None = None) -> dict:
    return S.kind_conditions(VARIANT, kind, root, arm)


def launch_spec(kind: str, minutes: float = 0.0, resume_from: str | None = None, arm: str | None = None):
    return S.launch_spec(VARIANT, Authorization, kind, minutes, resume_from, arm)


def grant_supplement(argv) -> int:
    """``grant-supplement --kind mos_numerics --name <name> --decision <text> --granted-by <who> --per-session-usd <x>
    --ceiling-usd <y>``: the maintainer's named supplement to the numerics kind's grant
    (`study_engineering.write_grant_supplement`), its terms the committed live quote's (``results/mos_quote.json ::
    numerics_check``), decided on this tree's resource design (numerics.json, by sha256). The two caps are the
    decision's and are set apart: never the proposal generator's one value for both."""
    import argparse
    ap = argparse.ArgumentParser(prog="MOS grant-supplement")
    ap.add_argument("--kind", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--decision", required=True)
    ap.add_argument("--granted-by", required=True)
    ap.add_argument("--per-session-usd", type=float, required=True)
    ap.add_argument("--ceiling-usd", type=float, required=True)
    a = ap.parse_args(argv)
    if a.kind != NUMERICS:
        print(f"REFUSED at $0: a supplement is written for {NUMERICS} only")
        return 11
    ck = C.read_json(C.RESULTS / "mos_quote.json")["numerics_check"]
    if abs(float(ck["cap"]["all_in_usd"]) - a.per_session_usd) > 1e-9:
        print(f"REFUSED at $0: the per-session cap ${a.per_session_usd} is not the quote's ${ck['cap']['all_in_usd']}")
        return 11
    g = SE.grant(STUDY, REPO, kind=NUMERICS)
    terms = {"kinds": {NUMERICS: {"driver_minutes": ck["driver_minutes"], "expected_usd": ck["expected_usd"],
                                  "per_session_hard_cap_usd": round(a.per_session_usd, 4),
                                  "max_price_per_pod_hour": ck["price_per_hour"]}},
             "terms": ck, "teardown_reserve_usd": g["teardown_reserve_usd"], "gpus": g["gpus"],
             "gpu_count_max": g["gpu_count_max"], "project_cumulative_cap_usd": g["project_cumulative_cap_usd"],
             "hardware": (f"one NVIDIA L40S, secure cloud, the whole pod at most ${ck['price_per_hour']:.2f}/h, any "
                          f"datacenter, {ck['container_disk_gb']} GB Container Disk, no network volume; at most three "
                          "sequential draws sharing one budget and one hard deadline, a draw created only once the one "
                          "before it is confirmed not billing"),
             "scope": g["scope"]}
    try:
        print(SE.write_grant_supplement(STUDY, kind=NUMERICS, name=a.name, decision=a.decision, granted_by=a.granted_by,
                                        per_session_hard_cap_usd=a.per_session_usd, ceiling_usd=a.ceiling_usd,
                                        terms=terms, bindings={NUMERICS_DESIGN: SE.sha256_file(REPO / NUMERICS_DESIGN)}))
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
