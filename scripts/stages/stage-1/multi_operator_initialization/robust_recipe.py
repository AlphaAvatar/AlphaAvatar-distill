#!/usr/bin/env python3
"""MOI's robust MOS recovery recipe ($0, dev box): the hybrid trained on 0.25 CE + KD + lambda x L_MOS^robust with the
frozen persistent-outlier set excluded from the term for all 9,701 steps (maintainer decision 2026-12-29, third
brief), lambda the robust calibration's measured 7.2 FROZEN as this recipe's coefficient.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/robust_recipe.py {freeze --decision "<text>" | check}

* ``freeze``: ``configs/stages/stage-1/multi_operator_initialization/robust_coefficient.json`` written ONCE (refused if
  it exists) from the completed measurement (``results/moi_robust_lambda.json``: COMPUTED, left exactly as it is),
  bound by sha256 to that measurement, its session's records and report, the frozen exclusion, its analysis, the
  calibration design (the rule) and the objective the measurement computed. Round 1's ``coefficient.json`` (0.019,
  the FULL MOS's) is a separate, historical record and is never read here.
* ``check``: `coefficient_problems` -- why the frozen 7.2 does not stand for the recipe's design (empty when it does).

**Scope of 7.2.** It is the coefficient of the ROBUST objective only: the term over the retained terms of the frozen
exclusion (on the hybrid's layout 36 attention and 32 FFN terms; each point weighted 1/2 and re-averaged inside its
retained set), on this model, layout and init. It is never applied to the full MOS (every term), to another
exclusion, or to another model: a later candidate gets its own measurement by the same rule.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.multi_operator_initialization.robust_coefficient/v1"
MEASURED_RUN = "moi_recal_20261229_201109"
#: the session commit the measurement's pod ran (its bundle); the implementation files of its identity are read there
MEASURED_COMMIT = "452e58bc763f"
OBJECTIVE_KEYS = ("points", "layers", "rows", "error", "combine", "excluded_terms")
#: keys of the design's term config that are not the objective a coefficient binds: the weight (the coefficient itself)
#: and the no-gradient diagnostic of the excluded terms (`module_output.diagnose_excluded`: logs only)
NOT_OBJECTIVE = ("weight", "diagnose_excluded")
TARGET_RATIO = 0.25


def run_dir(root: Path = C.REPO) -> Path:
    return Path(root) / C.rel(C.LOGS) / "runs" / MEASURED_RUN


def measured_objective(root: Path = C.REPO) -> dict:
    """The term the measurement computed: the hybrid's expected unit config's ``loss.module_output`` (what
    `recal_driver.load_calibration` builds from) with the frozen exclusion -- its objective keys only."""
    from stages.multi_operator_initialization import prep_driver as PD
    from stages.multi_operator_initialization import recal_driver as RD
    mo = PD.expected_plan(root)["units"][0]["config"]["loss"]["module_output"]
    ex = {p: sorted(int(x) for x in ls) for p, ls in RD.excluded_terms(root).items() if ls}
    return {**{k: mo[k] for k in OBJECTIVE_KEYS if k != "excluded_terms"}, "excluded_terms": ex}


def design_objective(cfg: dict) -> dict:
    """A design's term config reduced to the objective keys (`NOT_OBJECTIVE` dropped)."""
    out = {k: v for k, v in cfg.items() if k not in NOT_OBJECTIVE}
    out["excluded_terms"] = {p: sorted(int(x) for x in ls) for p, ls in (cfg.get("excluded_terms") or {}).items() if ls}
    return out


def evidence_records(root: Path = C.REPO) -> dict:
    d = run_dir(root) / "evidence" / "robust_calibration" / "records"
    return {p.name: C.sha256_file(p) for p in sorted(d.glob("step_*.json"))}


def bindings(root: Path = C.REPO) -> dict:
    """Every file the frozen coefficient binds, by sha256 (repo-relative)."""
    from stages.multi_operator_initialization import recal_analysis as RA
    from stages.multi_operator_initialization import robust_calibration as RC
    root = Path(root)
    files = [C.rel(RA.LAMBDA_RESULT), C.rel(RC.FROZEN), C.rel(RC.RESULT), C.rel(RC.DESIGN),
             C.rel(run_dir(root) / "evidence" / "report.json"), C.rel(run_dir(root) / "closeout" / "outcome.json")]
    return {f: C.sha256_file(root / f) for f in files}


def freeze(decision: str, root: Path = C.REPO) -> dict:
    """The coefficient record, written once (module docstring)."""
    from stages.module_output_supervision import diagnostic as MD
    from stages.multi_operator_initialization import recal_analysis as RA
    root = Path(root)
    p = root / C.rel(C.ROBUST_COEFFICIENT)
    if p.exists():
        raise SystemExit(f"{C.rel(C.ROBUST_COEFFICIENT)} exists: a frozen coefficient is never replaced")
    lam = C.read_json(root / C.rel(RA.LAMBDA_RESULT))
    if lam.get("problems") or (lam.get("coefficient") or {}).get("status") != "COMPUTED":
        raise SystemExit("the measurement is not a COMPUTED reading without problems")
    c = lam["coefficient"]
    if MD.round_sig(TARGET_RATIO / float(lam["rho_robust"]["median"])) != c["value"]:
        raise SystemExit("the measurement's value is not its rule's")
    if lam.get("session_records") != evidence_records(root):
        raise SystemExit("the committed evidence records are not the ones the measurement read")
    rep = C.read_json(run_dir(root) / "evidence" / "report.json")
    doc = {"schema": SCHEMA, "status": "FROZEN", "weight": float(c["value"]), "frozen_utc": C.utc(),
           "decision": decision, "granted_by": "maintainer",
           "applies_to": {
               "objective": "the robust MOS of this recipe: L_MOS^robust = 1/2 (mean over the retained attention terms "
                            "+ mean over the retained FFN terms), the frozen exclusion's terms not built (on the "
                            "hybrid's layout 36 attention + 32 FFN = 68 terms, derived from the config and the layout)",
               "model": "moi_ffn4864_q24_u28 from its adopted untrained init (761ba4aa...), seed 20260726",
               "never": "the full MOS (every term, 72 on this layout), another exclusion, another model or layout; "
                        "a later candidate is measured by the same rule, never given 7.2"},
           "objective": measured_objective(root),
           "measurement": {"record": C.rel(RA.LAMBDA_RESULT), "run_id": MEASURED_RUN, "status": c["status"],
                           "raw": c["raw"], "value": c["value"], "rule": c["rule"],
                           "rho_robust": lam["rho_robust"],
                           "lambda_x_rho_robust": lam["weighted"]["lambda_robust_x_rho_robust"],
                           "lambda_x_rho_full": lam["weighted"]["lambda_robust_x_rho_full"],
                           "session_records_sha256": lam["session_records"],
                           "role": "the measurement stays COMPUTED in its own record, never rewritten"},
           "measured_implementation": {"session_commit": MEASURED_COMMIT,
                                       "files_sha256": rep["identity"]["implementation"]["files_sha256"]},
           "bindings": bindings(root),
           "historical": {"record": C.rel(C.COEFFICIENT),
                          "what": "round 1's lambda 0.019, calibrated on the FULL MOS; kept as the stopped run's "
                                  "record, never applied to the robust objective and never overwritten"},
           "authorizes": "nothing: a coefficient; the training's grant decides"}
    C.write_json(p, doc)
    return doc


def coefficient_problems(root: Path = C.REPO, design: dict | None = None) -> list[str]:
    """Why the frozen 7.2 does not stand for the recipe's design (empty when it does): the record FROZEN and positive;
    every file it binds the bytes it binds (the measurement, the exclusion and its analysis, the rule's design, the
    session's report and closeout) and the committed session records the measurement's; the measurement still a
    problem-free COMPUTED reading whose rule gives the record's weight; the design's term the measured objective (the
    weight and the diagnostic flag apart) at that weight; and this tree's term and trainer either the measured
    implementation's bytes or proven to compute the same training step bit for bit (`compat_tree`)."""
    from stages.module_output_supervision import diagnostic as MD
    from stages.multi_operator_initialization import recal_analysis as RA
    root = Path(root)
    p = root / C.rel(C.ROBUST_COEFFICIENT)
    if not p.is_file():
        return [f"the robust coefficient is not frozen ({C.rel(C.ROBUST_COEFFICIENT)} does not exist)"]
    rec = C.read_json(p)
    w = rec.get("weight")
    if rec.get("schema") != SCHEMA or rec.get("status") != "FROZEN" or not isinstance(w, (int, float)) or \
            isinstance(w, bool) or not w > 0:
        return [f"{C.rel(C.ROBUST_COEFFICIENT)} is not a frozen positive coefficient of its schema"]
    bad = []
    for f, want in (rec.get("bindings") or {}).items():
        if not (root / f).is_file() or C.sha256_file(root / f) != want:
            bad.append(f"{f} is not the bytes the coefficient binds")
    if set(rec.get("bindings") or {}) != set(bindings(root)):
        bad.append("the coefficient does not bind exactly the measurement's files")
    lam = C.read_json(root / C.rel(RA.LAMBDA_RESULT))
    c = lam.get("coefficient") or {}
    if lam.get("problems") or c.get("status") != "COMPUTED" or c.get("value") != w:
        bad.append("the measurement is not a problem-free COMPUTED reading of the record's weight")
    elif MD.round_sig(TARGET_RATIO / float(lam["rho_robust"]["median"])) != w:
        bad.append("the measurement's rule does not give the record's weight")
    if lam.get("session_records") != evidence_records(root) or \
            (rec.get("measurement") or {}).get("session_records_sha256") != lam.get("session_records"):
        bad.append("the committed session records are not the ones the measurement read")
    if rec.get("objective") != measured_objective(root):
        bad.append("the record's objective is not the one the measurement computed")
    if design is not None:
        cfg = (design["arms"][C.hybrid_arm(root)].get("module_output") or {}).get("config") or {}
        if design_objective(cfg) != rec.get("objective"):
            bad.append("the design's term is not the measured robust objective (lambda 7.2 binds that objective only)")
        coef = (design.get("training") or {}).get("coefficient") or {}
        if coef.get("record") != C.rel(C.ROBUST_COEFFICIENT) or coef.get("record_sha256") != C.sha256_file(p):
            bad.append("the design does not bind this coefficient record by sha256")
    bad += implementation_problems(rec, root)
    return bad


def implementation_problems(rec: dict, root: Path = C.REPO) -> list[str]:
    """This tree's term and trainer: the measured bytes, or the cross-tree compatibility record EQUAL for exactly the
    measured -> current bytes of each differing file (`compat_tree`)."""
    from stages.multi_operator_initialization import compat_tree as CT
    root = Path(root)
    measured = (rec.get("measured_implementation") or {}).get("files_sha256") or {}
    diff = sorted(f for f in CT.FILES if (root / f).is_file() and C.sha256_file(root / f) != measured.get(f))
    if not diff:
        return []
    cp = root / C.rel(CT.OUT)
    comp = C.read_json(cp) if cp.is_file() else {}
    bad = []
    if comp.get("status") != "EQUAL":
        bad.append(f"{diff} differ from the measured implementation and {C.rel(CT.OUT)} is not EQUAL "
                   "(compat_tree.py --write)")
    for f in diff:
        if (comp.get("base") or {}).get("files_sha256", {}).get(f) != measured.get(f) or \
                (comp.get("current") or {}).get("files_sha256", {}).get(f) != C.sha256_file(root / f):
            bad.append(f"{f}: the compatibility record compares other bytes than the measured and the current ones")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--decision", required=True)
    sub.add_parser("check")
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        print(C.dumps(freeze(a.decision)))
        return 0
    from stages.multi_operator_initialization import design as D
    d = D.robust_design() if hasattr(D, "robust_design") else None
    bad = coefficient_problems(design=d)
    print(C.dumps({"problems": bad}))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
