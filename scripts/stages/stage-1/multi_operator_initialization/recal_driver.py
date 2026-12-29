#!/usr/bin/env python3
"""On-pod driver of MOI's robust MOS recalibration (kind ``moi_recal``, one L40S): the hybrid's gradient passes on
MOS's eight registered batches at its ADOPTED UNTRAINED init, with the frozen persistent-outlier set excluded from the
MOS term (``configs/stages/stage-1/multi_operator_initialization/robust_exclusion.json``). Nothing is built, trained,
saved as a model, smoke-tested or engineered; the coefficient is computed on the dev box afterwards
(`recal_analysis.py lambda`).

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1:scripts/stages/stage-0/calibration_volume \\
        /opt/train/bin/python scripts/stages/stage-1/multi_operator_initialization/recal_driver.py --run-id <run> \\
        --out <evidence> --work <scratch> --status <file> --device cuda [--resume <secured evidence>] \\
        [--session-deadline-utc <UTC>] [--check-only]

1. **Contract** ($0; the pod's, and ``--check-only`` anywhere): `contract` -- PORTABLE, it reads the tree only, never a
   dev-box path: the issued design, rule, derived analysis and frozen sets hold together and the sets re-derive from
   the analysis's own term errors under the rule (`bound_problems`); they exclude something for the hybrid (an empty
   set needs no GPU: the sealed gradients are the robust ones); the hybrid's init is adopted and legal; this tree
   computes what the sealed calibration computed apart from the robust objective, at its init and recurrent config
   (`execution_problems`); the supervised layout and each pass's expected terms derive from the unit config and the
   recurrent config (`layout`, `expected_terms`). The issuance binds each of those files by sha256
   (`launch.recal_conditions`, re-derived by setup on the pod); the dev box re-hashes the raw sealed records and
   re-derives the analysis BEFORE the issue (`robust_calibration.check` in `launch.recal_ready`). **Host**:
   `prep_driver.host` (the container's memory and disk against the prep plan's need, which is larger than this
   session's).
2. **Inputs**: the A-MIX pack from the relay, re-hashed against the source unit's lineage (no Q24 init: nothing is
   built or gated here); the adopted init from its verified relay copy, re-hashed (`prep_driver.local_init`); the
   inputs' identity must be the sealed calibration's.
3. **Passes** (`load_calibration`: `prep_driver.load_calibration`'s student, teacher, batches and trainer, with the
   frozen ``excluded_terms`` in the unit config's ``loss.module_output``; `prep_driver.batch_problems`; `calibrate`:
   `prep_driver.calibrate`'s loop into ``robust_calibration/records`` -- both here, so the sealed calibration's
   implementation files stay its own bytes): the trainer's built terms must be the derived ones; MOS's four gradient
   passes per batch -- the base (0.25 CE + KD), attention, FFN and the whole term -- where the FFN and whole-term
   passes are the ROBUST objective's (the excluded terms not built, each point re-averaged over its retained terms)
   and the base and attention passes the same definitions as the sealed calibration's (a reproducibility check of the
   full readings the analysis reuses). Each record carries its layout and the parameters' fingerprint before and after
   its passes and must be a complete, valid measurement (`step_problems`); every optimizer step is refused.

``--resume`` takes over an earlier attempt's secured evidence first (`takeover.take_over`, moi_prep's mechanism): the
launcher's ``.tgz`` with its manifest, its directory, or the session directory; anything that does not verify REFUSES.
A batch record is reused only when made under THIS identity by a run of the verified chain, on the same parameters and
layout, and valid; the earlier report is never this attempt's.

``report.json`` is written on every path; COMPLETE only when every batch is.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1", "scripts/stages/stage-0/calibration_volume"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402

REPORT_SCHEMA = "aadistill.stage1.multi_operator_initialization.recal_report/v1"
STEP_SCHEMA = "aadistill.stage1.multi_operator_initialization.robust_calibration_step/v1"
RECORDS = "robust_calibration/records"
MODEL = "hybrid"                       #: the frozen exclusion's key for the hybrid arm (`robust_calibration.sources`)


RESTORED_SCHEMA = "aadistill.stage1.multi_operator_initialization.recal_restored/v1"
#: the passes `module_output_supervision.driver.gradient_passes` makes per batch and the points each one builds: None
#: every configured point, ``()`` none (the base objective carries the term at weight 0 and builds nothing). The TERM
#: SETS are derived from this, the unit config's points, the student's logical layers and the exclusion
#: (`expected_terms`); no count is written here.
PASS_POINTS = {"base": (), "attention": ("attention",), "ffn": ("ffn",), "aux": None}
GRAM = ("bb", "aa", "ff", "af", "ba", "bf", "xx", "bx", "x_minus_s")
SEALED = C.RESULTS / "moi_calibration.json"


class DriverError(RuntimeError):
    pass


def frozen(root: Path = C.REPO) -> dict:
    from stages.multi_operator_initialization import robust_calibration as RC
    return C.read_json(Path(root) / C.rel(RC.FROZEN))


def excluded_terms(root: Path = C.REPO) -> dict:
    return {p: list(ls) for p, ls in frozen(root)["sets"][MODEL]["excluded_terms"].items() if ls}


def sealed_calibration(root: Path = C.REPO) -> dict:
    """The sealed lambda = 0.019 calibration's committed result: its records' sha256, its identity, its run."""
    return C.read_json(Path(root) / C.rel(SEALED))


def layout(root: Path = C.REPO) -> dict:
    """The hybrid's supervised layout from its records: the unit config's points and the student's logical layers --
    the recurrent config the adopted init executes (its ``layer_to_block``), at the sha256 the init record binds."""
    from stages.multi_operator_initialization import inits as I
    from stages.multi_operator_initialization import prep_driver as PD
    root = Path(root)
    rec = C.read_json(root / I.adopted_path(C.hybrid_arm(root)))
    ex = rec["execution"]
    cfg_p = root / ex["config"]["path"]
    sha = C.sha256_file(cfg_p)
    if sha != ex["config"]["sha256"]:
        raise DriverError(f"{ex['config']['path']} hashes to {sha[:12]}, not the init record's {ex['config']['sha256'][:12]}")
    cfg = C.read_json(cfg_p)
    sched = [int(b) for b in cfg["layer_to_block"]]
    if len(sched) != int(cfg["num_hidden_layers"]) or len(sched) != int(ex["n_logical_layers"]) or \
            sched != [int(b) for b in ex["layer_to_block"]]:
        raise DriverError("the recurrent config's schedule is not the init record's logical layers")
    points = list(PD.expected_plan(root)["units"][0]["config"]["loss"]["module_output"]["points"])
    return {"points": points, "logical_layers": len(sched), "schedule": sched, "recurrent_config_sha256": sha}


def expected_terms(lay: dict, excluded: dict) -> dict:
    """``{pass: sorted ["<logical layer>:<point>"]}``: the supervision terms each gradient pass must build (`PASS_POINTS`)
    for the configured points over every logical layer, less ``excluded`` (``{point: [layer]}``)."""
    out = {}
    for key, pts in PASS_POINTS.items():
        use = list(lay["points"]) if pts is None else [p for p in pts if p in lay["points"]]
        out[key] = sorted((f"{l}:{p}" for p in use for l in range(int(lay["logical_layers"]))
                           if l not in set(int(x) for x in excluded.get(p, ()))), key=lambda s: (int(s.split(":")[0]), s))
    return out


def bound_problems(root: Path = C.REPO) -> list[str]:
    """Why the ISSUED robust-calibration records do not hold together (empty when they do), from the tree alone -- no
    dev-box path, so a pod reads exactly what the issuance bound (`launch.recal_conditions` binds each file by sha256
    and setup re-derives them on the pod): the design, the rule it defines (validated by the core), the derived
    analysis and the frozen sets agree by sha256; the analysis is this tree's rule code's; its records are the ones
    their sealing records name; and the persistent sets RE-DERIVE from the analysis's own per-batch term errors under
    the rule, equal to the analysis's and the frozen ones, on exactly the registered batches. The raw records' bytes
    are re-hashed on the dev box before the issue (`robust_calibration.check`, in `launch.recal_ready`)."""
    from aadistill.training import module_outliers as MOUT
    from stages.multi_operator_initialization import prep_driver as PD
    from stages.multi_operator_initialization import robust_calibration as RC
    root = Path(root)
    need = {"design": RC.DESIGN, "analysis": RC.RESULT, "frozen exclusion": RC.FROZEN}
    missing = [f"{what} {C.rel(p)} is not in this tree" for what, p in need.items() if not (root / C.rel(p)).is_file()]
    if missing:
        return missing
    sha = {k: C.sha256_file(root / C.rel(p)) for k, p in need.items()}
    ana, fz = C.read_json(root / C.rel(RC.RESULT)), C.read_json(root / C.rel(RC.FROZEN))
    bad = []
    if ana.get("schema") != RC.SCHEMA:
        bad.append(f"the analysis is {ana.get('schema')!r}, not {RC.SCHEMA}")
    if fz.get("schema") != RC.FROZEN_SCHEMA or fz.get("status") != "FROZEN":
        bad.append("the exclusion is not a FROZEN record of its schema")
    if fz.get("analysis_sha256") != sha["analysis"]:
        bad.append(f"the frozen exclusion names analysis {str(fz.get('analysis_sha256'))[:12]}, this tree's hashes to "
                   f"{sha['analysis'][:12]}")
    if not (fz.get("design_sha256") == ana.get("design_sha256") == sha["design"]):
        bad.append("the design, the analysis and the frozen exclusion do not name one design")
    try:
        r = RC.rule(root)
    except (KeyError, ValueError, MOUT.OutlierInputError) as exc:
        return bad + [f"the design's rule does not validate: {exc}"]
    if not (MOUT.rule_identity(r) == fz.get("rule_sha256") == ana.get("rule_sha256")) or ana.get("rule") != r:
        bad.append("the rule the design defines is not the analysis's and the frozen exclusion's")
    for f, want in (ana.get("implementation_sha256") or {}).items():
        if not (root / f).is_file() or C.sha256_file(root / f) != want:
            bad.append(f"{f} is not the bytes the analysis was derived with")
    if set(ana.get("implementation_sha256") or {}) != {"src/aadistill/training/module_outliers.py",
                                                       "scripts/stages/stage-1/multi_operator_initialization/"
                                                       "robust_calibration.py"}:
        bad.append("the analysis does not name the rule's implementation")
    src = RC.sources(root)
    steps = sorted(int(b["step"]) for b in PD.mos_diagnostic(root)["batches"]["block_indices"])
    if set(ana.get("models") or {}) != set(src) or set(fz.get("sets") or {}) != set(src):
        return bad + [f"the analysis and the frozen exclusion name models {sorted(ana.get('models') or {})} / "
                      f"{sorted(fz.get('sets') or {})}, the sealing records {sorted(src)}"]
    for m, x in ana["models"].items():
        s = fz["sets"][m]
        if x.get("problems"):
            bad.append(f"{m}: the analysis recorded problems")
            continue
        if x.get("records") != src[m]["files"] or s.get("records_sha256") != x.get("records"):
            bad.append(f"{m}: the analysis read other records than its sealing record names")
        if not (x.get("run_id") == s.get("run_id") == src[m]["run_id"]):
            bad.append(f"{m}: the analysis, the frozen set and the sealing record name other runs")
        got_steps = [int(row["step"]) for row in x.get("per_batch") or []]
        if sorted(got_steps) != steps or len(set(got_steps)) != len(got_steps) or sorted(x.get("steps") or []) != steps:
            bad.append(f"{m}: the analysis's batches {got_steps} are not the registered {steps}")
            continue
        try:
            det = {p: MOUT.persistent_upper_outliers(
                [{int(l): float(v) for l, v in row[p]["errors"].items()} for row in x["per_batch"]], r)
                for p in RC.POINTS}
        except (KeyError, MOUT.OutlierInputError) as exc:
            bad.append(f"{m}: the analysis's term errors do not re-derive: {exc}")
            continue
        if {p: det[p]["persistent"] for p in RC.POINTS} != x.get("persistent"):
            bad.append(f"{m}: the persistent sets do not re-derive from the analysis's term errors")
        if {p: det[p]["persistent"] for p in RC.POINTS if det[p]["persistent"]} != s.get("excluded_terms"):
            bad.append(f"{m}: the frozen set is not what the rule derives")
        retained = {p: len(det[p]["retained"]) for p in RC.POINTS}
        positions = {p: len(x["per_batch"][0][p]["errors"]) for p in RC.POINTS}
        if not (retained == x.get("retained_counts") == s.get("retained_counts")) or \
                not (positions == x.get("positions") == s.get("positions")):
            bad.append(f"{m}: the retained counts or positions do not re-derive")
    return bad


def strip_robust(ident: dict) -> dict:
    """A recalibration identity without what the robust objective adds (this driver's source and the ``robust``
    block): what must be the sealed calibration's for its full-MOS readings to be reused."""
    import copy
    out = copy.deepcopy(ident)
    out.pop("robust", None)
    (out.get("implementation") or {}).get("files_sha256", {}).pop(
        "scripts/stages/stage-1/multi_operator_initialization/recal_driver.py", None)
    return out


def execution_problems(root: Path = C.REPO) -> list[str]:
    """Why this tree would not compute what the sealed calibration computed, apart from the robust objective (empty when
    it would): its implementation is the sealed identity's (`calibration.identity_matches`: only the term's source may
    differ, at the two sha256 an EQUAL recurrent compatibility record compares), and the adopted init and recurrent
    config are the sealed calibration's inputs and the frozen set's run."""
    from stages.multi_operator_initialization import calibration as CAL
    from stages.multi_operator_initialization import inits as I
    from stages.multi_operator_initialization import prep_driver as PD
    root = Path(root)
    bad = []
    cal = sealed_calibration(root)
    sealed = cal["identity"]
    here = {"design_sha256": C.sha256_file(root / C.rel(C.DESIGN)), "implementation": PD.implementation_identity(root),
            "inputs": sealed["inputs"]}
    if not CAL.identity_matches(sealed, here, root):
        bad.append("this tree's calibration implementation or design is not the sealed calibration's (beyond the "
                   "compatible term source)")
    rec = C.read_json(root / I.adopted_path(C.hybrid_arm(root)))
    if rec["checkpoint"]["files_sha256"]["model.safetensors"] != sealed["inputs"]["init_model_safetensors_sha256"]:
        bad.append("the adopted init is not the one the sealed calibration measured")
    if rec["execution"]["config"]["sha256"] != sealed["inputs"]["recurrent_config_sha256"]:
        bad.append("the adopted init's recurrent config is not the sealed calibration's")
    if frozen(root)["sets"][MODEL]["run_id"] != cal["verification"]["run_id"]:
        bad.append("the frozen set was derived from another run than the sealed calibration's")
    return bad


def contract(root: Path = C.REPO) -> dict:
    """The recalibration's contract (module docstring, 1): the issued records hold together (`bound_problems`), they
    exclude something for the hybrid, its init is adopted and legal, and this tree computes what the sealed calibration
    computed apart from the robust objective (`execution_problems`). Portable: nothing here reads a dev-box path."""
    from stages.multi_operator_initialization import inits as I
    from stages.multi_operator_initialization import robust_calibration as RC
    root = Path(root)
    bad = bound_problems(root)
    ex = excluded_terms(root) if not bad else {}
    if not bad and not ex:
        bad.append("the frozen exclusion excludes nothing for the hybrid: its sealed gradients are the robust ones and "
                   "no GPU session is owed")
    arm = C.hybrid_arm(root)
    ip = root / I.adopted_path(arm)
    if not ip.is_file():
        bad.append(f"{arm}'s init is not adopted")
    else:
        bad += [f"the adopted init: {x}" for x in I.record_problems(arm, C.read_json(ip), root)]
        if not bad:
            bad += execution_problems(root)
    lay = None
    if not bad:
        try:
            lay = layout(root)
        except (DriverError, KeyError, OSError, ValueError) as exc:
            bad.append(f"the supervised layout: {exc}")
    if bad:
        raise DriverError(f"the recalibration's contract fails: {bad}")
    f = frozen(root)
    return {"exclusion": C.rel(RC.FROZEN), "exclusion_sha256": C.sha256_file(root / C.rel(RC.FROZEN)),
            "rule_sha256": f["rule_sha256"], "excluded_terms": ex,
            "design_sha256": C.sha256_file(root / C.rel(RC.DESIGN)),
            "analysis_sha256": C.sha256_file(root / C.rel(RC.RESULT)),
            "sealed_calibration": {"run_id": sealed_calibration(root)["verification"]["run_id"],
                                   "sha256": C.sha256_file(root / C.rel(SEALED))},
            "layout": lay, "expected_terms": expected_terms(lay, ex), "expected_terms_full": expected_terms(lay, {}),
            "verified": ("bound records re-derived from the tree (bound_problems), the adopted init legal, the "
                         "implementation the sealed calibration's (execution_problems); the raw sealed records are "
                         "re-hashed on the dev box before the issue")}


def _num(x) -> bool:
    import math
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def step_problems(rec: dict, *, batch: dict, terms: dict, points: list, schema: str) -> list[str]:
    """Why one batch record is not a complete, valid measurement of ``batch`` (empty when it is) -- a check of the
    measurement's integrity and numerics, never a threshold on a ratio: its schema; the registered batch (block
    indices, KD rows); exactly the four passes, each with exactly the supervision terms ``terms`` derives (set
    equality), the batch's KD rows, finite non-negative sums and a module sum that is the configured weights over its
    terms; every Gram entry finite (recomputed, not read from ``nonfinite_tensors``), the base gradient's squared norm
    positive, each built pass's positive, none negative; and its ratio the Gram's."""
    import math
    s = rec.get("step")
    bad = []
    if rec.get("schema") != schema:
        bad.append(f"step {s}: schema {rec.get('schema')!r}, not {schema}")
    want_batch = {"block_indices": [int(i) for i in batch["block_indices"]], "kd_total": int(batch["kd_total"])}
    if rec.get("step") != int(batch["step"]) or rec.get("batch") != want_batch:
        bad.append(f"step {s}: batch {rec.get('batch')} is not the registered {want_batch} at step {batch['step']}")
    kd = want_batch["kd_total"]
    passes = rec.get("passes") or {}
    if set(passes) != set(terms):
        return bad + [f"step {s}: passes {sorted(passes)}, not {sorted(terms)}"]
    n_point = {p: len({t for t in terms["aux"] if t.endswith(f":{p}")}) for p in points}
    for k, want in terms.items():
        p = passes[k]
        got = set(p.get("module_by_term") or {})
        if got != set(want):
            bad.append(f"step {s}: the {k} pass built {len(got)} terms, not the {len(want)} derived (missing "
                       f"{sorted(set(want) - got)[:4]}, extra {sorted(got - set(want))[:4]})")
            continue
        if p.get("kd_total") != kd or p.get("ce_total") != kd or p.get("module_total") != (kd if want else 0):
            bad.append(f"step {s}: the {k} pass's rows {p.get('kd_total')} / {p.get('ce_total')} / "
                       f"{p.get('module_total')} are not the batch's {kd} KD rows")
        vals = [p.get("ce_sum"), p.get("kd_sum"), p.get("module_sum"), *(p.get("module_by_term") or {}).values()]
        if not all(_num(v) and float(v) >= 0 for v in vals):
            bad.append(f"step {s}: the {k} pass's sums are not finite and non-negative")
            continue
        if k == "base" and not (float(p["ce_sum"]) > 0 and float(p["kd_sum"]) > 0):
            bad.append(f"step {s}: the base pass's CE / KD sums are not positive")
        if want:
            joint = sum(float(v) / kd / (len(points) * n_point[t.split(":")[1]])
                        for t, v in p["module_by_term"].items())
            if abs(joint - float(p["module_sum"]) / kd) > 1e-6 * max(1.0, joint):
                bad.append(f"step {s}: the {k} pass's module sum is not the configured weights over its terms")
    g = ((rec.get("gram") or {}).get("whole")) or {}
    if set(g) != set(GRAM) or not all(_num(v) for v in g.values()):
        bad.append(f"step {s}: the Gram entries are missing or not finite")
        return bad
    for part in ("by_category", "by_block"):
        if not all(_num(v) for e in ((rec.get("gram") or {}).get(part) or {}).values() for v in e.values()):
            bad.append(f"step {s}: the Gram {part} entries are not finite")
    if rec.get("nonfinite_tensors"):
        bad.append(f"step {s}: non-finite gradients {rec['nonfinite_tensors'][:3]}")
    if not g["bb"] > 0:
        bad.append(f"step {s}: the base gradient's squared norm {g['bb']} is not positive")
    for e, k in (("aa", "attention"), ("ff", "ffn"), ("xx", "aux")):
        if g[e] < 0 or (terms[k] and not g[e] > 0):
            bad.append(f"step {s}: the {k} pass's squared norm {g[e]} is not positive")
    if not bad and _num(rec.get("rho")) and abs(float(rec["rho"]) - math.sqrt(g["xx"]) / math.sqrt(g["bb"])) > \
            1e-9 * max(1.0, float(rec["rho"])):
        bad.append(f"step {s}: its rho is not the Gram's")
    return bad


def fetch_pack(work: Path, timeout_s: float = 3600) -> dict:
    """The A-MIX pack from the relay, re-hashed against the source unit's lineage (MOS's `driver.fetch` without the
    Q24 init)."""
    from stages.module_output_supervision import common as MC
    from stages.teacher_modes import token_matched_phase as TM
    from stages.teacher_parent_initialization import relay as R
    t0 = time.time()
    pack = {}
    for ri in TM.stage3_relay_inputs("train_sr_mix"):
        name = Path(ri.path).name
        r = {"relay": ri.repo, "prefix": str(Path(ri.path).parent), "files_sha256": {name: ri.sha256}, "verified": True}
        g = R.run_online("get", {"record": r, "dest": str(Path(work) / "pack")}, timeout_s=timeout_s)
        if not g.get("verified", True) or g.get("error"):
            raise DriverError(f"the pack's {name} did not arrive: {g}")
        pack[name] = ri.sha256
    want = MC.source_unit()["config"]["lineage"]["data"][0]["files_sha256"]
    if {k: v for k, v in pack.items() if k in want} != want:
        raise DriverError(f"the pack's files are not the source unit's: {pack} vs {want}")
    got = {n: C.sha256_file(Path(work) / "pack" / n) for n in want}
    if got != want:
        raise DriverError(f"the fetched pack hashes to {got}, not {want}")
    return {"pack_dir": Path(work) / "pack", "seconds": time.time() - t0, "inputs": {"pack_files_sha256": got}}


def run_identity(inputs: dict, contract_doc: dict, root: Path = C.REPO) -> dict:
    """The sealed calibration's identity (`prep_driver.run_identity`) plus the robust objective's: the frozen exclusion
    and the design that froze it."""
    from stages.multi_operator_initialization import prep_driver as PD
    ident = PD.run_identity(inputs, root)
    ident["implementation"]["files_sha256"]["scripts/stages/stage-1/multi_operator_initialization/recal_driver.py"] = \
        C.sha256_file(Path(root) / "scripts/stages/stage-1/multi_operator_initialization/recal_driver.py")
    ident["robust"] = {k: contract_doc[k] for k in ("exclusion_sha256", "rule_sha256", "excluded_terms",
                                                    "design_sha256")}
    return ident


def takeover_spec(root: Path = C.REPO):
    """This driver's takeover (`takeover.Spec`): its kind and arm, its records' directory as the reusable evidence."""
    from stages.multi_operator_initialization import takeover as T
    return T.Spec(kind=C.recal_session(root)["kind"], arm=C.hybrid_arm(root), restored_schema=RESTORED_SCHEMA,
                  report_schema=REPORT_SCHEMA, evidence=(f"{RECORDS}/",))


def take_over(resume: Path, out: Path, run_id: str | None = None, root: Path = C.REPO) -> dict:
    """An earlier attempt's secured evidence (`takeover.take_over`, moi_prep's mechanism): the launcher's ``.tgz`` or a
    directory; its batch records stay at their paths and only those made under THIS run's identity by a run of the
    verified chain, complete and valid, are reused (`calibrate`); its report and takeover record are left behind."""
    from stages.multi_operator_initialization import takeover as T
    return T.take_over(resume, out, run_id, takeover_spec(root), error=DriverError)


def load_calibration(rec: dict, fetched: dict, work: Path, device: str, excluded: dict, root: Path = C.REPO):
    """`prep_driver.load_calibration` with ``excluded`` in the unit config's ``loss.module_output.excluded_terms``:
    the same student (fp32, the adopted init under the recurrent config), teacher (bf16), batches and trainer."""
    import torch
    from types import SimpleNamespace
    from aadistill.data.ladder import ladder_blocks
    from aadistill.infrastructure.env import set_determinism
    from aadistill.initialization.adapters.families import register_custom_model_families
    from aadistill.models.teacher import load_teacher
    from aadistill.training.train import Trainer
    from stages.module_output_supervision import driver as MD
    from stages.multi_operator_initialization import prep_driver as PD
    from transformers import AutoModelForCausalLM
    bad = MD.teacher_bytes_problems()
    if bad:
        raise DriverError("; ".join(bad))
    u = PD.expected_plan(root)["units"][0]
    rdir = PD.recurrent_dir(PD.local_init(rec, work, root), work / rec["arm"] / "recurrent_student", root)
    register_custom_model_families()
    set_determinism(int(u["config"]["seed"]))
    student = AutoModelForCausalLM.from_pretrained(str(rdir), dtype=torch.float32)
    ident = MD.student_identity(student, rdir)
    t = u["config"]["teacher"]
    teacher, _tok, t_ident = load_teacher(t["model_id"], t["revision"], dtype=t["dtype"], device="cpu")
    train, _val, _stats = ladder_blocks(fetched["pack_dir"], u["config"]["rung"], n_val=u["config"].get("val_blocks", 16))
    w = float(PD.mos_diagnostic(root)["engineering"]["weight"])
    cfg = PD.unit_config(w, student_path=str(rdir), out_dir=str(work / "trainer" / "recalibration"), root=root)
    cfg["loss"]["module_output"]["excluded_terms"] = {p: sorted(int(l) for l in ls) for p, ls in excluded.items() if ls}
    tr = Trainer(cfg, student, train, None, teacher=teacher, device=device)
    MD.guard(tr)
    inputs = {"init_model_safetensors_sha256": rec["checkpoint"]["files_sha256"]["model.safetensors"],
              "recurrent_config_sha256": rec["execution"]["config"]["sha256"],
              "pack_files_sha256": dict(fetched["inputs"]["pack_files_sha256"]),
              "teacher_weights_sha256": dict(u["config"]["lineage"]["teacher"]["weights_sha256"])}
    return SimpleNamespace(student=student, teacher=teacher, train=train, trainer=tr, rdir=rdir, cfg=cfg,
                           inputs=inputs, identity={"student": ident, "teacher": t_ident})


def step_path(out: Path, step: int) -> Path:
    return Path(out) / RECORDS / f"step_{step:05d}.json"


def trainer_layout(tr) -> dict:
    """The term the trainer actually builds (`aadistill.training.module_output.Layout`): its points, logical layers,
    schedule, exclusion and terms, as recorded beside each batch."""
    lay = tr.module_layout
    return {"points": list(lay.points), "logical_layers": len(lay.layers), "schedule": list(lay.schedule),
            "excluded_terms": {p: sorted(int(x) for x in ls) for p, ls in lay.excluded.items() if ls},
            "terms": sorted((f"{l}:{p}" for l, p in lay.terms), key=lambda s: (int(s.split(":")[0]), s))}


def calibrate(env, out: Path, device: str, run_id: str, status, ident: dict, deadline: float | None,
              root: Path = C.REPO, *, allowed: set, contract_doc: dict) -> dict:
    """`prep_driver.calibrate`'s loop: MOS's gradient passes per registered batch, each record written when it
    completes with the parameters' fingerprint before and after its passes and the layout it was built on; a record
    already here (taken over) is reused only when it was made under THIS identity by a run of the verified chain, on the
    same parameters, and is a complete, valid measurement (`step_problems`)."""
    import math
    from stages.module_output_supervision import driver as MD
    from stages.multi_operator_initialization import prep_driver as PD
    diag = PD.mos_diagnostic(root)
    lay = trainer_layout(env.trainer)
    before = MD.fingerprint(env.student)
    done, refused_reuse = {}, {}
    for b in diag["batches"]["block_indices"]:
        s = int(b["step"])
        p = step_path(out, s)
        if p.is_file():
            old = C.read_json(p)
            why = step_problems(old, batch=b, terms=contract_doc["expected_terms"], points=lay["points"],
                                schema=STEP_SCHEMA)
            if old.get("identity") != ident:
                why.append("made under another identity")
            if old.get("run_id") not in allowed:
                why.append(f"made by run {old.get('run_id')!r}, not one of the verified chain")
            if (old.get("parameters") or {}).get("before") != before or \
                    (old.get("parameters") or {}).get("after") != before or old.get("layout") != lay:
                why.append("measured on other parameters or another layout")
            if not why:
                done[s] = {"reused": True, "run_id": old.get("run_id")}
                continue
            refused_reuse[s] = why[:4]
        if deadline is not None and time.time() > deadline - 900:
            raise DriverError(f"the session's deadline leaves no room for batch {s}")
        idx, kd_total, _parts = MD._batch(env.trainer, s)
        if idx != list(b["block_indices"]) or kd_total != int(b["kd_total"]):
            raise DriverError(f"batch {s}: {idx} / {kd_total} is not MOS's {b['block_indices']} / {b['kd_total']}")
        t0 = time.time()
        fp0 = MD.fingerprint(env.student)
        g = MD.gradient_passes(env.trainer, s, device)
        fp1 = MD.fingerprint(env.student)
        w = g["gram"]["whole"]
        rho = math.sqrt(w["xx"]) / math.sqrt(w["bb"]) if w["bb"] > 0 and w["xx"] >= 0 else None
        rec = {"schema": STEP_SCHEMA, "run_id": run_id, "step": s, "identity": ident,
               "batch": {"block_indices": idx, "kd_total": kd_total}, "passes": g["passes"], "gram": g["gram"],
               "nonfinite_tensors": g["nonfinite_tensors"], "rho": rho, "layout": lay,
               "parameters": {"before": fp0, "after": fp1, "unchanged": fp0 == fp1 == before,
                              "fingerprint": "module_output_supervision.driver.fingerprint (integer bit sums and "
                                             "squared sums per tensor)"},
               "unique_trainable_parameters": int(sum(q.numel() for _n, q in MD.named_trainable(env.trainer))),
               "trainable_tensors": len(MD.named_trainable(env.trainer)), "seconds": round(time.time() - t0, 1),
               "utc": C.utc()}
        C.write_json(p, rec)
        if fp1 != before:
            raise DriverError(f"batch {s}: the student's parameters changed during its gradient passes")
        bad = step_problems(rec, batch=b, terms=contract_doc["expected_terms"], points=lay["points"],
                            schema=STEP_SCHEMA)
        if bad:
            raise DriverError(f"batch {s} is not a valid measurement: {bad[:4]}")
        done[s] = {"reused": False, "rho": rho}
        status.mark(f"RECALIBRATION_BATCH:{s}")
    after = MD.fingerprint(env.student)
    if after != before:
        raise DriverError("the student's parameters changed during the calibration passes")
    return {"batches": done, "reuse_refused": refused_reuse, "parameters_unchanged": True,
            "fingerprint_before": before, "fingerprint_after": after, "layout": lay,
            "refused_optimizer_steps": getattr(env.trainer, "_refused_steps", 0)}


def run(out: Path, work: Path, device: str, status, run_id: str, deadline: float | None, report: dict,
        root: Path = C.REPO) -> None:
    from stages.module_output_supervision import numerics_resources as NR
    from stages.multi_operator_initialization import inits as I
    from stages.multi_operator_initialization import prep_driver as PD
    trace = report.setdefault("memory_trace", [])

    def mark(label: str) -> None:
        trace.append(NR.snapshot(label, work))
        status.mark(label)
    report["host"] = PD.host(work, root)
    mark("HOST_OK")
    fetched = fetch_pack(work)
    report["inputs"] = {"seconds": round(fetched["seconds"], 1), **fetched["inputs"]}
    mark("INPUTS_FETCHED")
    arm = C.hybrid_arm(root)
    rec = C.read_json(Path(root) / I.adopted_path(arm))
    con = report["contract"]
    env = load_calibration(rec, fetched, work, device, con["excluded_terms"], root)
    lay = trainer_layout(env.trainer)
    if lay["excluded_terms"] != con["excluded_terms"]:
        raise DriverError(f"the trainer's term excludes {lay['excluded_terms']}, not the frozen set")
    if set(lay["terms"]) != set(con["expected_terms"]["aux"]) or lay["points"] != con["layout"]["points"] or \
            lay["logical_layers"] != con["layout"]["logical_layers"] or lay["schedule"] != con["layout"]["schedule"]:
        raise DriverError("the trainer's supervised terms are not the ones the config and layout derive: "
                          f"{len(lay['terms'])} built, {len(con['expected_terms']['aux'])} derived")
    trace.append(NR.snapshot("CALIBRATION_LOADED", work))
    bad = PD.batch_problems(env, root)
    if bad:
        raise DriverError("; ".join(bad))
    ident = run_identity(env.inputs, con, root)
    if ident["inputs"] != sealed_calibration(root)["identity"]["inputs"]:
        raise DriverError("the session's inputs (init, recurrent config, pack, teacher) are not the sealed "
                          "calibration's: its full-MOS readings could not be reused")
    report["identity"] = ident
    allowed = {run_id, *(report.get("attempt_chain") or [])}
    report["calibration"] = calibrate(env, out, device, run_id, status, ident, deadline, root, allowed=allowed,
                                      contract_doc=con)
    mark("RECALIBRATION_DONE")


def _deadline(s: str | None) -> float | None:
    from stages.multi_operator_initialization import prep_driver as PD
    return PD._deadline(s)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--session-deadline-utc", default=None)
    ap.add_argument("--check-only", action="store_true", help="$0: the contract only (nothing loaded or fetched)")
    a = ap.parse_args(argv)
    from aadistill.initialization.adapters import register_builtin_adapters
    from stages.reasoning_inheritance.driver import Status
    register_builtin_adapters()                  #: the recurrent student's blocks resolve through the qwen3 adapter
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    status = Status(Path(a.status))
    report = {"schema": REPORT_SCHEMA, "run_id": a.run_id, "started_utc": C.utc(), "status": "RUNNING",
              "attempt_chain": []}

    def save() -> None:
        C.write_json(out / "report.json", report)

    ok = False
    try:
        if a.resume:
            got = take_over(Path(a.resume), out, a.run_id)
            report.update(resumed_from={k: got[k] for k in ("from", "archive_sha256", "source_run", "taken",
                                                             "reusable", "left_behind")},
                          attempt_chain=[r for r in got["source_runs"] if r])
        report["contract"] = contract()
        save()
        status.mark("CONTRACT_OK")
        if a.check_only:
            report["status"] = "CHECK_ONLY"
            ok = True
            return 0
        run(out, work, a.device, status, a.run_id, _deadline(a.session_deadline_utc), report)
        report["status"] = "COMPLETE"
        ok = True
    except BaseException as exc:  # noqa: BLE001
        report["status"] = "FAILED"
        report["error"] = {"error": repr(exc)[:2000], "traceback": traceback.format_exc()[-6000:]}
    finally:
        report["finished_utc"] = C.utc()
        save()
        status.mark("ALL_DONE" if ok else "RUN_FAILED")
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
