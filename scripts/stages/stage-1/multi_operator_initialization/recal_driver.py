#!/usr/bin/env python3
"""On-pod driver of MOI's robust MOS recalibration (kind ``moi_recal``, one L40S): the hybrid's gradient passes on
MOS's eight registered batches at its ADOPTED UNTRAINED init, with the frozen persistent-outlier set excluded from the
MOS term (``configs/stages/stage-1/multi_operator_initialization/robust_exclusion.json``). Nothing is built, trained,
saved as a model, smoke-tested or engineered; the coefficient is computed on the dev box afterwards
(`robust_calibration.py recal-analyze`).

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1:scripts/stages/stage-0/calibration_volume \\
        /opt/train/bin/python scripts/stages/stage-1/multi_operator_initialization/recal_driver.py --run-id <run> \\
        --out <evidence> --work <scratch> --status <file> --device cuda [--resume <secured evidence>] \\
        [--session-deadline-utc <UTC>] [--check-only]

1. **Contract** ($0, also ``--check-only`` on the dev box): the frozen exclusion is the analysis's
   (`robust_calibration.check`), it excludes something for the hybrid (an empty set needs no GPU: the sealed gradients
   are the robust ones), and the hybrid's init is adopted. **Host**: `prep_driver.host` (the container's memory and
   disk against the prep plan's need, which is larger than this session's).
2. **Inputs**: the A-MIX pack from the relay, re-hashed against the source unit's lineage (no Q24 init: nothing is
   built or gated here); the adopted init from its verified relay copy, re-hashed (`prep_driver.local_init`).
3. **Passes** (`load_calibration`: `prep_driver.load_calibration`'s student, teacher, batches and trainer, with the
   frozen ``excluded_terms`` in the unit config's ``loss.module_output``; `prep_driver.batch_problems`; `calibrate`:
   `prep_driver.calibrate`'s loop into ``robust_calibration/records`` -- both here, so the sealed calibration's
   implementation files stay its own bytes): MOS's four gradient passes per batch -- the base (0.25 CE + KD), attention, FFN
   and the whole term -- where the FFN and whole-term passes are the ROBUST objective's (the excluded terms not
   built, each point re-averaged over its retained terms) and the base and attention passes the same definitions as
   the sealed calibration's (a reproducibility check of the full readings the analysis reuses). A record made under
   THIS identity by a run of the attempt chain is reused; the parameters' fingerprint unchanged; every optimizer step
   refused.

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


class DriverError(RuntimeError):
    pass


def frozen(root: Path = C.REPO) -> dict:
    from stages.multi_operator_initialization import robust_calibration as RC
    return C.read_json(Path(root) / C.rel(RC.FROZEN))


def excluded_terms(root: Path = C.REPO) -> dict:
    return {p: list(ls) for p, ls in frozen(root)["sets"][MODEL]["excluded_terms"].items() if ls}


def contract(root: Path = C.REPO) -> dict:
    """The frozen exclusion stands (module docstring, 1)."""
    from stages.multi_operator_initialization import inits as I
    from stages.multi_operator_initialization import robust_calibration as RC
    bad = RC.check(root)
    ex = excluded_terms(root) if not bad else {}
    if not bad and not ex:
        bad.append("the frozen exclusion excludes nothing for the hybrid: its sealed gradients are the robust ones and "
                   "no GPU session is owed")
    arm = C.hybrid_arm(root)
    if not (Path(root) / I.adopted_path(arm)).is_file():
        bad.append(f"{arm}'s init is not adopted")
    if bad:
        raise DriverError(f"the recalibration's contract fails: {bad}")
    f = frozen(root)
    return {"exclusion": C.rel(RC.FROZEN), "exclusion_sha256": C.sha256_file(Path(root) / C.rel(RC.FROZEN)),
            "rule_sha256": f["rule_sha256"], "excluded_terms": ex,
            "design_sha256": C.sha256_file(Path(root) / C.rel(RC.DESIGN))}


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


def take_over(resume: Path, out: Path) -> dict:
    """An earlier attempt's secured batch records (``robust_calibration/records``) and its run chain; nothing else is
    inherited. A source with no report refuses."""
    src = Path(resume)
    rp = src / "report.json"
    if not rp.is_file():
        raise DriverError(f"{src} holds no recalibration report: never read as a fresh run")
    rep = C.read_json(rp)
    if rep.get("schema") != REPORT_SCHEMA:
        raise DriverError(f"{rp} is not a recalibration report")
    taken = []
    for f in sorted((src / RECORDS).glob("step_*.json")) if (src / RECORDS).is_dir() else []:
        dst = Path(out) / RECORDS / f.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
        taken.append(f.name)
    return {"from": str(src), "source_run": rep.get("run_id"),
            "source_runs": [*(rep.get("attempt_chain") or []), rep.get("run_id")], "taken": taken}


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


def calibrate(env, out: Path, device: str, run_id: str, status, ident: dict, deadline: float | None,
              root: Path = C.REPO, *, allowed: set) -> dict:
    """`prep_driver.calibrate`'s loop: MOS's gradient passes per registered batch, each record written when it
    completes; a record already here is reused only when it was made under THIS identity by a run of the chain."""
    import math
    from stages.module_output_supervision import driver as MD
    from stages.multi_operator_initialization import prep_driver as PD
    diag = PD.mos_diagnostic(root)
    before = MD.fingerprint(env.student)
    done = {}
    for b in diag["batches"]["block_indices"]:
        s = int(b["step"])
        p = step_path(out, s)
        if p.is_file():
            old = C.read_json(p)
            if old.get("identity") == ident and old.get("schema") == STEP_SCHEMA and old.get("run_id") in allowed:
                done[s] = {"reused": True, "run_id": old.get("run_id")}
                continue
        if deadline is not None and time.time() > deadline - 900:
            raise DriverError(f"the session's deadline leaves no room for batch {s}")
        idx, kd_total, _parts = MD._batch(env.trainer, s)
        if idx != list(b["block_indices"]) or kd_total != int(b["kd_total"]):
            raise DriverError(f"batch {s}: {idx} / {kd_total} is not MOS's {b['block_indices']} / {b['kd_total']}")
        t0 = time.time()
        g = MD.gradient_passes(env.trainer, s, device)
        w = g["gram"]["whole"]
        rho = math.sqrt(w["xx"]) / math.sqrt(w["bb"]) if w["bb"] > 0 and w["xx"] >= 0 else None
        rec = {"schema": STEP_SCHEMA, "run_id": run_id, "step": s, "identity": ident,
               "batch": {"block_indices": idx, "kd_total": kd_total}, "passes": g["passes"], "gram": g["gram"],
               "nonfinite_tensors": g["nonfinite_tensors"], "rho": rho,
               "unique_trainable_parameters": int(sum(q.numel() for _n, q in MD.named_trainable(env.trainer))),
               "trainable_tensors": len(MD.named_trainable(env.trainer)), "seconds": round(time.time() - t0, 1),
               "utc": C.utc()}
        C.write_json(p, rec)
        done[s] = {"reused": False, "rho": rho}
        status.mark(f"RECALIBRATION_BATCH:{s}")
    if MD.fingerprint(env.student) != before:
        raise DriverError("the student's parameters changed during the calibration passes")
    return {"batches": done, "parameters_unchanged": True,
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
    env = load_calibration(rec, fetched, work, device, report["contract"]["excluded_terms"], root)
    ex = env.trainer.module_layout.excluded
    if {p: sorted(ls) for p, ls in ex.items() if ls} != report["contract"]["excluded_terms"]:
        raise DriverError(f"the trainer's term excludes {ex}, not the frozen set")
    trace.append(NR.snapshot("CALIBRATION_LOADED", work))
    bad = PD.batch_problems(env, root)
    if bad:
        raise DriverError("; ".join(bad))
    ident = run_identity(env.inputs, report["contract"], root)
    report["identity"] = ident
    allowed = {run_id, *(report.get("attempt_chain") or [])}
    report["calibration"] = calibrate(env, out, device, run_id, status, ident, deadline, root, allowed=allowed)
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
            got = take_over(Path(a.resume), out)
            report.update(resumed_from={k: got[k] for k in ("from", "source_run", "taken")},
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
