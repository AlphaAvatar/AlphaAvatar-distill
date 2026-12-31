#!/usr/bin/env python3
"""On-pod driver of DMR1's training sessions (every variant): one arm's two seeds trained with SOB1's depth recipe from
the arm's training-pre initialization, each seed's final weights made durable, then each evaluated at 8,192 tokens in
both modes, every set bound to that seed's final weights.

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1:scripts/stages/stage-0/calibration_volume \\
        /opt/train/bin/python scripts/stages/stage-1/depth_merge/train_driver.py --authorization <a.json> \\
        --out <evidence> --status <file> --plan <the arm's training_plan_<arm>.json> --prefix-root <relay root> \\
        --unit-deadline-hours <h> [--session-deadline-utc <t>] --vllm-python /opt/vllm/bin/python --attempt <run id> \\
        [--resume <secured evidence>]

It is SOB1's phase-2 state machine (`single_operator_budget.train_driver.run_unit`, on TPI1's durability helpers),
bound to the arm's design (`depth_merge.common.bind_for`), with two additions:

* **a recurrent arm's initialization** (depth_loop_kept, depth_loop_split): `stage_init` fetches the BASE's verified relay
  copy (its weights and config, re-hashed), then writes the plan's recurrent config text over the config and checks its
  sha256 -- so the trainer loads `RecurrentDepthForCausalLM` (36 logical layers over the base's 16 or 18 blocks) and
  the weights are the base's byte for byte. Training, its save points and its final carry that config; nothing else changes;
* **the engine validation** (a plan with ``engine_validation.required``: each V2 session): after the contract and
  before any training, `engine_validation` stages the first unit's init and runs `depth_recurrence.engine_check`; a
  FAIL ends the session (RUN_FAILED) with nothing trained, a PASS already in the taken-over evidence is not repeated;
* **the evaluation engine** loads the recurrent architecture through the out-of-tree vLLM model: for a recurrent
  arm this driver puts ``src`` and the plugin directory on the runners' ``PYTHONPATH``
  (`shared.rollout.vllm_plugin_path`) before any of them start; a stock Qwen3 arm (depth_merge) keeps SOB1's runner
  environment exactly.

Per unit, as SOB1's (`single_operator_budget.train_driver` module docstring): a final that exists anywhere is
restored, never retrained; training happens only when no final exists; a set is complete only on its files, and only
the items no proven part holds are generated. The session ends ``SESSION_COMPLETE`` only when the arm's two finals
are durable and its four sets complete (`completion.session`).

From the contract to the terminal path, the container's memory (its cgroup's limit, usage, peak, ``memory.stat``
categories and OOM events; the host's ``/proc/meminfo`` beside them, labelled as the host's) is sampled and kept per
phase in ``container_memory.json`` (`start_memory_record`, `MEMORY_PHASES`), with its summary in units.json. A record
only: nothing in the session reads it, and it changes no training, ordering, gate or exit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1", "scripts/stages/stage-0/calibration_volume"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from shared.pod.parallel_units import LEDGER_ENV as PU_LEDGER_ENV  # noqa: E402
from stages.depth_merge import common as DC  # noqa: E402

SCHEMA = "aadistill.dmr1.train_units/v1"
#: the container's memory through the session (`shared.pod.container_memory`), beside units.json in the evidence
MEMORY_FILE = "container_memory.json"
#: the markers that open a phase of that record (`memory_phase`): the phase is named with the marker's own fields
#: (``train:<unit>``, ``persist_final:<unit>``, ``eval:<unit>:<mode>``) and runs to the next marker that opens one;
#: every other marker is recorded inside the phase it falls in. ``persist_final`` is the final's securing after its
#: training (upload, verifying download, handoff); a final already on the pod at the start is secured inside the
#: phase before it, which no marker separates
MEMORY_PHASES = {"CONTRACT_OK": "prepare", "ENGINE_CHECK_START": "engine_check", "ENGINE_CHECK_PASSED": "prepare",
                 "TRAIN_START": "train", "TRAINED": "persist_final", "FINAL_DURABLE": "final_durable",
                 "EVAL_START": "eval", "EVAL_DONE": "after_eval", "UNIT_DONE": "after_unit",
                 "SESSION_COMPLETE": "closeout"}


class DriverError(RuntimeError):
    pass


def memory_phase(marker: str) -> str | None:
    """The phase ``marker`` opens in the container's memory record (`MEMORY_PHASES`), or None."""
    head, _, rest = str(marker).partition(":")
    name = MEMORY_PHASES.get(head)
    return None if name is None else f"{name}:{rest}" if rest else name


def start_memory_record(out: Path, attempt: str) -> tuple[object | None, dict]:
    """The container's memory sampled from here to the terminal path (`shared.pod.container_memory.Sampler`, into
    ``out/container_memory.json``), and what units.json says of it. A record, never a gate: nothing in the session
    reads it, and a monitor that does not start is recorded and the session goes on without it."""
    try:
        from shared.pod.container_memory import Sampler
        return (Sampler(Path(out) / MEMORY_FILE, phase="prepare", attempt=attempt).start(),
                {"file": MEMORY_FILE, "started": True})
    except Exception as exc:  # noqa: BLE001
        return None, {"file": None, "started": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}


def stop_memory_record(sampler, marker: str) -> dict:
    """The terminal path's last reading (labelled with the terminal ``marker``, before it is written), the sampler's
    thread stopped and its summary for units.json. Never raises."""
    try:
        return sampler.stop(marker=marker)
    except Exception as exc:  # noqa: BLE001
        return {"file": MEMORY_FILE, "error": f"stopping the monitor: {type(exc).__name__}: {str(exc)[:300]}"}


def _moi_kinds() -> tuple[str, ...]:
    from stages.multi_operator_initialization import common as MOIC
    return tuple(MOIC.kinds().values())


def launcher_of(arm: str, kind: str | None = None):
    """The variant's launch module (its STUDY, Authorization) and the training kind of ``arm``: ``kind`` -- the one
    the session's authorization names -- refused unless it is a training kind of that variant training ``arm``;
    without it, the first such kind (an arm one kind trains)."""
    if DC.is_multi_operator(arm) or (kind is not None and kind in _moi_kinds()):
        #: MOI's own arm, or an arm of another study (Q24 + MOS) that MOI's pair kind trains under its second-seed design
        from stages.multi_operator_initialization import launch as L
    elif DC.is_recurrent(arm):
        from stages.depth_recurrence import launch as L
    elif DC.is_margin_selection(arm):
        from stages.depth_margin_selection import launch as L
    elif DC.is_residual_selection(arm):
        from stages.depth_residual_selection import launch as L
    elif DC.is_end_residual_selection(arm):
        from stages.depth_end_residual_selection import launch as L
    elif DC.is_ffn_attention_allocation(arm):
        from stages.ffn_attention_allocation import launch as L
    elif DC.is_module_output_supervision(arm):
        from stages.module_output_supervision import launch as L
    else:
        from stages.depth_merge import launch as L
    kinds = [k for k, arms in L.VARIANT.train_kinds.items() if arm in arms]
    if kind is None:
        return L, kinds[0]
    if kind not in kinds:
        raise DriverError(f"the authorization names kind {kind!r}, not one of the kinds training {arm} ({kinds})")
    return L, kind



def read_authorization(path, arm: str):
    """The session's artifact read under the study of the KIND it names (`launcher_of`), with that kind: an arm of one
    study that a later study's kind trains (Q24 + MOS under MOI's ``moi_train``) is read under the kind's study, never
    its own. moi_train attempt 1 (2026-12-28) died 5 s in: the arm's own study (MOS) picked the loader, and MOS's loader
    refused ``moi_train`` before the kind was looked at. The name in the file only picks the loader; that loader's
    checks (its sha256, the kind among its study's kinds) decide, and the kind it verified must be the one that
    picked it."""
    try:
        named = (json.loads(Path(path).read_text()).get("stage_conditions") or {}).get("kind")
    except (OSError, ValueError):
        named = None                             #: the loader refuses a missing or unreadable artifact itself
    L, kind = launcher_of(arm, named)
    auth = L.Authorization.load(path)
    got = (getattr(auth, "stage_conditions", None) or {}).get("kind")
    if got != kind:
        raise DriverError(f"the artifact read names kind {got!r}; its loader was chosen for {kind!r}")
    return L, kind, auth

#: the configs a plan binds as what a unit is LOADED with, each written over the init's saved config.json: a recurrent
#: arm's (`plan.recurrent_binding`) and a stock arm's whose design binds one (`plan.run_config_binding`)
RUN_CONFIG_KEYS = ("recurrent_config", "run_config")
#: what the final's saved config must keep from the run config (`final_config_problems`)
FINAL_CONFIG_FIELDS = ("architectures", "model_type", "num_hidden_layers", "hidden_size", "intermediate_size",
                       "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size", "tie_word_embeddings",
                       "layer_to_block")


def run_config_of(u: dict) -> tuple[str, dict] | None:
    """``(key, binding)`` of the run config the unit's plan binds, or None (the init's own config.json runs)."""
    got = [(k, u["initialization"][k]) for k in RUN_CONFIG_KEYS if k in (u.get("initialization") or {})]
    if len(got) > 1:
        raise DriverError(f"{u['unit']}: the plan binds two run configs ({[k for k, _ in got]})")
    return got[0] if got else None


def write_recurrent_config(u: dict, student_path: Path, key: str = "recurrent_config") -> dict:
    """The plan's run config text (``key``: the recurrent config, or a stock arm's run config) over the base's
    ``config.json`` (atomically), checked by sha256."""
    from stages.teacher_parent_initialization import relay as R
    rc = u["initialization"][key]
    dest = Path(student_path) / "config.json"
    tmp = dest.with_name(".config.json.partial")
    tmp.write_text(rc["text"])
    os.replace(tmp, dest)
    got = R.sha256_file(dest)
    if got != rc["sha256"]:
        raise DriverError(f"{u['unit']}: the {key} written hashes to {got[:12]}, the plan's {rc['sha256'][:12]}")
    return {"config": str(dest), "sha256": got, "from": rc["path"]}


def final_config_problems(u: dict, model_dir: Path) -> list[str]:
    """Why the final's saved config is not the run config the plan binds (empty when it is, or when the plan binds
    none): the unit's student config.json is the bound text (sha256), and the final's config.json keeps its class,
    type and geometry (`FINAL_CONFIG_FIELDS`) -- checked here, before any evaluation reads the final, never assumed
    from the saving library's own rewriting."""
    rc = run_config_of(u)
    if rc is None:
        return []
    from stages.teacher_parent_initialization import relay as R
    key, ref = rc
    bad = []
    student = Path(u["config"]["student_path"]) / "config.json"
    #: a student staged on this pod (it trained here) was loaded with the bound text; a final restored onto a fresh
    #: pod for its evaluation has no student here, and only the final's own config is read
    if student.is_file() and R.sha256_file(student) != ref["sha256"]:
        bad.append(f"{u['unit']}: the student was not loaded with the plan's {key} ({student})")
    p = Path(model_dir) / "config.json"
    if not p.is_file():
        return bad + [f"{u['unit']}: the final has no config.json"]
    want, got = json.loads(ref["text"]), json.loads(p.read_text())
    diff = [k for k in FINAL_CONFIG_FIELDS if (k in want or k in got) and want.get(k) != got.get(k)]
    if diff:
        bad.append(f"{u['unit']}: the final's config differs from the plan's {key} in {diff}")
    return bad


def stage_init(u: dict, dur: dict) -> dict:
    """A unit's initialization at its student path: the base's relay copy (`TD.fetch_init`) unless the path already
    holds the plan's weights (staged by `engine_validation`), then, for a recurrent unit, its config
    (`write_recurrent_config`)."""
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    w = Path(u["config"]["student_path"]) / "model.safetensors"
    want = u["config"]["lineage"]["initialization"]["model_safetensors_sha256"]
    if w.is_file() and R.sha256_file(w) == want:
        got = {"path": str(w.parent), "from": "already staged on this pod, re-hashed", "utc": TD.utc()}
    else:
        got = TD.fetch_init(u, dur)
    rc = run_config_of(u)
    if rc is not None:                          #: the recurrent config, or a stock arm's bound run config
        got[rc[0]] = write_recurrent_config(u, Path(u["config"]["student_path"]), rc[0])
    return got


def engine_validation(u: dict, plan: dict, out: Path, dur: dict, vllm_python: str, mark) -> dict:
    """The plan's engine validation before any training step (`depth_recurrence.engine_check`), checked on this pod
    against this plan and this pod's environment (`record_problems`, which re-derives the verdict from the metrics):

    * ``mode: reuse`` (an arm after the first): the canonical record the plan names must stand; otherwise nothing
      trains -- the check is not re-run here;
    * ``mode: run``: a record already in the taken-over evidence is kept only if it stands; otherwise the first unit's
      init is staged and the check runs, and a result that does not stand trains nothing."""
    from stages.depth_recurrence import engine_check as EC
    from stages.teacher_parent_initialization import train_driver as TD
    ev = plan["engine_validation"]
    env = EC.environment(vllm_python)
    if ev.get("mode") == "reuse":
        p = REPO / ev["record"]
        bad = (EC.record_problems(TD.read_json(p), plan, env=env, verify_inputs=True) if p.is_file()
               else [f"{ev['record']} is not in this checkout"])
        if bad:
            mark("ENGINE_CHECK_NOT_APPLICABLE")
            raise DriverError(f"no engine validation stands for this plan, nothing was trained: {bad}")
        mark("ENGINE_CHECK_REUSED")
        return {"status": "PASS", "record": ev["record"], "reused": True, "from_arm": ev.get("from_arm")}
    p = Path(out) / "engine_check" / "engine_check.json"
    if p.is_file() and not EC.record_problems(TD.read_json(p), plan, env=env, verify_inputs=True):
        return {"status": "PASS", "record": str(p), "reused": True}
    mark("ENGINE_CHECK_START")
    stage_init(u, dur)
    doc = EC.run(plan, Path(u["config"]["student_path"]), Path(out) / "engine_check", vllm_python)
    bad = EC.record_problems(doc, plan, env=env, verify_inputs=True)
    if bad:
        mark("ENGINE_CHECK_FAILED")
        raise DriverError(f"the engine validation failed, nothing was trained: {bad}")
    mark("ENGINE_CHECK_PASSED")
    return {"status": "PASS", "record": str(p), "checks": doc["checks"]}


def start_gate(stage_conditions: dict, arm: str | None = None):
    """``(from_step, total_steps, deadline_seconds) -> check`` from the artifact's attempt terms
    (`attempt_budget.start_check` on their ``training_rule``: a pair's, this ``arm``'s), or None for an artifact that
    binds none."""
    raw = (stage_conditions or {}).get("attempt_terms")
    if not raw:
        return None
    from stages.depth_merge import attempt_budget as AB
    rule = AB.training_rule_of(json.loads(raw), arm)

    def gate(from_step: int, total_steps: int, deadline_seconds: float) -> dict:
        return AB.start_check(rule, from_step=from_step, total_steps=total_steps, deadline_seconds=deadline_seconds)
    return gate


def resume_manifest_problems(out: Path, arm: str, plan_path: Path) -> list[str]:
    """A taken-over archive with a manifest (`session.resume_manifest`) must be this arm's evidence, under this plan
    (its sha256: the plan binds the init), every file the manifest names re-hashed here; an archive without one (an
    earlier format) is accepted as before."""
    from stages.teacher_parent_initialization import relay as R
    m = Path(out) / "resume_manifest.json"
    if not m.is_file():
        return []
    doc = json.loads(m.read_text())
    bad = []
    if doc.get("arm") not in (None, arm):
        bad.append(f"the archive is {doc.get('arm')}'s, not {arm}'s")
    plan = doc.get("plan") or {}
    if plan and plan.get("sha256") != R.sha256_file(plan_path):
        bad.append(f"the archive was made under another plan ({str(plan.get('sha256'))[:12]})")
    for rel, sha in (doc.get("files_sha256") or {}).items():
        f = Path(out) / rel
        if f.is_file() and R.sha256_file(f) != sha and rel not in ("units.json", "report.json"):
            bad.append(f"{rel} differs from the archive's manifest")
    return bad


def start_barrier(a, arm: str, record: dict, units: list[dict], *, gpu_check=None):
    """The unit's side of the pod's start barrier (`shared.pod.parallel_units.StartBarrier`) for a unit trained beside
    others (`pair_driver` passes ``--barrier-*``; the party is the arm, the attempt the session's run id), else None
    (every single-arm session as before). Its READY carries this driver's own facts -- the authorization verified on
    the pod, the plan the authorization funds, the engine validation's PASS when the plan requires one -- with the
    unit's (`single_operator_budget.train_driver.ready_and_wait`). One unit per arm in a pair session."""
    if not a.barrier_dir:
        return None
    from shared.pod.parallel_units import Barrier, StartBarrier
    parties = [x for x in str(a.barrier_parties or "").split(",") if x]
    if arm not in parties or a.barrier_timeout_s is None or not a.attempt:
        raise DriverError(f"the start barrier names parties {parties}, timeout {a.barrier_timeout_s} and attempt "
                          f"{a.attempt}; this arm is {arm}")
    if len(units) != 1:
        raise DriverError(f"a unit trained beside others is one unit per arm; this plan runs {len(units)}")

    def facts() -> dict:
        ev = record.get("engine_validation")
        need = bool((record.get("plan_engine_validation") or {}).get("required"))
        return {"authorization": {"ok": bool(record.get("authorization")), "id": record.get("authorization")},
                "authorized_plan": {"ok": (record.get("authorized_plan") or {}).get("problems") == [],
                                    "plan_sha256": record.get("plan_sha256")},
                "engine_validation": {"ok": (not need) or (isinstance(ev, dict) and ev.get("status") == "PASS"),
                                      "required": need, "status": ev.get("status") if isinstance(ev, dict) else None}}
    b = Barrier(Path(a.barrier_dir), parties, attempt=a.attempt)
    kw = {"gpu_check": gpu_check} if gpu_check is not None else {}
    return StartBarrier(b, arm, timeout_s=float(a.barrier_timeout_s), facts=facts, gpu=a.barrier_gpu, root=a.out, **kw)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--authorization", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--unit-deadline-hours", type=float, required=True)
    ap.add_argument("--vllm-python", default="/opt/vllm/bin/python")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--attempt", default=None)
    ap.add_argument("--prefix-root", default=None)
    ap.add_argument("--units", default=None)
    ap.add_argument("--session-deadline-utc", default=None)
    #: a unit trained beside others on one pod (`pair_driver`): its start barrier (`shared.pod.parallel_units`)
    ap.add_argument("--barrier-dir", default=None)
    ap.add_argument("--barrier-parties", default=None)
    ap.add_argument("--barrier-timeout-s", type=float, default=None)
    ap.add_argument("--barrier-gpu", default=None, help="the GPU the pair driver bound this arm to")
    #: the relay allowance of a single-arm session that is given one (the pair driver writes the pair's own ledger)
    ap.add_argument("--relay-capacity-bytes", type=int, default=None)
    ap.add_argument("--final-room-wait-seconds", type=float, default=None,
                    help="an execution term: how long the final waits for relay room (the plan's durability, else one "
                         "hour); a session beside others sharing one allocator slot waits as long as a swap may hold it")
    ap.add_argument("--relay-object-allowance-bytes", type=int, default=0)
    a = ap.parse_args(argv)
    from stages.teacher_parent_initialization import train_driver as TD
    out, status = Path(a.out), Path(a.status)
    out.mkdir(parents=True, exist_ok=True)
    attempt = a.attempt or time.strftime("a%Y%m%d_%H%M%S", time.gmtime())
    record = {"schema": SCHEMA, "started_utc": TD.utc(), "attempt": attempt, "units": {}}
    mem = None                                   #: the container's memory monitor, once the contract is read

    def mark(m: str) -> None:
        with status.open("a") as fh:
            fh.write(f"{TD.utc()} MARKER:{m}\n")
        print(f"MARKER:{m}", flush=True)
        if mem is not None:                      #: a reading at every marker; never raises
            mem.observe(marker=m, phase=memory_phase(m))

    def save() -> None:
        TD.write_json(out / "units.json", record)
        TD.write_json(out / "report.json", record)

    ok = True
    try:
        from shared import study_engineering as SE
        from shared.pod.teacher_cache import local_snapshot
        from shared.rollout.vllm_plugin_path import vllm_plugin_pythonpath
        from stages.single_operator_budget import completion as CP
        from stages.single_operator_budget import train_driver as SD
        from stages.teacher_modes import training_plan as TP
        from stages.teacher_parent_initialization import relay as R
        plan_path = Path(a.plan) if Path(a.plan).is_absolute() else REPO / a.plan
        plan = TD.read_json(plan_path)
        arm = plan["arm"]
        DC.bind_plan(plan)                       #: SOB1's chain reads the design THIS plan was derived under
        if DC.is_recurrent(arm):
            #: every runner process the evaluation starts reads the recurrent model through the plugin; a stock Qwen3
            #: arm's runners keep SOB1's environment exactly (no plugin imported into vLLM's processes)
            os.environ["PYTHONPATH"] = vllm_plugin_pythonpath(REPO, os.environ.get("PYTHONPATH"))
        record["vllm_plugin_on_pythonpath"] = DC.is_recurrent(arm)
        #: the kind is the authorization's own (a later seed's or a later study's kind trains the same arm), never a
        #: default, and it picks the study that reads the artifact
        L, kind, auth = read_authorization(a.authorization, arm)
        want, got = L.VARIANT.design_for(kind, arm), (plan.get("training_design") or {}).get("path")
        if want != got:
            own = "the arm's own design"
            raise DriverError(f"{kind} trains under {want or own}, the plan loaded names {got or own}")
        record["authorization"] = SE.require_on_pod(auth, L.STUDY, SE.identity_hash(L.STUDY, REPO), str(REPO),
                                                    kind=kind).get("authorization_id")
        if a.resume:
            record["resumed_from"] = TD.take_over(Path(a.resume), out)
            bad = resume_manifest_problems(out, arm, plan_path)
            record["resume_manifest"] = {"problems": bad}
            if bad:
                raise DriverError(f"the resume archive is not this arm's evidence: {bad}")
        bad = SD.authorized_plan_problems(getattr(auth, "stage_conditions", None) or {}, plan, plan_path, kind)
        record["authorized_plan"] = {"problems": bad, "plan": str(plan_path), "arm": arm}
        if bad:
            raise DriverError(f"the authorization does not fund the plan this driver loaded: {bad}")
        dur = TD.durability(plan)
        if a.final_room_wait_seconds is not None:
            dur = {**dur, "final_room_wait_s": float(a.final_room_wait_seconds)}
        prefix_root = a.prefix_root or plan["relay_prefix_root"]
        record.update(plan=str(plan_path), plan_sha256=R.sha256_file(plan_path), arm=arm, prefix_root=prefix_root,
                      durability=dur, recurrent=DC.is_recurrent(arm))
        us = [next(u for u in plan["units"] if u["unit"] == n) for n in plan["unit_order"]]
        if any(u["arm"] != arm for u in us):
            raise DriverError(f"{plan_path}: a unit of another arm than {arm}")
        if a.units:
            want = [x for x in a.units.split(",") if x]
            us = [u for u in us if u["unit"] in want]
        t = us[0]["config"]["teacher"]
        snap = Path(local_snapshot(t["model_id"], t["revision"]))
        record["tokenizer"] = TP.stage_tokenizers(snap)
        mem, record["container_memory"] = start_memory_record(out, attempt)
        save()
        mark("CONTRACT_OK")
        record["plan_engine_validation"] = {"required": bool((plan.get("engine_validation") or {}).get("required"))}
        if (plan.get("engine_validation") or {}).get("required"):
            record["engine_validation"] = engine_validation(us[0], plan, out, dur, a.vllm_python, mark)
            save()
        from shared.pod.parallel_units import LOCK_ENV as PU_LOCK_ENV, RelayLedger, ledger_from_env, relay_lock
        if a.relay_capacity_bytes is not None and not os.environ.get(PU_LEDGER_ENV):
            led = Path(a.barrier_dir or out.parent) / f"relay_ledger_{attempt}.json"
            #: the pod-wide relay lock beside its ledger: every admission, and every capacity change a dev-box
            #: allocator makes on this pod (`shared.pod.relay_allocator.ctl_set`), happen under it
            os.environ.setdefault(PU_LOCK_ENV, str(led) + ".lock")
            with relay_lock():
                RelayLedger.create(led, capacity_bytes=int(a.relay_capacity_bytes), roots=[out], register=True,
                                   object_allowance_bytes=int(a.relay_object_allowance_bytes or 0),
                                   basis="the relay room the launch verified for this session (its need less the margin)")
            os.environ[PU_LEDGER_ENV] = str(led)
        elif ledger_from_env() is not None:
            with relay_lock():                   #: this arm's baseline, after its takeover (`RelayLedger.register`)
                record["relay_baseline"] = ledger_from_env().register(out)
        record["relay_ledger"] = os.environ.get(PU_LEDGER_ENV)
        record["relay_lock"] = os.environ.get(PU_LOCK_ENV)
        #: an artifact that binds an attempt's terms (`depth_merge.attempt_budget`): the trainer starts only if the
        #: remaining training fits the window this session really has left
        sc = getattr(auth, "stage_conditions", None) or {}
        gate = start_gate(sc, arm)
        record["attempt_terms_bound"] = gate is not None
        if kind in L.VARIANT.pair_kinds:
            #: a pair kind's grant gives an attempt rule: its trainer never starts without the attempt's terms, and an
            #: arm alone only resumes an arm the pair released (`session.single_arm_problems`, here on the evidence)
            if gate is None:
                raise DriverError(f"{kind}: the artifact binds no attempt terms; nothing is trained")
            if not a.barrier_dir:
                from stages.depth_merge import session as SS
                rel = SS.pair_release_of(out)
                record["pair_release"] = rel
                if not (rel or {}).get("released"):
                    raise DriverError(f"{arm} alone: the evidence shows no earlier release by the pair; a first "
                                      "attempt trains the pair's arms together")
        barrier = start_barrier(a, arm, record, us)
        record["start_barrier"] = None if barrier is None else {"dir": a.barrier_dir, "parties": a.barrier_parties,
                                                                 "gpu": a.barrier_gpu, "attempt": a.attempt}
        for u in us:
            SD.run_unit(u, out=out, record=record, dur=dur, prefix_root=prefix_root, snap=snap, a=a, attempt=attempt,
                        mark=mark, save=save, plan=plan, stage_init=stage_init, start_gate=gate, barrier=barrier,
                        final_check=final_config_problems)
        record["completion"] = CP.session(out, arm, write_records=True, plan=plan)
        save()
        if not a.units and not record["completion"]["complete"]:
            raise DriverError(f"{arm}'s session is not complete on its files: {record['completion']['n_complete']} of "
                              f"{record['completion']['n_sets']} sets, finals {record['completion']['finals']}")
        mark("SESSION_COMPLETE")
    except BaseException as exc:  # noqa: BLE001
        ok = False
        record["error"] = {"error": repr(exc)[:2000], "traceback": traceback.format_exc()[-6000:]}
    record.update(finished_utc=TD.utc(), terminal="ALL_DONE" if ok else "RUN_FAILED")
    if mem is not None:                          #: the observer closed in the terminal path, before its marker (P12.3)
        record["container_memory"] = stop_memory_record(mem, record["terminal"])
    save()
    mark("ALL_DONE" if ok else "RUN_FAILED")
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
