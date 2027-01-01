#!/usr/bin/env python3
"""One DMR1 arm's two training units, derived from SOB1's committed depth plan ($0, dev box).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_merge/plan.py \\
        --arm depth_merge --init-record <its committed init_record.json> --write
    ... plan.py --arm depth_loop_kept --init-record logs/stages/stage-1/depth_recurrence/inits/KEPT/init_record.json --write
    ... plan.py --arm <arm> --check          # the committed plan is what a fresh derivation writes

Each unit is SOB1's depth unit of the same seed (``logs/stages/stage-1/single_operator_budget/plans/
training_plan_depth_only.json``, its sha256 pinned by the variant-1 design) with exactly the variant's
``training.changed_fields`` replaced; every other field is compared and must be equal, so the recipe is SOB1's depth
recipe by construction (the pack and its proportions, random order, sequential packing with truncation, 8,192 tokens,
causal attention, micro-batch 1 x 2 accumulation steps, 9,701 steps, the online KD teacher, CE / KD, AdamW and its
schedule, seeds, save points).

* **depth_merge** (variant 1): the unit and arm names, the run name, the student path, the output directory and
  ``lineage.initialization`` (the alpha-merged init's weights and its committed init record).
* **depth_loop_kept / depth_loop_split** (variant 2, revised 2026-11-29): the same -- ``config.stage`` stays SOB1's
  ``stage3_recovery`` -- plus ``config.state_probe`` (the design's eval-only diagnostic, alike for both), for the
  arm's own seeds (``arms.<arm>.seeds``: 20260726). Their initialization is the recurrent init record over the base
  the design FIXES for the arm (`depth_recurrence.schedule`: KEPT = SOB1's 16 blocks, SPLIT = v1-new's 18): the
  base's weights byte for byte and the base's recurrent config, whose exact text the plan carries
  (``initialization.recurrent_config``) so the pod writes it over the base's config and checks its sha256; an arm of
  another structure carries its own checkpoint sizes (``bytes``). The two plans differ in the initialization, the
  structure (``initialization.execution``, ``bytes``) and the arm's names only (tested). Each binds its own engine
  validation (``engine_validation``) and its variant's execution settings (``execution``, `execution_file`).
  depth_loop_hidden (variant 3) has no base this round and is refused. The superseded depth_loop_merged is no arm;
  its committed plan stays as written.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_merge import common as DC  # noqa: E402

SCHEMA = "aadistill.dmr1.training_plan/v1"
#: execution-only options per arm (the trainer's environment after a measured out-of-memory error, within the
#: design's ``training.memory.on_oom``): carried into the arm's plan (`execution_of`), so the session's authorization
#: binds them, and applied to the trainer process only (`single_operator_budget.train_driver.trainer_env`). Never in
#: a unit's config or its hash; an arm without an entry gets no ``execution`` key, its plan as before.
EXECUTION = REPO / "configs/stages/stage-1/depth_merge/execution.json"
#: variant 2's own (its arms' settings adopted before the first step, maintainer 2026-11-29): a file of its own, so
#: variant 1 / v1-new's committed plans keep binding the bytes they were authorized under
EXECUTION_RECURRENT = REPO / "configs/stages/stage-1/depth_recurrence/execution.json"
#: an arm's own execution file, when a later measured out-of-memory error moved it past its variant's entry (the
#: variant's file stays as the completed plans that bind it by sha256 derived it): V2-M from its attempt 2 on
MOI_R2_EXECUTION = REPO / "configs/stages/stage-1/multi_operator_initialization/round2/execution.json"
MOI_R3_EXECUTION = REPO / "configs/stages/stage-1/multi_operator_initialization/round3/execution.json"
EXECUTION_BY_ARM = {"depth_loop_split": REPO / "configs/stages/stage-1/depth_recurrence/execution_depth_loop_split.json",
                    "depth_loop_real_mse": REPO / "configs/stages/stage-1/depth_recurrence/execution_v3_mse.json",
                    "depth_loop_rfl_mse": REPO / "configs/stages/stage-1/depth_recurrence/execution_v3_mse_fl.json",
                    "depth_loop_ufl_mse": REPO / "configs/stages/stage-1/depth_recurrence/execution_v3_mse_fl.json",
                    "depth_loop_ufl_merge_mse": REPO / "configs/stages/stage-1/depth_recurrence/execution_ufl_merge.json",
                    "depth_loop_rfl_next_mse": REPO / "configs/stages/stage-1/depth_recurrence/execution_fl_next.json",
                    "depth_loop_ufl_next_mse": REPO / "configs/stages/stage-1/depth_recurrence/execution_fl_next.json",
                    #: FAA (maintainer brief 2026-12-23, item 7): both arms alike, the allocator's expandable segments
                    "faa_ffn3200_q24": REPO / "configs/stages/stage-1/ffn_attention_allocation/execution.json",
                    "faa_ffn4480_q8": REPO / "configs/stages/stage-1/ffn_attention_allocation/execution.json",
                    #: MOS (maintainer brief 2026-12-26): Q24's own setting, unchanged
                    "mos_q24": REPO / "configs/stages/stage-1/module_output_supervision/execution.json",
                    #: MOI (maintainer brief 2026-12-27): the hybrid's own file, Q24's setting
                    "moi_ffn4864_q24_u28": REPO / "configs/stages/stage-1/multi_operator_initialization/execution.json",
                    #: MOI round 2 (maintainer briefs 2026-12-30): the three candidates alike, the same setting
                    "moi_r2_ffn1920_q24": MOI_R2_EXECUTION, "moi_r2_ffn2560_q16": MOI_R2_EXECUTION,
                    "moi_r2_ffn3200_q24_u28": MOI_R2_EXECUTION,
                    #: MOI round 3 (maintainer brief 2027-01-01): round 2's setting, its own file
                    "moi_r3_ffn896_q24": MOI_R3_EXECUTION, "moi_r3_ffn1568_q16": MOI_R3_EXECUTION,
                    "moi_r3_ffn1920_q24_u28": MOI_R3_EXECUTION}
#: the unit-config fields an execution entry may set (`loss`), each a protocol-neutral step of the design's
#: training.memory.on_oom, recorded as a deviation in the unit's config and its hash
EXECUTION_LOSS_KEYS = ("kd_chunk",)
UNITS_DIR = "units"


class PlanError(RuntimeError):
    pass


def sha256_file(p: Path) -> str:
    from stages.teacher_parent_initialization.relay import sha256_file as _s
    return _s(p)


def out_path(arm: str, design: str | Path | None = None) -> Path:
    """The arm's committed training plan; under a registered extra design (`common.EXTRA_DESIGNS`), the plan that
    design names (``training.plan``)."""
    if design is None:
        return DC.files_of(arm)[1] / "plans" / f"training_plan_{arm}.json"
    return REPO / DC.design_of(arm, design)["training"]["plan"]


def unit_name(arm: str, seed: int) -> str:
    return f"{arm}-s{int(seed)}"


def arm_hidden_state(d: dict, arm: str) -> dict | None:
    """The hidden-state term an arm's OWN design registers for it (``arms.<arm>.hidden_state.config``; V3-MSE-R,
    2026-12-11), else None. depth_loop_hidden's (variant 3 as first written) stays the design's ``hidden_state``."""
    hs = (d["arms"].get(arm) or {}).get("hidden_state")
    return hs.get("config") if isinstance(hs, dict) else None


def allowed_fields(d: dict, arm: str) -> set[str]:
    f = {x.removeprefix("config.") for x in d["training"]["changed_fields"] if x.startswith("config.")}
    if arm != "depth_loop_hidden" and arm_hidden_state(d, arm) is None:
        f.discard("loss.hidden_state")
    if not DC.is_recurrent(arm):
        f.discard("state_probe")
    if arm_hidden_state(d, arm) is None:
        f.discard("gradient_monitor")
    return f


def seeds_of(d: dict, arm: str) -> list[int]:
    """The arm's own seeds (``arms.<arm>.seeds``), else the design's training seeds."""
    return [int(s) for s in ((d["arms"].get(arm) or {}).get("seeds") or d["training"]["seeds"])]


def engine_validation(d: dict, arm: str) -> dict | None:
    """The design's engine validation as each loop arm's plan binds it (None for a stock arm). An arm RUNS it in its
    own session (``mode: run``; its PASS may be adopted at its own record path) unless an EARLIER loop arm of the
    unit order executes the SAME schedule -- the same recurrent config, so the same layer_to_block and the same
    unrolled control: then it REUSES that arm's adopted record (``mode: reuse``) and may train only when the record
    stands for ITS plan (`engine_check.record_problems`: the same schedule, control, inputs, gate and implementation,
    re-derived; on a pod, the same environment). A schedule of other blocks is never covered by another arm's PASS."""
    from stages.depth_recurrence import engine_check as EC
    from stages.depth_recurrence import schedule as SCH
    ev = d.get("engine_validation")
    if not ev or not DC.is_recurrent(arm):
        return None
    def ident(a: str) -> str:
        #: the control is the recurrent model's unrolled stock equivalent, so the recurrent config decides both; an arm
        #: whose design holds its own recurrent config (multi_operator_initialization) names it there
        ex = (d["arms"].get(a) or {}).get("execution")
        own = ex.get("recurrent_config") if isinstance(ex, dict) else None   #: other designs describe it in words
        if own:
            return own["path"]
        return d["schedules"][SCH.SCHEDULE_OF[SCH.base_of(a, d)]]["config"]["path"]
    common = {"required": True, "script": ev["script"], "gate": ev["gate"], "inputs": ev["inputs"],
              "control": ("unrolled: the same weights as a stock Qwen3 of the plan's logical layers, block "
                          "layer_to_block[p]'s copy at layer p (engine_check.unrolled_dir / unrolled_config_text)")}
    order = d["training"]["unit_order"]["arms"]
    earlier = [a for a in order[:order.index(arm)] if ident(a) == ident(arm)] if arm in order else []
    if earlier:
        return {**common, "record": EC.record_path(earlier[0]), "mode": "reuse", "from_arm": earlier[0]}
    return {**common, "record": EC.record_path(arm), "mode": "run"}


def outside(diff: list[str], allowed: set[str]) -> list[str]:
    return [x for x in diff if not any(x == f or x.startswith(f + ".") for f in allowed)]


def source_plan(root: Path = REPO, d: dict | None = None) -> dict:
    """The committed plan whose units an arm's units copy: the one an arm's design names itself
    (``training.source_plan``: path and sha256; ffn_attention_allocation, from SOB1's FFN + attention plan), else
    SOB1's committed depth plan the variant-1 design pins. Refused unless its bytes are the pinned ones."""
    b = ((d or {}).get("training") or {}).get("source_plan") or DC.design()["baseline"]["training_plan"]
    p = root / b["path"]
    if sha256_file(p) != b["sha256"]:
        raise PlanError(f"{p} is not the source plan the design pins ({b['sha256'][:12]})")
    return json.loads(p.read_text())


def reuse_problems(arm: str, init_record: Path, root: Path = REPO) -> list[str]:
    """Why ``arm`` must not train from ``init_record`` because an existing condition's completed training and
    evaluation ARE its result (empty when it trains). The one decision every entry asks -- this derivation, and the
    issue and the launch through `session.kind_conditions` -- for an arm whose experiment registers a reuse rule
    (depth_end_residual_selection: `reuse.decision`). Any other arm: empty."""
    if not DC.is_end_residual_selection(arm):
        return []
    from stages.depth_end_residual_selection import reuse as RU
    d = RU.decision(Path(init_record), root)
    return [] if d["train"] else [f"{arm}: {d['why']} (reuse.decision); no training plan, no training session"
                                  + (f": {d['refused'][:3]}" if d.get("refused") else "")]


def init_problems(arm: str, rec: dict, rec_path: str, root: Path = REPO) -> list[str]:
    """Why ``rec`` is not a legal training-pre initialization of ``arm`` (empty when it is)."""
    if rec.get("status") != "COMPLETE":
        return [f"{rec_path} is {rec.get('status')!r}, not COMPLETE"]
    if DC.is_margin_selection(arm):
        from stages.depth_margin_selection import inits as DMSI
        return [f"{rec_path}: {b}" for b in DMSI.record_problems(arm, rec)]
    if DC.is_residual_selection(arm):
        from stages.depth_residual_selection import inits as DRSI
        return [f"{rec_path}: {b}" for b in DRSI.record_problems(arm, rec)]
    if DC.is_end_residual_selection(arm):
        from stages.depth_end_residual_selection import inits as DERSI
        bad = [f"{rec_path}: {b}" for b in DERSI.record_problems(arm, rec)]
        return bad or reuse_problems(arm, Path(root) / rec_path, root)
    if DC.is_ffn_attention_allocation(arm):
        from stages.ffn_attention_allocation import inits as FAAI
        return [f"{rec_path}: {b}" for b in FAAI.record_problems(arm, rec, root)]
    if DC.is_module_output_supervision(arm):
        from stages.module_output_supervision import plans as MOSP
        return [f"{rec_path}: {b}" for b in MOSP.init_problems(rec, rec_path, root)]
    if DC.is_multi_operator(arm):
        from stages.multi_operator_initialization import inits as MOII
        return [f"{rec_path}: {b}" for b in MOII.record_problems(arm, rec, root)]
    if not DC.is_recurrent(arm):
        import tempfile
        from stages.depth_merge import build_driver as BD
        bad = [] if rec.get("arm") == arm else [f"{rec_path} is {rec.get('arm')!r}'s init record, not {arm}'s"]
        if not all((v or {}).get("verified") for v in (rec.get("relay") or {}).values()) or not rec.get("relay"):
            bad.append(f"{rec_path}: the initialization's relay copies are not all verified")
        with BD.bound(arm), tempfile.TemporaryDirectory() as tmp:     #: this tree's identity of the arm's build ($0)
            bad += [f"{rec_path}: {b}" for b in BD.product_problems(rec, BD.current_identity(Path(tmp)))
                    if b not in bad]
        return bad
    from stages.depth_recurrence import schedule as SCH
    return SCH.init_record_problems(rec, arm=arm, root=root)


EXECUTION_KEYS = ("layer_to_block", "root_layer_of_layer", "n_logical_layers", "n_parameter_blocks")


def recurrent_binding(d: dict, arm: str, rec: dict | None, root: Path = REPO) -> tuple[dict, dict]:
    """A recurrent arm's config reference (path, sha256) and execution: its init record's; for an arm whose design
    holds its own recurrent config (multi_operator_initialization), the design's -- and the init record, once it
    exists, must bind exactly that config and that execution (an expected plan has none yet)."""
    if not DC.is_multi_operator(arm):
        return rec["execution"]["config"], {k: rec["execution"][k] for k in EXECUTION_KEYS}
    from stages.multi_operator_initialization import inits as MOII
    ref, ex = MOII.design_execution(d, arm, root)
    if rec is not None:
        got = rec.get("execution") or {}
        if got.get("config") != ref or {k: got.get(k) for k in EXECUTION_KEYS} != ex:
            raise PlanError(f"{arm}: the init record's recurrent config / execution is not the design's")
    return ref, ex


def run_config_binding(d: dict, arm: str, root: Path = REPO) -> dict | None:
    """A stock arm's run config: the config its design binds as the one the unit is LOADED with for training,
    resumption and evaluation (``arms.<arm>.stock_config``: path, sha256), its text checked by sha256; None for an arm
    whose design binds none (its init's own config.json is then the run config, as before). The init's saved
    config.json may differ from it (a saved child's fields): the pod writes this text over it (`train_driver.
    stage_init`), exactly as a recurrent arm's config, so no loader's implicit correction decides what runs."""
    ref = (d["arms"].get(arm) or {}).get("stock_config")
    if not isinstance(ref, dict):
        return None
    p = Path(root) / ref["path"]
    if not p.is_file() or sha256_file(p) != ref["sha256"]:
        raise PlanError(f"{arm}: {ref.get('path')} is not the stock config the design binds")
    return {"path": ref["path"], "sha256": ref["sha256"], "text": p.read_text(),
            "role": "the config the unit is loaded with (training, resumption, evaluation), written over the init's "
                    "saved config.json on the pod"}


def arm_module_output(d: dict, arm: str, root: Path = REPO, *, expected: bool = False) -> tuple[dict, dict] | None:
    """The module-output term an arm's OWN design registers for it (``arms.<arm>.module_output.config``; MOS,
    2026-12-26) with its coefficient, and the coefficient's binding for the plan; None for an arm without one. The
    coefficient is the frozen record's (``training.coefficient.record``: its weight, bound by sha256); while no record
    exists only an ``expected`` plan derives, its weight null (the trainer refuses a null weight)."""
    mo = (d["arms"].get(arm) or {}).get("module_output")
    if not isinstance(mo, dict):
        return None
    cfg = copy.deepcopy(mo["config"])
    rec_rel = d["training"]["coefficient"]["record"]
    p = Path(root) / rec_rel
    if not p.is_file():
        if not expected:
            raise PlanError(f"{arm}: the coefficient is not frozen ({rec_rel} does not exist): only an expected plan "
                            "derives")
        cfg["weight"] = None
        return cfg, {"record": rec_rel, "sha256": None, "weight": None, "status": "NOT FROZEN"}
    rec = json.loads(p.read_text())
    w = rec.get("weight")
    if rec.get("status") != "FROZEN" or not isinstance(w, (int, float)) or isinstance(w, bool) or not w > 0:
        raise PlanError(f"{rec_rel} is not a frozen positive coefficient: {rec.get('status')!r}, {w!r}")
    if expected:
        raise PlanError(f"{arm}: the coefficient is frozen ({rec_rel}): derive the formal plan, not an expected one")
    if d.get("study_id") == "MOI":
        #: a multi_operator_initialization design (the hybrid's own coefficient, or MOS's frozen one for the second
        #: seed under the compatible implementation): that study's own standing check
        from stages.multi_operator_initialization import coefficients as MOIC
        bad = MOIC.problems(d, arm, root)
        if bad:
            raise PlanError(f"{arm}: the frozen coefficient does not stand for this design: {bad}")
    elif DC.is_module_output_supervision(arm):
        #: the frozen record must still stand on a valid diagnostic (its analysis re-derived and verified now)
        from stages.module_output_supervision import diagnostic as MOSG
        bad = MOSG.coefficient_problems(root)
        if bad:
            raise PlanError(f"{arm}: the frozen coefficient does not stand: {bad}")
    cfg["weight"] = float(w)
    return cfg, {"record": rec_rel, "sha256": sha256_file(p), "weight": float(w), "status": "FROZEN"}


def execution_file(arm: str) -> Path:
    if arm in EXECUTION_BY_ARM:
        return EXECUTION_BY_ARM[arm]
    return EXECUTION_RECURRENT if DC.is_recurrent(arm) else EXECUTION


def execution_of(arm: str) -> dict | None:
    """``arm``'s entry of its variant's execution file (`execution_file`) as the plan carries it (None without one),
    its keys checked against the trainer environment the driver accepts."""
    from stages.single_operator_budget.train_driver import TRAINER_ENV_KEYS
    src = execution_file(arm)
    if not src.is_file():
        return None
    ent = (json.loads(src.read_text()).get("arms") or {}).get(arm)
    if not ent:
        return None
    env = ent.get("trainer_env") or {}
    bad = sorted(set(env) - set(TRAINER_ENV_KEYS))
    if not env or bad:
        raise PlanError(f"{src.relative_to(REPO)} :: {arm}: trainer_env {sorted(env)} (allowed "
                        f"{list(TRAINER_ENV_KEYS)})")
    loss = ent.get("loss") or {}
    if set(loss) - set(EXECUTION_LOSS_KEYS) or any(not isinstance(v, int) or v < 1 for v in loss.values()):
        raise PlanError(f"{src.relative_to(REPO)} :: {arm}: loss {loss} (allowed: positive ints for "
                        f"{list(EXECUTION_LOSS_KEYS)})")
    return {"source": {"path": str(src.relative_to(REPO)), "sha256": sha256_file(src)},
            "trainer_env": {k: str(v) for k, v in env.items()}, **({"loss": dict(loss)} if loss else {}),
            "deviation": ent["deviation"], "evidence": ent["evidence"]}


def derive(arm: str, init_record: Path | None, root: Path = REPO, design: str | Path | None = None, *,
           expected: bool = False) -> dict:
    """The arm's training plan from its committed init record; with ``design`` (a registered extra design of the arm,
    e.g. a later decision's second seed) under THAT design's seeds and storage, the plan naming it
    (``training_design``: path and sha256) -- every other rule unchanged.

    ``expected``: the plan BEFORE its initialization exists (ffn_attention_allocation, whose inits are built on a pod
    that is not yet authorized): every field derived as for the formal plan, except the initialization's identity --
    its weights' sha256, its record's sha256, its artifact digest and its relay copy -- which are null, never a
    placeholder; ``init_record`` is the path the built record will be adopted at. Marked ``status: EXPECTED``: no
    issue, launch or driver accepts it (the formal plan is derived from the adopted record, and must differ from this
    one in those fields alone)."""
    from shared.training.initialization_provenance import read as read_provenance
    from stages.single_operator_budget import common as SC
    from stages.teacher_parent_initialization.plan import differences
    before = DC.bind_for(arm, design)
    try:
        dpath = DC.design_path(arm, design)
        d = DC.design_of(arm, design)
        if arm not in d["arms"]:
            raise PlanError(f"{arm!r} is not an arm of {dpath.name}")
        src = source_plan(root, d)
        rel = str(Path(init_record).resolve().relative_to(Path(root).resolve())) if init_record is not None else None
        if expected and DC.is_ffn_attention_allocation(arm):
            from stages.ffn_attention_allocation import inits as FAAI
            rel = rel or FAAI.adopted_path(arm)
            rec, rec_sha, sha = None, None, None
        elif expected and DC.is_multi_operator(arm):
            from stages.multi_operator_initialization import inits as MOII
            rel = rel or MOII.adopted_path(arm)
            rec, rec_sha, sha = None, None, None
        elif expected and not DC.is_module_output_supervision(arm):
            raise PlanError(f"{arm}: an expected plan is ffn_attention_allocation's (no init yet), "
                            "module_output_supervision's (no frozen coefficient yet) or multi_operator_initialization's "
                            "(neither yet) alone")
        else:
            rec_sha = sha256_file(root / rel)
            rec = json.loads((root / rel).read_text())
            bad = init_problems(arm, rec, rel, root)
            if bad:
                raise PlanError("; ".join(bad))
            sha = rec["checkpoint"]["files_sha256"]["model.safetensors"]
            prov = read_provenance(root / rel, rec_sha, sha)
            if (prov["root_teacher_id"], prov["root_teacher_sha256"]) != (d["teacher"]["root_teacher_id"],
                                                                          d["teacher"]["root_teacher_sha256"]):
                raise PlanError("the init record names another root teacher")
        allowed = allowed_fields(d, arm)
        module = arm_module_output(d, arm, root, expected=expected)
        pod = d["storage"]["pod_root"]
        seeds = seeds_of(d, arm)
        units, checks = [], {}
        for u in sorted((x for x in src["units"] if int(x["seed"]) in seeds),
                        key=lambda x: src["seed_order"].index(x["seed"])):
            a = copy.deepcopy(u)
            name = unit_name(arm, u["seed"])
            a["unit"], a["arm"] = name, arm
            c = a["config"]
            c["run_name"] = f"{d['training'].get('run_name_prefix', 'dmr1_')}{name}"
            c["student_path"] = f"{pod}/init/{arm}"
            c["out_dir"] = f"{pod}/{UNITS_DIR}/{name}/train"
            c["lineage"]["initialization"] = {
                "root_teacher": {"model_id": d["teacher"]["model"], "revision": d["teacher"]["revision"]},
                "model_safetensors_sha256": sha, "provenance": {"record": rel, "record_sha256": rec_sha}}
            a["initialization"] = {"artifact_digest": None if rec is None else rec["checkpoint"]["artifact_digest"],
                                   "relay": None if rec is None else rec["relay"]["init"], "init_record": rel}
            reg = (d["arms"].get(arm) or {}).get("checkpoint_bytes")
            if reg:                                  #: an arm of another structure: its own sizes (deadline, relay)
                a["bytes"] = {"save_point": int(reg["save_point"]), "final": int(reg["final_fp32"]),
                              "init": int(reg["init_bf16"])}
            if DC.is_recurrent(arm):
                c["stage"] = d["training_execution_stage"]
                ref, ex = recurrent_binding(d, arm, rec, root)
                cfg_p = root / ref["path"]
                text = cfg_p.read_text()
                if sha256_file(cfg_p) != ref["sha256"]:
                    raise PlanError(f"{cfg_p} is not the recurrent config the init record binds")
                a["initialization"]["recurrent_config"] = {"path": ref["path"], "sha256": ref["sha256"],
                                                           "text": text}
                a["initialization"]["execution"] = ex
            else:
                run = run_config_binding(d, arm, root)
                if run is not None:                  #: a stock arm whose design binds the config it is LOADED with
                    a["initialization"]["run_config"] = run
            if arm == "depth_loop_hidden":
                c["loss"]["hidden_state"] = copy.deepcopy(d["hidden_state"]["config"])
            elif arm_hidden_state(d, arm) is not None:
                c["loss"]["hidden_state"] = copy.deepcopy(arm_hidden_state(d, arm))
            elif "hidden_state" in c["loss"]:
                raise PlanError(f"{name}: a hidden-state term in a unit that registers none")
            if module is not None:
                c["loss"]["module_output"] = copy.deepcopy(module[0])
            elif "module_output" in c["loss"]:
                raise PlanError(f"{name}: a module-output term in a unit that registers none")
            if "state_probe" in allowed:
                c["state_probe"] = copy.deepcopy(d["diagnostics"]["state_probe"]["config"])
            if "gradient_monitor" in allowed:
                #: read-only (`aadistill.training.train.Trainer.gradient_monitor`); in the config, so its checkpoint
                #: binds it
                c["gradient_monitor"] = copy.deepcopy(d["diagnostics"]["gradient_monitor"]["config"])
            ex_loss = (execution_of(arm) or {}).get("loss") or {}
            c["loss"].update(ex_loss)               #: an on_oom step's unit-config field (execution file, deviation)
            diff = differences(u["config"], c)
            out = outside(diff, allowed | {f"loss.{k}" for k in ex_loss})
            if out:
                raise PlanError(f"{name}: fields outside the declared changes differ from SOB1's depth unit: {out[:6]}")
            b = c["batch"]
            if (b["blocks_per_step"], b["micro_blocks"], b.get("context_strategy")) != (2, 1, "cross_context"):
                raise PlanError(f"{name}: batch {b}")
            if d["training"].get("source_plan"):
                checks[name] = {"differs_from_source_unit": diff, "source_unit": u["unit"], "outside_declared": out}
            else:
                checks[name] = {"differs_from_sob1_depth_unit": diff, "sob1_unit": u["unit"], "outside_declared": out}
            units.append(a)
        if [u["seed"] for u in units] != seeds:
            raise PlanError(f"seeds {[u['seed'] for u in units]}, not the design's {seeds} for {arm}")
        policy = d["training"].get("single_seed")
        if policy and len(seeds) != 1:          #: AGENTS.md 4.3: one seed per condition unless the design says so
            raise PlanError(f"{arm}: the design registers one seed per condition and names {seeds}")
        doc = {"schema": SCHEMA, "study_id": d["study_id"], "arm": arm,
               **({"status": "EXPECTED: derived before the initialization exists and before its coefficient is "
                             "measured; the initialization's identity fields and loss.module_output.weight are null "
                             "(the trainer refuses a null weight) and the formal plan is derived from the adopted init "
                             "record and the frozen coefficient record"}
                  if expected and DC.is_multi_operator(arm) else
                  {"status": "EXPECTED: derived before the initialization exists; its identity fields are null and "
                             "the formal plan is derived from the adopted init record"}
                  if expected and module is None else
                  {"status": "EXPECTED: derived before the coefficient is frozen; loss.module_output.weight is null "
                             "(the trainer refuses it) and the formal plan is derived from the frozen coefficient "
                             "record"} if expected else {}),
                "derived_from": {"path": d["training"]["derived_from"]["path"],
                                 "sha256": d["training"]["derived_from"]["sha256"]},
                "design_sha256": sha256_file(dpath),
                **({"training_design": {"path": str(dpath.resolve().relative_to(REPO.resolve())),
                                        "sha256": sha256_file(dpath)}} if design is not None else {}),
                "init_record": {"path": rel, "sha256": rec_sha,
                                "artifact_digest": None if rec is None else rec["checkpoint"]["artifact_digest"],
                                "model_safetensors_sha256": sha},
                "seed_order": src["seed_order"], "unit_order": [unit_name(arm, s) for s in seeds],
                "units_dir": UNITS_DIR, "pod_root": pod, "relay_prefix_root": d["storage"]["relay_prefix_root"],
                "durability": d["training"]["durability"], "evaluation_protocol": SC.protocol(),
                "checkpoint_policy": src["checkpoint_policy"], "units": units, "derivation_checks": checks,
                **({"seed_policy": policy} if policy else {}),
                **({"seed_decision": d["training"]["seed_decision"]} if d["training"].get("seed_decision") else {}),
                **({"engine_validation": engine_validation(d, arm)} if engine_validation(d, arm) else {}),
                **({"coefficient": module[1]} if module is not None else {}),
                **({"execution": execution_of(arm)} if execution_of(arm) else {}),
                "authorizes": "nothing"}
        if doc.get("engine_validation"):
            #: the formal evaluation's context each vLLM probe loads at (engine_check.engine_context)
            from stages.depth_recurrence import engine_check as EC
            doc["engine_validation"]["engine_context"] = EC.engine_context(doc)
        return doc
    finally:
        SC.restore(before)


def render(doc: dict) -> str:
    return json.dumps(doc, indent=1) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", required=True, choices=sorted(DC.ARMS))
    ap.add_argument("--init-record", default=None)
    ap.add_argument("--design", default=None, help="a registered extra training design of the arm "
                                                   "(common.EXTRA_DESIGNS); its plan is the one it names")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    out = out_path(a.arm, a.design)
    if a.check:
        cur = json.loads(out.read_text())
        same = out.read_text() == render(derive(a.arm, REPO / cur["init_record"]["path"], design=a.design))
        print("the training plan is the derivation's" if same else "REFUSED: the committed plan is not the derivation's")
        return 0 if same else 1
    if not a.init_record:
        ap.error("--write needs --init-record")
    doc = derive(a.arm, Path(a.init_record), design=a.design)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(doc))
    print(f"wrote {out.relative_to(REPO)}: {[u['unit'] for u in doc['units']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
