"""DMR1's sessions, shared by its two launchers (`depth_merge.launch`, variant 1; `depth_recurrence.launch`, variants 2
and 3): one `Variant` says which study, kinds, grants, designs and drivers; everything else is one implementation.

`shared.study_engineering` is the mechanism (grant, one-use artifacts, the runner's gates, closeout); SOB1's launcher
supplies the relay arithmetic this round reuses unchanged (`single_operator_budget.launch`: `rotation_need`,
`relay_state`, `reclaim_superseded`, `retain`, `chunks`), with SOB1's chain bound to the variant's design
(`depth_merge.common.bind_for`). Dollar amounts live in the proposals and grants, never here.

Gates read at $0 before the create, beyond the mechanism's:

* the authorization is in the session commit; the cap plus the teardown reserve fit;
* the artifact binds this tree's records (the designs, the recurrent config, a training arm's plan and its init
  record) and funds the arm this launch runs;
* a training session: its plan is the derivation (`depth_merge.plan`) and its initialization is on the relay with the
  recorded hashes; the relay accepts what the REMAINING rotation adds (`reclaim_superseded`, then `rotation_need`
  from `relay_state`, against the live headroom);
* a build session: the relay accepts what the chain still adds -- its products, less those a takeover holds there
  under this identity, and the training session after them (`build_need`);
* the dev box's filesystem under ``--scr`` holds the session's evidence bound.

Every closeout (the formal launch's after teardown and a manual ``closeout``) runs the variant's completion: a build
session's init record durable on the secured copy; a training session's finals (one per seed of its arm's design) and
their sets in both modes complete against them (`single_operator_budget.completion.session`) and every final at its
placement (`retain`, the arm's design's `storage.phase_2_finals.placement`).
"""
from __future__ import annotations

import dataclasses
import functools
import json
import os
import shlex
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from shared import study_engineering as SE  # noqa: E402
from stages.depth_merge import attempt_budget as AB  # noqa: E402
from stages.depth_merge import common as DC  # noqa: E402

GPU = "NVIDIA L40S"
GIB = 2 ** 30
#: the scripts a DMR1 session runs on the pod beyond src/aadistill (study identity): this round's, and the SOB1 /
#: TPI1 / RI / teacher-modes chain it binds
COMMON_SCRIPTS = (
    "scripts/stages/stage-1/depth_merge/__init__.py", "scripts/stages/stage-1/depth_merge/common.py",
    "scripts/stages/stage-1/depth_merge/merge.py", "scripts/stages/stage-1/depth_merge/split.py",
    "scripts/stages/stage-1/depth_merge/build_driver.py",
    "scripts/stages/stage-1/depth_merge/train_driver.py", "scripts/stages/stage-1/depth_merge/plan.py",
    "scripts/stages/stage-1/depth_merge/session.py", "scripts/stages/stage-1/depth_merge/launch.py",
    "scripts/stages/stage-1/depth_merge/attempt_budget.py",
    "scripts/stages/stage-1/depth_merge/analysis.py",
    "scripts/stages/stage-1/depth_recurrence/__init__.py", "scripts/stages/stage-1/depth_recurrence/schedule.py",
    "scripts/stages/stage-1/depth_recurrence/launch.py", "scripts/stages/stage-1/depth_recurrence/engine_check.py",
    "scripts/stages/stage-1/single_operator_budget/__init__.py", "scripts/stages/stage-1/single_operator_budget/common.py",
    "scripts/stages/stage-1/single_operator_budget/train_driver.py",
    "scripts/stages/stage-1/single_operator_budget/completion.py", "scripts/stages/stage-1/single_operator_budget/launch.py",
    "scripts/stages/stage-1/single_operator_budget/analysis.py",
    "scripts/stages/stage-1/teacher_parent_initialization/__init__.py",
    "scripts/stages/stage-1/teacher_parent_initialization/init_driver.py",
    "scripts/stages/stage-1/teacher_parent_initialization/train_driver.py",
    "scripts/stages/stage-1/teacher_parent_initialization/relay.py",
    "scripts/stages/stage-1/teacher_parent_initialization/plan.py",
    "scripts/stages/stage-1/teacher_parent_initialization/analysis.py",
    "scripts/stages/stage-1/teacher_parent_initialization/b_evidence.py",
    "scripts/stages/stage-1/reasoning_inheritance/analysis.py",
    "scripts/stages/stage-1/reasoning_inheritance/layer_merge.py",
    "scripts/stages/stage-1/reasoning_inheritance/layer_merge_analysis.py",
    "scripts/stages/stage-1/reasoning_inheritance/driver.py", "scripts/stages/stage-1/reasoning_inheritance/launch.py",
    "scripts/stages/stage-1/reasoning_inheritance/layer_merge_launch.py",
    "scripts/stages/stage-2/teacher_modes/a1_units.py", "scripts/stages/stage-2/teacher_modes/training_plan.py",
    "scripts/stages/stage-2/teacher_modes/packed_training_plan.py",
    "scripts/stages/stage-2/teacher_modes/packed_full_search.py", "scripts/stages/stage-2/teacher_modes/full_search.py",
    "scripts/stages/stage-0/calibration_volume/score_battery.py",
    "scripts/stages/stage-0/calibration_volume/run_battery.py",
    "scripts/shared/evaluation/uncapped_eval.py", "scripts/shared/evaluation/eval_set_scoring.py",
    "scripts/shared/training/train_stage3.py", "scripts/shared/training/initialization_provenance.py",
    "scripts/shared/rollout/vllm_plugin_path.py",
    "scripts/shared/rollout/vllm_plugin/aadistill_vllm_plugin-1.0.dist-info/entry_points.txt",
    "scripts/shared/study_engineering.py",
    #: several arms on one pod (2026-12-14): the pair session's driver, its barrier and the relay lock
    "scripts/stages/stage-1/depth_merge/pair_driver.py", "scripts/shared/pod/parallel_units.py",
    #: concurrent single-arm sessions (2026-12-31): the launcher's terms and the pod-side ledger control
    "scripts/stages/stage-1/depth_merge/concurrent_sessions.py", "scripts/shared/pod/relay_allocator.py",
    #: the training driver's record of the container's memory (2026-12-30)
    "scripts/shared/pod/container_memory.py")


@dataclass(frozen=True)
class CustomKind:
    """A session kind that runs its OWN driver outside DMR1's build / train chain (another study's measurement on
    the same mechanism): what its artifact binds, what it asks of the relay, its driver, and its completion."""
    arm: str                                       #: the experiment arm the kind serves (its build_kinds value)
    driver: str                                    #: repo-relative; called --run-id --out --work --status --device [--resume]
    description: str
    teacher: tuple[str, str]                       #: (model, revision) setup downloads
    conditions: Callable[[Path], dict]             #: root -> records the artifact binds by value (setup re-derives them)
    completion: Callable[[Path], dict]             #: the secured ``out`` -> {what: why unfinished}; empty = complete
    relay_need_bytes: int = 0                      #: what the session adds to the relay (0: evidence only)
    evidence_bound_gib: float = 0.5
    local_assets: tuple = ()
    disk_gb: int = 150
    driver_args: str = ""                          #: appended to the driver's command (e.g. which manifest it reads)
    #: the driver takes ``--session-deadline-utc`` (the billed window's end, as the training driver does) and keeps
    #: its own work inside it; off for every kind written before 2026-12-11, whose drivers take no such argument
    takes_deadline: bool = False
    #: the drawn host's admission before setup (`study_engineering.Launch.host_admission`); None admits every host
    host_admission: Callable | None = None


@dataclass(frozen=True)
class Variant:
    """One DMR1 study (a launcher's instance) -- or another study on the same mechanism (``custom`` kinds)."""
    key: str                                   #: the study key, DMR1-M / DMR1-R
    plan_id: str
    logs: Path                                 #: repo-relative
    session_kind: str                          #: setup's authorization branch
    build_kinds: dict = field(default_factory=dict)   #: kind -> the arm whose initialization it builds
    train_kinds: dict = field(default_factory=dict)   #: kind -> the arms it trains
    identity_files: tuple = ()
    kind_files: dict = field(default_factory=dict)    #: kind -> identity files only that kind's artifacts bind
    #: training kind -> the registered extra training design it trains under (`common.EXTRA_DESIGNS`, repo-relative):
    #: its plan is the one that design names; a kind without an entry trains under its arm's own design and plan. The
    #: value may be a mapping arm -> design (MOI, 2026-12-27: a pair whose arms train under different designs); an arm
    #: it does not name trains under its own design (`Variant.design_for`)
    kind_designs: dict = field(default_factory=dict)
    artifact_spec: str = ""
    label: str = ""
    #: kinds that run their own driver (`CustomKind`); each is also listed in ``build_kinds`` (no training arm)
    custom: dict = field(default_factory=dict)
    #: the grant file's prefix (``<prefix><kind>_grant.json``): DMR1's own kinds keep ``dmr1_``
    grant_prefix: str = "dmr1_"
    #: the study's own scripts beyond DMR1's (harness identity)
    scripts: tuple = ()
    #: the kind whose grant and proposal are the study's top level (default: the first kind); DMR1-R keeps its
    #: training kind there when a measurement kind is added before it (2026-12-11)
    primary_kind: str | None = None
    #: training kinds whose arms train TOGETHER, one GPU each, on one pod, released at once (`pair_driver`), when a
    #: session names no ``--arm`` (maintainer brief 2026-12-14); with ``--arm`` such a kind runs that arm alone, as
    #: any training kind does (a later attempt of an arm that is not done)
    pair_kinds: dict = field(default_factory=dict)
    #: pair kind -> its whole pod's Container Disk in GB when the kind registers one from its own measured need
    #: (AGENTS.md P8.5; FL-Next, 2026-12-18); a pair kind without an entry keeps 150 GB per arm, a single-arm session
    #: of any kind 150 GB
    pair_disk_gb: dict = field(default_factory=dict)
    #: kind -> callable(arm, request) giving the kind's pre-issue readiness ``{"ok", "problems", ...}`` for the
    #: attempt ``request`` describes (its cap, resume, grant, envelope and live position, as the issuer read them).
    #: ``issue`` refuses before writing any artifact unless it is ok, and records it beside the artifact
    #: (``readiness.json``). Added for FL-Next (maintainer briefs 2026-12-19): checks that no other gate stands in for
    issue_checks: dict = field(default_factory=dict)
    #: training kind -> `concurrent_sessions.ConcurrentKind`: its single-arm sessions may run AT THE SAME TIME on
    #: separate pods (one per arm, at most ``max_pods``), their relay room shared through one allocator (maintainer
    #: brief 2026-12-31, third: MOI round 2's three candidates); every other kind keeps one billing resource at a time
    concurrent: dict = field(default_factory=dict)

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(self.build_kinds) + tuple(self.train_kinds)

    def is_build(self, kind: str) -> bool:
        return kind in self.build_kinds

    def design_for(self, kind: str, arm: str | None) -> str | None:
        """The registered extra design ``arm`` trains under in ``kind`` (``kind_designs``: one design for every arm of
        the kind, or a mapping per arm), else None (the arm's own design)."""
        d = self.kind_designs.get(kind)
        return d.get(arm) if isinstance(d, dict) else d

    def grant_path(self, kind: str) -> Path:
        return self.logs / "budget/approvals" / f"{self.grant_prefix}{kind}_grant.json"  #: its experiment's budget/

    def proposal_path(self, kind: str) -> Path:
        return self.logs / "plans" / f"proposal_{kind}.json"

    def study(self) -> SE.Study:
        k0 = self.primary_kind or self.kinds[0]
        return SE.Study(
            key=self.key, plan_id=self.plan_id, logs=self.logs, grant=self.grant_path(k0),
            proposal=self.proposal_path(k0),
            kind_grants=tuple((k, self.grant_path(k), self.proposal_path(k)) for k in self.kinds),
            identity_files=self.identity_files, scripts=COMMON_SCRIPTS + tuple(self.scripts),
            wire_schema=f"aadistill.{self.plan_id}.authorization/v1",
            claims=frozenset({"formal", "training", "evaluation"}), kinds=self.kinds)

    def arm_of(self, kind: str, arm: str | None) -> str | None:
        if self.is_build(kind):
            return None
        arms = self.train_kinds.get(kind)
        if arms is None:
            raise SE.AuthorizationError(f"kind {kind!r} is not one of {list(self.kinds)}")
        if arm is None and kind in self.pair_kinds:
            return None                     #: the pair session: every arm of the kind (`pair_arms`)
        if arm is None and len(arms) == 1:
            return arms[0]
        if arm not in arms:
            raise SE.AuthorizationError(f"--arm {arm!r} is not one of the {kind} arms {list(arms)}")
        return arm


def pair_arms(v: Variant, kind: str, arm: str | None) -> tuple[str, ...]:
    """The arms a session of ``kind`` trains together (one GPU each, `pair_driver`): the pair kind's arms when no arm
    is named, else none (a single-arm session)."""
    if kind in v.pair_kinds and arm is None:
        arms = tuple(v.pair_kinds[kind])
        if tuple(v.train_kinds.get(kind) or ()) != arms:
            raise SE.AuthorizationError(f"the pair kind {kind} trains {arms}, its training kind lists "
                                        f"{v.train_kinds.get(kind)}")
        return arms
    return ()


def plan_path(arm: str, design: str | None = None) -> str:
    from stages.depth_merge import plan as PL
    return str(PL.out_path(arm, design).relative_to(REPO))


def kind_plan(v: Variant, kind: str, arm: str) -> str:
    """The plan a training session of ``kind`` runs for ``arm``: the one its kind's design names (``kind_designs``),
    else the arm's own."""
    return plan_path(arm, v.design_for(kind, arm))


def kind_relay_root(v: Variant, kind: str, arms) -> str:
    """The relay prefix root a session of ``kind`` hands its drivers: the one every arm's plan names (each plan under
    the design its arm trains under); refused when they differ -- the pair driver passes ONE root for every arm. Every
    plan before 2026-12-27 names its arm's own design's root, so this is the root those sessions passed."""
    roots = {json.loads((REPO / kind_plan(v, kind, x)).read_text())["relay_prefix_root"] for x in arms}
    if len(roots) != 1:
        raise SE.AuthorizationError(f"the plans of {list(arms)} name relay roots {sorted(roots)}: one session passes "
                                    "one root")
    return roots.pop()


def finals_record(v: Variant, kind: str, arm: str) -> Path:
    """Where a training session of ``kind`` records its finals' retention: the kind's design's
    ``storage.finals_record`` when it names one (a later seed's record of its own), else ``storage/finals_<arm>.json``."""
    d = DC.design_of(arm, v.design_for(kind, arm))
    rel = (d.get("storage") or {}).get("finals_record")
    return REPO / rel if rel else REPO / v.logs / f"storage/finals_{arm}.json"


def kind_conditions(v: Variant, kind: str, root: Path = REPO, arm: str | None = None) -> dict:
    """The records an artifact of ``kind`` binds, by sha256 (setup re-derives them from the pod's files)."""
    out = {f"identity:{p}": SE.sha256_file(root / p) for p in (*v.identity_files, *v.kind_files.get(kind, ()))}
    if kind in v.custom:
        return {**out, "build_arm": v.custom[kind].arm, **v.custom[kind].conditions(root)}
    if v.is_build(kind):
        out["digests_sha256"] = SE.sha256_file(root / "configs/stages/stage-1/depth_merge/depth_init_tensor_digests.json")
        if v.build_kinds[kind] == MIX_ARM:
            #: V1-mix's selection reuses V1's statistics file (pinned by sha256 in its design) and builds nothing else
            from stages.depth_merge import mix_driver as MX
            out["build_arm"] = MIX_ARM
            out["v1_statistics_sha256"] = MX.statistics_ref()["sha256"]
            return out
        if v.build_kinds[kind] != "depth_merge":
            out["build_arm"] = v.build_kinds[kind]
            #: v1-new's build reuses V1's init: the artifact pins the record it reuses and the derived config
            from stages.depth_merge import build_driver as BD
            from stages.depth_merge import split as SPLIT
            with BD.bound(v.build_kinds[kind]):
                ref = BD.v1_init_ref()
            out["v1_init_record_sha256"] = ref["init_record"]["sha256"]
            out["split_config_sha256"] = SE.sha256_file(root / SPLIT.CONFIG.relative_to(REPO))
        return out
    pa = pair_arms(v, kind, arm)
    if pa:
        #: one artifact funds every arm's plan (`single_operator_budget.train_driver.authorized_plan_problems`)
        out["pair_arms"] = ",".join(pa)
        for x in pa:
            one = kind_conditions(v, kind, root, arm=x)
            for k in ("plan", "plan_sha256", "init_record_sha256", "engine_record_sha256"):
                if k in one:
                    out[f"pair:{x}:{k}"] = one[k]
        return out
    arm = v.arm_of(kind, arm)
    pp = kind_plan(v, kind, arm)
    plan = json.loads((root / pp).read_text())
    from stages.depth_merge import plan as PL
    reuse = PL.reuse_problems(arm, root / plan["init_record"]["path"], root)
    if reuse:                               #: the issue, the launch and the pod's setup all ask this
        raise SE.AuthorizationError("; ".join(reuse))
    out |= {"arm": arm, "plan": pp, "plan_sha256": SE.sha256_file(root / pp),
            "init_record_sha256": SE.sha256_file(root / plan["init_record"]["path"])}
    ev = plan.get("engine_validation") or {}
    if ev.get("mode") == "reuse":
        #: the record this arm trains under is pinned by the artifact; setup re-derives it from the pod's checkout
        rec = root / ev["record"]
        if not rec.is_file():
            raise SE.AuthorizationError(f"{arm} reuses the engine validation of {ev['from_arm']}, and {ev['record']} "
                                        "does not exist: run and adopt it first (engine_check.py adopt)")
        out["engine_record_sha256"] = SE.sha256_file(rec)
    return out


def engine_validation_problems(arm: str | None, root: Path = REPO) -> list[str]:
    """For an arm whose plan reuses an engine validation: why the canonical record does not stand for THIS plan
    (`engine_check.record_problems`, everything but the pod's environment). Empty for any other arm."""
    if arm is None or not DC.is_recurrent(arm):
        return []
    plan = json.loads((root / plan_path(arm)).read_text())
    ev = plan.get("engine_validation") or {}
    if ev.get("mode") != "reuse":
        return []
    from stages.depth_recurrence import engine_check as EC
    p = root / ev["record"]
    if not p.is_file():
        return [f"{ev['record']} does not exist: {ev['from_arm']}'s session has not produced an adopted PASS"]
    return EC.record_problems(json.loads(p.read_text()), plan, root=root, verify_inputs=True)


def kind_grant(v: Variant, kind: str, *, dry_run: bool = False, arm: str | None = None) -> dict:
    """The grant that funds ``kind`` -- for a training kind's ``arm``, that arm's own grant when the kind's file holds
    one (`SE.arm_grant_view`: a later decision funding one arm, its envelope that arm's runs only)."""
    return SE.grant(v.study(), REPO, dry_run=dry_run, kind=kind, arm=arm if kind in v.train_kinds else None)


def session_terms(v: Variant, kind: str, arm: str | None, g: dict) -> dict:
    k = (g.get("kinds") or {}).get(kind) or {}
    if kind in v.train_kinds:
        if pair_arms(v, kind, arm):
            return k                        #: the pair session's own terms (``per_arm``: each arm's deadline)
        return (k.get("per_arm") or {}).get(v.arm_of(kind, arm)) or {}
    return k


def expected_pods(v: Variant, kind: str, arm: str | None) -> tuple:
    """The pods a concurrent kind's other active sessions hold (`concurrent_sessions.accounted_pods`), which the live
    position expects beside this session; () for every other kind."""
    if kind not in v.concurrent or arm is None:
        return ()
    from stages.depth_merge import concurrent_sessions as CC
    return CC.accounted_pods(v.concurrent[kind], v.arm_of(kind, arm))


def budget(v: Variant, kind: str, arm: str | None = None, *, snapshot: dict | None = None,
           authorization: type | None = None, resume: str | None = None) -> dict:
    """The kind's cap against what funds it NOW (SOB1's `budget` rule): the grant's cap (its proposal before a grant
    exists), the teardown reserve, the kind's own envelope, the project cap's remainder and the balance, live. For an
    arm with an ``attempt_rule``, also the NEXT attempt's terms at the most it may be issued at now (`attempt`,
    ``resume``: the ``--resume-from`` archive it would take over)."""
    from stages.reasoning_inheritance.layer_merge_launch import reserve_problems
    st = v.study()
    pos = SE.live_position(REPO, snapshot=snapshot, expect_pods=expected_pods(v, kind, arm))
    closed = SE.kind_closure(st, kind, REPO)
    if closed:
        return {"kind": kind, "arm": arm, "closed": closed, "position": pos, "fundable": False,
                "problems": [f"the {kind} kind is CLOSED"]}
    g = kind_grant(v, kind, dry_run=True, arm=arm)
    scope = grant_scope_problems(v, kind, arm, g)
    k = session_terms(v, kind, arm, g)
    cap = k.get("per_session_hard_cap_usd")
    env = SE.envelope(st, g, REPO, kind)
    out = {"kind": kind, "arm": arm, "source": g["_source"], "status": g.get("status"),
           "expected_usd": k.get("expected_usd"), "hard_cap_usd": cap, "teardown_reserve_usd": g.get("teardown_reserve_usd"),
           "envelope": env, "position": pos}
    out["problems"] = scope + ([f"{g['_source']} names no cap for {kind}{f' {arm}' if arm else ''}"] if cap is None
                               else SE.funding_problems(float(cap), g, env, pos) + reserve_problems(float(cap), g, env, pos))
    if cap is not None and attempt_rule(v, kind, arm, g) is not None:
        avail = available(v, kind, arm, g, env, pos)
        out["available_cap"] = avail
        try:
            out["attempt"] = attempt(v, authorization or SE.EngineeringAuthorization, kind, arm,
                                     hard_cap_usd=avail["cap_usd"], resume=resume, g=g, env=env, pos=pos)
            #: the next attempt is issued at what is left, never at the first attempt's cap
            out["problems"] = scope + SE.funding_problems(avail["cap_usd"], g, env, pos) + reserve_problems(
                avail["cap_usd"], g, env, pos)
        except (AB.NoFeasibleAttempt, SE.AuthorizationError) as exc:
            out["attempt"] = {"feasible": False, "why": str(exc)}
            out["problems"] = out["problems"] + [f"no feasible attempt: {exc}"]
    out["fundable"] = not out["problems"]
    return out


# ---- one attempt's terms, recomputed from what is left (`attempt_budget`) -----------------------------------------

def attempt_rule(v: Variant, kind: str, arm: str | None, g: dict) -> dict | None:
    """The arm's ``attempt_rule`` (its proposal's per-arm terms, carried into the grant), or None: a kind without one
    keeps the grant's fixed driver minutes and training deadline."""
    if kind not in v.train_kinds:
        return None
    return session_terms(v, kind, arm, g).get("attempt_rule")


def available(v: Variant, kind: str, arm: str | None, g: dict, env: dict, pos: dict) -> dict:
    """The most one attempt of ``kind`` may be issued at now (`attempt_budget.available_cap`)."""
    k = session_terms(v, kind, arm, g)
    return AB.available_cap(per_session_cap_usd=float(k["per_session_hard_cap_usd"]),
                            teardown_reserve_usd=float(g.get("teardown_reserve_usd") or 0.0),
                            envelope_remaining_usd=float(env["remaining_usd"]),
                            project_remaining_usd=float(pos["project_remaining_usd"]),
                            balance_usd=float(pos.get("balance_usd") or 0.0))


def launcher_pricing(v: Variant, authorization: type, kind: str, arm: str | None, price: float):
    """``minutes -> (plan, all-in, launch)``: a session of ``kind`` for ``arm`` priced exactly as a launch prices it
    (`launch_spec`, `SE.session_spec`'s budget plan, `SE.all_in` with the launch's container disk)."""
    from types import SimpleNamespace
    st = v.study()

    def at(minutes: float) -> dict:
        lspec = launch_spec(v, authorization, kind, minutes=float(minutes), arm=arm)
        spec = SE.session_spec(st, lspec, SimpleNamespace(run_id="price_check", dry_run=True), REPO)
        plan = spec.budget.plan(price_per_hour=price, authorized_usd=10 ** 6)
        return {"plan": plan, "all_in": SE.all_in(plan, price, lspec.disk_gb), "launch": lspec,
                #: the runner's allowance before the driver starts (`SE.session_spec`'s budget: setup + transfer)
                "before_driver_minutes": float(spec.budget.setup_minutes) + float(spec.budget.transfer_minutes)}
    return at


def _rel(p: Path) -> str:
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def resume_state_for(v: Variant, kind: str, arm: str, resume: str | None, *, logs: Path | None = None,
                     plan: dict | None = None) -> tuple[dict, dict | None]:
    """What the attempt resumes from: a fresh start without ``resume``; else the record ``stage-resume`` wrote beside
    that archive (`attempt_budget.resume_record`, under ``logs``: the variant's logs by default), refused when absent
    or bound to another archive. ``plan``: the kind's committed plan by default."""
    plan = plan or json.loads((REPO / kind_plan(v, kind, arm)).read_text())
    if not resume:
        return AB.resume_state(None, plan), None
    p = AB.resume_record_path(Path(logs) if logs is not None else REPO / v.logs, resume)
    if not p.is_file():
        raise SE.AuthorizationError(f"--resume-from {resume}: no resume record at {_rel(p)}; stage the archive with "
                                    "stage-resume, which records what its evidence holds")
    rec = json.loads(p.read_text())
    if rec.get("archive") != resume:
        raise SE.AuthorizationError(f"{_rel(p)} records {rec.get('archive')}, not {resume}")
    return rec["state"], {"path": _rel(p), "sha256": SE.sha256_file(p)}


def write_resume_record(v: Variant, kind: str, arm: str, archive: str, run_id: str, src_scr: Path, *,
                        logs: Path | None = None, plan: dict | None = None, root: Path | None = None) -> Path:
    """Beside a staged resume archive: what its evidence (``root``: the archive's content, ``<src_scr>/store/out`` by
    default, an arm's ``store/out/<arm>`` for a pair session's) holds (`attempt_budget.resume_state`) and, for a pair
    kind, whether the pair released this arm (`pair_release_of`), for ``issue`` to price the attempt that takes it
    over."""
    plan = plan or json.loads((REPO / kind_plan(v, kind, arm)).read_text())
    root = Path(root) if root is not None else Path(src_scr) / "store" / "out"
    state = AB.resume_state(root, plan)
    if kind in v.pair_kinds:
        state["pair_release"] = pair_release_of(root)
    p = AB.resume_record_path(Path(logs) if logs is not None else REPO / v.logs, archive)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({**AB.resume_record(state, archive=archive, run_id=run_id, source=str(src_scr)),
                             "arm": arm, "evidence_root": str(root)}, indent=1, allow_nan=False) + "\n")
    return p


def attempt(v: Variant, authorization: type, kind: str, arm: str | None, *, hard_cap_usd: float, resume: str | None,
            g: dict, env: dict, pos: dict, logs: Path | None = None, plan: dict | None = None) -> dict | None:
    """The attempt's terms (`attempt_budget`) at ``hard_cap_usd``: refused above the cap available now, for a cap that
    admits no driver minute, and when what is left to do does not fit; None for a kind without an attempt rule."""
    rule = attempt_rule(v, kind, arm, g)
    if rule is None:
        return None
    if kind in v.pair_kinds and arm is not None:
        #: an arm of a pair kind alone only resumes an arm the pair released and that is not done
        bad = single_arm_problems(v, kind, arm, resume, logs=logs)
        if bad:
            raise AB.NoFeasibleAttempt("; ".join(bad))
    if pair_arms(v, kind, arm):
        return pair_attempt(v, authorization, kind, rule, hard_cap_usd=hard_cap_usd, resume=resume, g=g, env=env,
                            pos=pos, logs=logs)
    a = v.arm_of(kind, arm)
    avail = available(v, kind, a, g, env, pos)
    if float(hard_cap_usd) > avail["cap_usd"] + 1e-9:
        raise AB.NoFeasibleAttempt(f"${hard_cap_usd} exceeds the ${avail['cap_usd']} one attempt may be issued at now "
                                   f"({avail['binding']}: {avail['parts']})")
    price = float(rule["price_usd_per_hour"])
    at = launcher_pricing(v, authorization, kind, a, price)
    search = AB.max_driver_minutes(float(hard_cap_usd), price, lambda m: at(m)["all_in"]["all_in_usd"])
    if plan is None and not (REPO / kind_plan(v, kind, a)).is_file():
        #: a refusal, not a crash: an arm whose formal plan does not exist yet (MOS before its coefficient is frozen)
        raise AB.NoFeasibleAttempt(f"{kind_plan(v, kind, a)} does not exist: no formal plan, no attempt")
    plan_doc = plan or json.loads((REPO / kind_plan(v, kind, a)).read_text())
    state, rec = resume_state_for(v, kind, a, resume, logs=logs, plan=plan_doc)
    p = at(search["driver_minutes"])
    window = AB.session_window(hard_terminate_minutes=p["plan"].hard_terminate_minutes,
                               before_driver_minutes=p["before_driver_minutes"], plan=plan_doc)
    t = AB.attempt_terms(rule, driver_minutes=search["driver_minutes"], state=state, session=window)
    if not t["feasible"]:
        raise AB.NoFeasibleAttempt(t["why"])
    plan = p["plan"]
    return {**t, "cap_usd": float(hard_cap_usd), "available": avail, "price_per_hour": price, "search": search,
            "launcher": {"setup_minutes": p["launch"].setup_minutes,
                         "contingency_fraction": p["launch"].contingency_fraction, "disk_gb": p["launch"].disk_gb,
                         "expected_minutes": plan.expected_minutes, "soft_stop_minutes": plan.soft_stop_minutes,
                         "hard_terminate_minutes": plan.hard_terminate_minutes, "all_in": p["all_in"]},
            "resume": {"archive": resume or None, "record": rec, "fresh": state["fresh"], "state": state},
            "envelope": {k: env[k] for k in ("ceiling_usd", "spent_usd", "remaining_usd")},
            "position": {k: pos.get(k) for k in ("fetched_utc", "project_cap_usd", "project_remaining_usd",
                                                 "balance_usd")},
            "rule_sha256": AB.digest(rule)}


def pair_attempt(v: Variant, authorization: type, kind: str, rule: dict, *, hard_cap_usd: float, resume: str | None,
                 g: dict, env: dict, pos: dict, logs: Path | None = None) -> dict:
    """A pair session's attempt terms (`attempt_budget.pair_attempt_terms`): its cap from what is left NOW (the
    kind's one envelope counts every attempt, pair or single-arm), the driver minutes it admits on a launch of every
    arm, and each arm's remaining work from its own resume record (a pair resume names one archive per arm, both from
    the same earlier session)."""
    pa = pair_arms(v, kind, None)
    avail = available(v, kind, None, g, env, pos)
    if float(hard_cap_usd) > avail["cap_usd"] + 1e-9:
        raise AB.NoFeasibleAttempt(f"${hard_cap_usd} exceeds the ${avail['cap_usd']} one attempt may be issued at now "
                                   f"({avail['binding']}: {avail['parts']})")
    price = float(rule["price_usd_per_hour"])
    at = launcher_pricing(v, authorization, kind, None, price)
    search = AB.max_driver_minutes(float(hard_cap_usd), price, lambda m: at(m)["all_in"]["all_in_usd"])
    specs = parse_resume(resume)
    if specs and set(specs) != set(pa):
        raise SE.AuthorizationError(f"a pair resume names one archive per arm {list(pa)}, not {sorted(map(str, specs))}")
    missing = [kind_plan(v, kind, x) for x in pa if not (REPO / kind_plan(v, kind, x)).is_file()]
    if missing:                             #: as a single arm's attempt (`attempt`): an expected plan is never issued
        raise AB.NoFeasibleAttempt(f"{', '.join(missing)} does not exist: no formal plan, no attempt")
    states, recs, sources = {}, {}, set()
    for x in pa:
        plan_x = json.loads((REPO / kind_plan(v, kind, x)).read_text())
        states[x], recs[x] = resume_state_for(v, kind, x, specs.get(x), logs=logs, plan=plan_x)
        if recs[x]:
            sources.add(json.loads((REPO / recs[x]["path"]).read_text()).get("source_evidence"))
    if len(sources) > 1:
        raise SE.AuthorizationError(f"a pair resume takes both arms from ONE earlier session, not {sorted(sources)}")
    p = at(search["driver_minutes"])
    plan0 = json.loads((REPO / kind_plan(v, kind, pa[0])).read_text())
    window = AB.session_window(hard_terminate_minutes=p["plan"].hard_terminate_minutes,
                               before_driver_minutes=p["before_driver_minutes"], plan=plan0)
    t = AB.pair_attempt_terms(rule, driver_minutes=search["driver_minutes"], states=states, session=window)
    if not t["feasible"]:
        raise AB.NoFeasibleAttempt(t["why"])
    plan = p["plan"]
    return {**t, "cap_usd": float(hard_cap_usd), "available": avail, "price_per_hour": price, "search": search,
            "launcher": {"setup_minutes": p["launch"].setup_minutes,
                         "contingency_fraction": p["launch"].contingency_fraction, "disk_gb": p["launch"].disk_gb,
                         "expected_minutes": plan.expected_minutes, "soft_stop_minutes": plan.soft_stop_minutes,
                         "hard_terminate_minutes": plan.hard_terminate_minutes, "all_in": p["all_in"]},
            "resume": {"archives": {x: specs.get(x) for x in pa}, "records": recs,
                       "fresh": all(states[x]["fresh"] for x in pa)},
            "envelope": {k: env[k] for k in ("ceiling_usd", "spent_usd", "remaining_usd")},
            "position": {k: pos.get(k) for k in ("fetched_utc", "project_cap_usd", "project_remaining_usd",
                                                 "balance_usd")},
            "rule_sha256": AB.digest(rule)}


def single_arm_problems(v: Variant, kind: str, arm: str, resume: str | None, *, logs: Path | None = None) -> list[str]:
    """Why an arm of a pair kind may not run alone (empty when it may): never a first attempt (the pair starts its
    arms together), only a resume whose record shows the pair released this arm earlier and is this arm's."""
    if not resume or None not in parse_resume(resume):
        return [f"{kind} trains its arms together: --arm {arm} only resumes an arm the pair released (one archive of "
                "that arm's evidence, --resume-from)"]
    try:
        p = AB.resume_record_path(Path(logs) if logs is not None else REPO / v.logs, resume)
    except ValueError as exc:
        return [str(exc)]
    if not p.is_file():
        return [f"no resume record at {_rel(p)}"]
    rec = json.loads(p.read_text())
    bad = []
    if rec.get("arm") not in (None, arm):
        bad.append(f"the archive is {rec.get('arm')}'s evidence, not {arm}'s")
    rel = (rec.get("state") or {}).get("pair_release") or {}
    if rel.get("released") is not True:
        bad.append(f"the archive's evidence shows no release of {arm} by the pair ({rel or 'none recorded'})")
    return bad


def pair_release_of(root: Path) -> dict | None:
    """Whether the evidence under ``root`` (one arm's) shows the pair released this arm: its own start record
    (``units.json``: a unit released at the barrier), else the release an earlier archive carried
    (``resume_manifest.json``, taken over)."""
    u = Path(root) / "units.json"
    if u.is_file():
        doc = json.loads(u.read_text())
        for name, row in (doc.get("units") or {}).items():
            r = row.get("release") or {}
            if r.get("released") is True:
                return {"released": True, "unit": name, "attempt": doc.get("attempt"), "release_utc": r.get("release_utc"),
                        "via": "units.json (this arm's release at the pair's barrier)"}
    m = Path(root) / RESUME_MANIFEST
    if m.is_file():
        rel = (json.loads(m.read_text()).get("pair_release") or {})
        if rel.get("released") is True:
            return {**rel, "via": f"{RESUME_MANIFEST} (carried from {rel.get('attempt')})"}
    return None


RESUME_MANIFEST = "resume_manifest.json"


def attempt_of(auth) -> dict | None:
    """The attempt terms an artifact binds (``stage_conditions.attempt_terms``), or None."""
    sc = getattr(auth, "stage_conditions", None) or {}
    return json.loads(sc["attempt_terms"]) if sc.get("attempt_terms") else None


# ---- the gates ----------------------------------------------------------------------------------------------------

def _kind(ctx) -> str:
    return (getattr(ctx.auth, "stage_conditions", None) or {}).get("kind")


def _arm(ctx) -> str | None:
    return (getattr(ctx.auth, "stage_conditions", None) or {}).get("arm") or None


def gates(v: Variant, arm: str | None) -> tuple:
    st = v.study()

    def the_authorization_is_in_the_session_commit(ctx) -> tuple[bool, str]:
        import subprocess
        rel = str(st.authorization_path(ctx.args.run_id))
        blob = subprocess.run(["git", "show", f"{ctx.args.session_commit}:{rel}"], cwd=REPO, capture_output=True)
        here = (REPO / rel).read_bytes() if (REPO / rel).is_file() else None
        if blob.returncode != 0 or blob.stdout != here:
            return False, f"{rel} is not in session commit {ctx.args.session_commit[:12]} as issued; commit it first"
        return True, f"the authorization is in session commit {ctx.args.session_commit[:12]}"

    def the_teardown_reserve_stays(ctx) -> tuple[bool, str]:
        from stages.reasoning_inheritance.layer_merge_launch import reserve_problems
        try:
            g = kind_grant(v, _kind(ctx), dry_run=getattr(ctx.args, "dry_run", False), arm=_arm(ctx))
            env = SE.envelope(st, g, REPO, _kind(ctx))
            pos = ctx.evidence.get("live_position") or SE.live_position(
                REPO, expect_pods=expected_pods(v, _kind(ctx), _arm(ctx)))
        except SE.AuthorizationError as exc:
            return False, str(exc)
        bad = reserve_problems(float(ctx.auth.hard_cap_usd), g, env, pos)
        return (not bad, "the cap and the teardown reserve fit" if not bad else "; ".join(bad))

    def the_kind_records_are_the_bound_ones(ctx) -> tuple[bool, str]:
        try:
            want = kind_conditions(v, _kind(ctx), arm=_arm(ctx))
        except (OSError, KeyError, ValueError, SE.AuthorizationError) as exc:
            return False, f"the {_kind(ctx)} records are not here: {exc}"
        sc = ctx.auth.stage_conditions or {}
        bad = sorted(k for k, x in want.items() if sc.get(k) != x)
        return (not bad, "the artifact binds this tree's records" if not bad else
                f"the artifact binds other records than this tree holds: {bad}")

    def the_launch_runs_the_authorized_arm_and_plan(ctx) -> tuple[bool, str]:
        bad = arm_binding_problems(v, getattr(ctx.auth, "stage_conditions", None) or {}, arm)
        return (not bad, f"the artifact funds the plan this launch runs ({arm})" if not bad else "; ".join(bad))

    def the_initialization_is_durable(ctx) -> tuple[bool, str]:
        if v.is_build(_kind(ctx)):
            return True, "a build session"
        arms = pair_arms(v, _kind(ctx), _arm(ctx)) or (v.arm_of(_kind(ctx), _arm(ctx)),)
        got = [(x, *initialization_on_relay(x, v.design_for(_kind(ctx), x))) for x in arms]
        return all(ok for _x, ok, _w in got), "; ".join(f"{x}: {w}" for x, _ok, w in got)

    def the_engine_validation_applies(ctx) -> tuple[bool, str]:
        arms = ((None,) if v.is_build(_kind(ctx)) else
                pair_arms(v, _kind(ctx), _arm(ctx)) or (v.arm_of(_kind(ctx), _arm(ctx)),))
        bad = [b for a in arms for b in engine_validation_problems(a)]
        return (not bad, "no engine validation to reuse, or the reused record stands for this plan" if not bad
                else "; ".join(bad))

    def the_pair_has_one_gpu_per_arm(ctx) -> tuple[bool, str]:
        pa = pair_arms(v, _kind(ctx), _arm(ctx))
        n = int(getattr(ctx.args, "gpu_count", 1) or 1)
        if not pa:
            return n == 1, f"a single-arm session on {n} GPU(s)" + ("" if n == 1 else ": one GPU per session")
        return n == len(pa), f"{len(pa)} arms on one pod with {n} GPU(s): one GPU per arm"

    def the_relay_has_room(ctx) -> tuple[bool, str]:
        if _kind(ctx) in v.concurrent:
            return concurrent_relay_room(v, _kind(ctx), _arm(ctx), ctx)
        return relay_room(v, _kind(ctx), _arm(ctx), ctx.evidence, resume_from=getattr(ctx.args, "resume_from", None))

    def the_concurrent_sessions_are_bounded(ctx) -> tuple[bool, str]:
        from stages.depth_merge import concurrent_sessions as CC
        if _kind(ctx) not in v.concurrent:
            return True, "not a concurrent kind"
        bad = CC.sessions_problems(v.concurrent[_kind(ctx)], v.arm_of(_kind(ctx), _arm(ctx)), ctx.args.run_id,
                                   getattr(ctx.args, "scr", None))
        return (not bad, "; ".join(bad) or f"at most {v.concurrent[_kind(ctx)].max_pods} active sessions of "
                f"{_kind(ctx)}, one per arm")

    def the_concurrent_budget_holds(ctx) -> tuple[bool, str]:
        from stages.depth_merge import concurrent_sessions as CC
        if _kind(ctx) not in v.concurrent:
            return True, "not a concurrent kind"
        pos = ctx.evidence.get("live_position") or SE.live_position(
            REPO, expect_pods=expected_pods(v, _kind(ctx), _arm(ctx)))
        bad = CC.budget_problems(v.concurrent[_kind(ctx)], v.arm_of(_kind(ctx), _arm(ctx)),
                                 float(ctx.auth.hard_cap_usd), pos)
        return (not bad, "; ".join(bad) or "the live remainder holds this session beside every other active one")

    def the_dev_box_has_room(ctx) -> tuple[bool, str]:
        import shutil
        scr = Path(getattr(ctx.args, "scr", None) or DC.local_store(next(iter(DC.ARMS))))
        scr.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(scr).free
        need = int(evidence_bound_gib(_kind(ctx), v) * GIB)
        ctx.evidence["dev_box_room"] = {"free_bytes": free, "bound_bytes": need, "path": str(scr)}
        return free >= need, f"{scr}: {free / GIB:.2f} GiB free for the session's {need / GIB:.2f} GiB evidence bound"

    def the_launch_is_the_artifacts_attempt(ctx) -> tuple[bool, str]:
        at = attempt_of(ctx.auth)
        if at is None:
            return True, "the artifact binds no attempt terms (a kind without an attempt rule)"
        if ctx.plan is None:
            return False, "no priced plan to hold against the artifact's attempt terms"
        want, got = float(at["launcher"]["hard_terminate_minutes"]), float(ctx.plan.hard_terminate_minutes)
        if abs(got - want) > 1e-6:
            return False, (f"the launch's plan terminates at {got:.2f} min, the artifact's attempt at {want:.2f} min "
                           f"({at['driver_minutes']} driver minutes): the attempt runs the minutes it was issued with")
        if float(ctx.args.max_price) > float(at["price_per_hour"]) + 1e-9:
            return False, (f"--max-price ${ctx.args.max_price}/h exceeds the ${at['price_per_hour']}/h the attempt was "
                           "priced at")
        if abs(float(ctx.auth.hard_cap_usd) - float(at["cap_usd"])) > 1e-9:
            return False, f"the artifact's cap ${ctx.auth.hard_cap_usd} is not its attempt's ${at['cap_usd']}"
        return True, (f"the artifact's attempt: {at['driver_minutes']} driver minutes, training deadline "
                      f"{at['unit_deadline_hours']} h, hard terminate {want:.1f} min, cap ${at['cap_usd']}")

    out = (the_authorization_is_in_the_session_commit, the_teardown_reserve_stays, the_kind_records_are_the_bound_ones,
           the_initialization_is_durable, the_engine_validation_applies, the_relay_has_room, the_dev_box_has_room,
           the_launch_is_the_artifacts_attempt)
    if v.pair_kinds:
        out += (the_pair_has_one_gpu_per_arm,)
    if v.concurrent:
        #: before the relay check joins the allocator: the bounds and the budget of the concurrent sessions
        i = out.index(the_relay_has_room)
        out = out[:i] + (the_concurrent_sessions_are_bounded, the_concurrent_budget_holds) + out[i:]
    return out + ((the_launch_runs_the_authorized_arm_and_plan,) if arm is not None else ())


def evidence_bound_gib(kind: str, v: Variant) -> float:
    """What a session brings back to the dev box at most (its evidence, the pull archive and the teardown archive),
    from SOB1's measured sessions (321-348 MB of evidence for two seeds and four sets) with a factor of 3; the weights
    stay on the relay."""
    if kind in v.custom:
        return float(v.custom[kind].evidence_bound_gib)
    return 0.5 if v.is_build(kind) else 1.5


def arm_binding_problems(v: Variant, sc: dict, arm: str | None, root: Path = REPO) -> list[str]:
    """Why the artifact's conditions ``sc`` do not fund the plan(s) this launch would run (empty when they do): one
    arm's plan, its sha256 and its init record -- or, for a pair session (no ``--arm`` on a pair kind), every arm's
    (``pair_arms`` and each ``pair:<arm>:*`` key `kind_conditions` binds). A pair artifact never funds a single-arm
    launch, nor the reverse: the keys one binds are missing from the other."""
    kind = (sc or {}).get("kind")
    if kind not in v.train_kinds:
        return []
    try:
        want = kind_conditions(v, kind, root, arm)
    except (OSError, KeyError, ValueError, SE.AuthorizationError) as exc:
        return [f"the plan for --arm {arm} is not on this tree: {exc}"]
    keys = ([k for k in want if k == "pair_arms" or k.startswith("pair:")] if pair_arms(v, kind, arm)
            else ["arm", "plan", "plan_sha256", "init_record_sha256"])
    return [f"{k}: the artifact binds {sc.get(k)!r}, this launch runs {want[k]!r}" for k in keys if sc.get(k) != want[k]]


def grant_scope_problems(v: Variant, kind: str, arm: str | None, g: dict, root: Path = REPO) -> list[str]:
    """Why ``g`` (the grant that funds ``kind``) does not fund a session of ``arm`` as this tree would run it (empty
    when it does): a grant of PART of its proposal (``arms_granted``) funds only those arms, and each arm it ``bound``
    only with the plan, plan sha256 and init record the maintainer granted (`SE.write_grant`). A grant without either
    restricts nothing. An arm the grant CLOSED (``arms_closed.<arm>``: its terminal state reached, its unused remainder
    void and moved to no other arm) is refused, while the kind stays open for an arm a later grant funds."""
    if kind not in v.train_kinds:
        return []
    granted, bound = g.get("arms_granted"), g.get("bound") or {}
    if granted is None and not bound and not g.get("arms_closed"):
        return []
    try:
        a = v.arm_of(kind, arm)
    except SE.AuthorizationError as exc:
        return [str(exc)]
    shut = (g.get("arms_closed") or {}).get(a)
    if shut:
        return [f"{g.get('_source')} closed {kind} for {a} ({shut.get('utc')}): {shut.get('why')}; its remainder "
                f"${shut.get('void_usd')} is void"]
    if granted is not None and a not in granted:
        return [f"{g.get('_source')} grants {kind} for {granted} only, not {a}"]
    want = bound.get(a)
    if want is None:
        return [f"{g.get('_source')} binds no records for {a}"] if bound else []
    try:
        got = kind_conditions(v, kind, root, a)
    except (OSError, KeyError, ValueError, SE.AuthorizationError) as exc:
        return [f"the plan for {a} is not on this tree: {exc}"]
    plan_order = None
    try:
        plan_order = json.loads((root / got["plan"]).read_text())["unit_order"]
    except (OSError, KeyError, ValueError):
        pass
    got = {**got, "unit_order": plan_order}
    return [f"{k}: the grant binds {want[k]!r}, this tree's {a} session would run {got.get(k)!r}"
            for k in want if got.get(k) != want[k]]


def grant_bindings(v: Variant, kind: str, arms: tuple[str, ...], root: Path = REPO) -> dict:
    """What a grant of ``arms`` binds for each (`grant_scope_problems` enforces it): the plan, its sha256, the init
    record's sha256 and the unit order, as this tree's `kind_conditions` give them."""
    out = {}
    for a in arms:
        c = kind_conditions(v, kind, root, a)
        plan = json.loads((root / c["plan"]).read_text())
        out[a] = {"arm": a, "plan": c["plan"], "plan_sha256": c["plan_sha256"],
                  "init_record_sha256": c["init_record_sha256"]}
        out[a]["unit_order"] = plan["unit_order"]
    return out


def initialization_on_relay(arm: str, design: str | None = None) -> tuple[bool, str]:
    from huggingface_hub import HfApi
    from stages.depth_merge import plan as PL
    p = REPO / plan_path(arm, design)
    try:
        fresh = PL.render(PL.derive(arm, REPO / json.loads(p.read_text())["init_record"]["path"], design=design))
    except Exception as exc:  # noqa: BLE001
        return False, f"the {arm} training plan does not derive: {exc}"
    if fresh != p.read_text():
        return False, f"the committed {arm} training plan is not the derivation"
    rec = json.loads(p.read_text())["units"][0]["initialization"]["relay"]
    tok = Path(os.path.expanduser("~/.cache/huggingface/token")).read_text().strip()
    paths = {f"{rec['prefix']}/{k}": x for k, x in rec["files_sha256"].items()}
    info = {i.path: i for i in HfApi(token=tok).get_paths_info(rec["relay"], list(paths), repo_type="model")}
    bad = [q for q, sha in paths.items() if q not in info or (getattr(info[q], "lfs", None) is not None
                                                             and info[q].lfs.sha256 != sha)]
    return (not bad, f"{arm}'s initialization is on the relay with its recorded hashes" if not bad else
            f"{arm}'s initialization is not on the relay as recorded: {bad}")


def checkpoint_bytes(root: Path = REPO, arm: str | None = None) -> dict:
    """An arm's checkpoint sizes: the ones its design registers (v1-new's 18 layers, `split.checkpoint_bytes`), else
    the depth structure's (SOB1's 16 blocks: every other DMR1 arm), SOB1's structures.json."""
    if arm is not None:
        reg = (DC.design_of(arm)["arms"].get(arm) or {}).get("checkpoint_bytes")
        if reg:
            return reg
    s = json.loads((root / "logs/stages/stage-1/single_operator_budget/plans/structures.json").read_text())
    return s["arms"][DC.SOB1_DEPTH]["checkpoint_bytes"]


def resume_records(spec: str | None) -> tuple[dict, dict]:
    """The build record and relay record a build attempt resumes from: ``--resume-from``'s archive on the relay,
    fetched and re-hashed, read as the pod's `take_over` will copy them; ``({}, {})`` for a first run."""
    if not spec:
        return {}, {}
    import tarfile
    import tempfile
    from huggingface_hub import hf_hub_download
    from shared.deployment import MAIN_RELAY
    from stages.depth_merge import build_driver as BD
    path, _, sha = spec.partition("@")
    tok = Path(os.path.expanduser("~/.cache/huggingface/token")).read_text().strip()
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(hf_hub_download(MAIN_RELAY, path, repo_type="model", token=tok, cache_dir=tmp))
        if SE.sha256_file(f) != sha:
            raise SE.AuthorizationError(f"the resume archive {path} is not {sha[:12]}")
        got = []
        with tarfile.open(f) as t:
            names = set(t.getnames())
            for name in (f"{BD.ARM}/records/build.json", f"{BD.ARM}/records/relay.json"):
                got.append(json.loads(t.extractfile(name).read()) if name in names else {})
    return got[0], got[1]


def relay_present(token: str):
    """``present(record)`` for `build_driver.held`: every file the record names at its prefix on the relay, each LFS
    object's sha256 the record's."""
    from huggingface_hub import HfApi
    from shared.deployment import MAIN_RELAY
    api = HfApi(token=token)

    def present(r: dict) -> bool:
        want = {f"{r['prefix']}/{k}": x for k, x in (r.get("files_sha256") or {}).items()}
        info = {i.path: i for i in api.get_paths_info(r.get("relay") or MAIN_RELAY, list(want), repo_type="model")}
        return bool(want) and all(q in info and (getattr(info[q], "lfs", None) is None or info[q].lfs.sha256 == x)
                                  for q, x in want.items())
    return present


def build_need(ident: dict, rec: dict, prev: dict, present, arm: str = "depth_merge") -> dict:
    """What a build session asks of the relay's live headroom: the whole chain (`storage.sequence`) less what the
    attempt takes over there (`build_driver.held` on the records it resumes from: its products under this identity,
    their files present), counted as the chain counts them (`storage.remaining`). A first run holds nothing and asks
    for the whole chain; the live headroom already excludes what is held, so nothing is subtracted twice."""
    from stages.depth_merge import build_driver as BD
    from stages.depth_merge import storage as STO
    with BD.bound(arm):
        return STO.remaining(BD.held(ident, rec, prev, present), arm=arm)


def admission_sizes(sizes: dict, allowance: int) -> dict:
    """The sizes a relay object is priced and admitted at: its formula size (``checkpoint_bytes``) plus the design's
    per-object allowance for what serialization adds (headers, configs, trainer and RNG state, the resume identity)."""
    out = dict(sizes)
    for k in ("save_point", "final_fp32"):
        out[k] = int(sizes[k]) + int(allowance)
    return out


def training_relay_need(arm: str, plan: dict, state: dict, sizes: dict | None = None) -> dict:
    """What a training session of ``arm`` must still be able to add to the relay: ONE computation, which the launch gate
    (`relay_room`), the storage plan (`storage.v2_sequence`), the quote and the pod's relay ledger (its capacity) all
    use. It is the remaining rotation's peak (`single_operator_budget.launch.rotation_need` from ``state``, what the
    relay already holds of this arm: a first run is ``{}``, a takeover its valid save points or final), the closeout
    archive after the rotation ends, and the margin the arm's design registers (``storage.relay_margin_gib``), for a
    first run and a takeover alike. Every object is priced at its ADMISSION size (`admission_sizes`: formula + the
    design's ``storage.object_allowance``, 0 for a design without one), the size the pod's ledger admits it against;
    with a measured basis, the same rotation at the measured sizes is replayed and must fit (``measured``)."""
    from stages.single_operator_budget import launch as SL
    sizes = sizes or checkpoint_bytes(arm=arm)
    st = DC.design_of(arm, DC.plan_design(plan))["storage"]
    archive, margin = int(st["closeout_archive_bytes_bound"]), int(float(st["relay_margin_gib"]) * GIB)
    oa = st.get("object_allowance") or {}
    allow = int(oa.get("bytes") or 0)
    adm = admission_sizes(sizes, allow)
    rot = SL.rotation_need(plan, state, adm)
    peak = max(int(rot["peak_bytes"]), int(rot["end_bytes"]) + archive)
    out = {"rotation_peak_bytes": int(rot["peak_bytes"]), "end_bytes": int(rot["end_bytes"]), "archive_bytes": archive,
           "peak_bytes": peak, "margin_bytes": margin, "need_bytes": peak + margin,
           "need_gib": round((peak + margin) / GIB, 2), "trace": rot["trace"],
           "rule": "max(rotation peak, rotation end + closeout archive) + the registered margin"}
    if not oa:
        #: a design without an allowance (every design before 2026-12-14): the need exactly as it was derived, so the
        #: records that froze it re-derive byte for byte
        return out
    out.update(object_allowance_bytes=allow,
               formula_sizes={k: int(sizes[k]) for k in ("save_point", "final_fp32")},
               admission_sizes={k: adm[k] for k in ("save_point", "final_fp32")},
               rule="max(rotation peak, rotation end + closeout archive) + the registered margin; each object at "
                    "formula + the design's object allowance")
    m = oa.get("measured") or {}
    if m.get("save_point_bytes") and m.get("final_bytes"):
        meas = {"save_point": max(int(x) for x in m["save_point_bytes"]), "final_fp32": int(m["final_bytes"])}
        mrot = SL.rotation_need(plan, state, meas)
        out["measured"] = {"sizes": meas, "peak_bytes": max(int(mrot["peak_bytes"]), int(mrot["end_bytes"]) + archive),
                           "trace": mrot["trace"]}
        out["measured"]["fits"] = out["measured"]["peak_bytes"] <= peak
    return out


FINAL_STEP = ": final uploaded"          #: `single_operator_budget.launch.rotation_need`'s label of a final's upload


def pair_relay_need(needs: dict[str, dict], margin_bytes: int) -> dict:
    """What a pair session must be able to add to the relay, from each arm's own remaining rotation
    (`training_relay_need`'s trace): every relay mutation holds the pod-wide lock (`shared.pod.parallel_units.
    relay_lock`), so at most ONE arm is mid-step at a time. The peak is the largest of

    * the ROTATION: the sum of each arm's highest SETTLED holding (between its steps) plus the largest single step's
      increment (a save point's upload, or a final's) -- save points rotate one arm at a time, as before;
    * the FINALS: every arm that still puts a final holding it at once beside what it holds when it puts it (its last
      save point, `FINAL_STEP`'s net bytes) -- so no arm's final waits for another arm's save point to be removed
      (review 2026-12-15, P1-2: two arms resuming from step 8,832 were given one final's room, and the second final
      waited on the first arm's removal; a removal that failed once blocked it past its wait). A final already durable
      adds nothing;
    * the ENDS: every arm's end plus its closeout archive;

    plus one margin (the largest arm's). ``unlocked_need_bytes`` is what the same arms would need rotating
    independently (the sum of their own needs)."""
    settled, increments, ends, finals = {}, {}, {}, {}
    for arm, n in needs.items():
        tr, prev, s_max, inc, fin = n["trace"], 0, 0, 0, 0
        for t in tr:
            d = int(t["net_bytes"]) - prev
            if d > 0:
                inc = max(inc, d)
            else:
                s_max = max(s_max, int(t["net_bytes"]))
            if str(t.get("step", "")).endswith(FINAL_STEP):
                fin = max(fin, int(t["net_bytes"]))
            prev = int(t["net_bytes"])
        settled[arm], increments[arm], finals[arm] = s_max, inc, fin
        ends[arm] = int(n["end_bytes"]) + int(n["archive_bytes"])
    rotation = sum(settled.values()) + max(increments.values(), default=0)
    peak = max(rotation, sum(finals.values()), sum(ends.values()))
    meas = None
    if all("measured" in n for n in needs.values()):
        mm = pair_relay_need({a: {**n["measured"], "end_bytes": n["measured"]["trace"][-1]["net_bytes"] if
                                  n["measured"]["trace"] else 0, "archive_bytes": n["archive_bytes"], "need_bytes": 0,
                                  "margin_bytes": 0} for a, n in needs.items()}, 0)
        meas = {"peak_bytes": mm["peak_bytes"], "fits": mm["peak_bytes"] <= peak}
    return {"arms": sorted(needs), "settled_bytes": settled, "largest_step_bytes": increments, "end_bytes": ends,
            "final_holding_bytes": finals, "rotation_bytes": rotation, "finals_bytes": sum(finals.values()),
            "object_allowance_bytes": max((int(n.get("object_allowance_bytes") or 0) for n in needs.values()), default=0),
            **({"measured": meas} if meas else {}),
            "peak_bytes": peak, "margin_bytes": int(margin_bytes), "need_bytes": peak + int(margin_bytes),
            "need_gib": round((peak + int(margin_bytes)) / GIB, 2),
            "unlocked_need_bytes": sum(int(n["need_bytes"]) for n in needs.values()),
            "unlocked_need_gib": round(sum(int(n["need_bytes"]) for n in needs.values()) / GIB, 2),
            "rule": "max(sum of each arm's highest settled holding + the largest single step; every arm still putting "
                    "a final holding it beside its last save point at once; the arms' ends + archives) + one margin "
                    "(the relay lock serializes every rotation step; no arm's final waits on another arm's removal)"}


def restorable_content(plan: dict):
    """The content check a restore applies (`train_driver.published_check` under the plan's durability terms): what
    the relay holds counts toward a takeover's rotation only when a restore could really take it. A save point whose
    weights match but whose small files do not stays in the live use and advances nothing (maintainer review
    2026-12-19)."""
    from stages.teacher_parent_initialization import train_driver as TD
    dur = TD.durability(plan)
    return lambda rec: TD.published_check(rec, dur)


def reclaim_arm(v: Variant, kind: str, arm: str | None) -> dict:
    """The superseded save points a lost or ended pod of ``arm`` left on the relay removed from the dev box ($0;
    `single_operator_budget.launch.reclaim_superseded`: the latest valid one kept, every one once a valid final is
    listed; a removal that does not confirm stays counted)."""
    from stages.single_operator_budget import common as SC
    from stages.single_operator_budget import launch as SL
    arm = v.arm_of(kind, arm)
    before = DC.bind_for(arm, v.design_for(kind, arm))
    try:
        plan = json.loads((REPO / kind_plan(v, kind, arm)).read_text())
        return SL.reclaim_superseded(arm, plan=plan, record=REPO / v.logs / "storage/relay_reclaim.json")
    finally:
        SC.restore(before)


def concurrent_relay_room(v: Variant, kind: str, arm: str | None, ctx) -> tuple[bool, str]:
    """A concurrent kind's session (`concurrent_sessions.relay_room`): first, as for any training session, the superseded save
    points a lost pod of THIS arm left are removed (`reclaim_arm`), then the session joins the kind's allocator."""
    from stages.depth_merge import concurrent_sessions as CC
    arm = v.arm_of(kind, arm)
    if not getattr(ctx.args, "dry_run", False):
        ctx.evidence["relay_reclaim"] = reclaim_arm(v, kind, arm)
    allowance = int(((DC.design_of(arm, v.design_for(kind, arm)).get("storage") or {}).get("object_allowance") or {})
                    .get("bytes") or 0)
    return CC.relay_room(v.concurrent[kind], arm, ctx.args.run_id, ctx.args.scr, float(ctx.auth.hard_cap_usd),
                         ctx.evidence, allowance_bytes=allowance, dry_run=bool(getattr(ctx.args, "dry_run", False)))


def relay_room(v: Variant, kind: str, arm: str | None, evidence: dict, *,
               resume_from: str | None = None) -> tuple[bool, str]:
    """A build session: what the chain still adds -- its products (less those a takeover holds on the relay) and the
    training session after them (`build_need`). A training session: first the superseded save points a lost pod left
    are removed (SOB1's `reclaim_superseded`, dev-box side), then what the REMAINING rotation adds (`rotation_need`
    from `relay_state`), asked of the relay's live headroom."""
    from aadistill.runtime.hub_capacity import would_accept
    from shared.deployment import MAIN_RELAY
    from stages.single_operator_budget import launch as SL
    tok = Path(os.path.expanduser("~/.cache/huggingface/token"))
    if not tok.is_file():
        return False, "no hub token on the dev box to ask the relay"
    if kind in v.custom:
        need = int(v.custom[kind].relay_need_bytes)
        evidence["relay_need"] = {"need_bytes": need}
        if need <= 0:
            return True, "the session adds nothing to the relay (its evidence comes to the dev box)"
        res = would_accept(MAIN_RELAY, SL.chunks(need), tok.read_text().strip())
        evidence["relay_room"] = str(res)
        return res.accepted, f"the relay would accept the session's {need / GIB:.2f} GiB: {res}"
    sizes = (None if pair_arms(v, kind, arm) else
             checkpoint_bytes(arm=None if v.is_build(kind) else v.arm_of(kind, arm)))
    #: (a custom kind returned above; an unreachable copy of `completion`'s custom branch stood here, removed
    #: 2026-12-12: its names were undefined in this function)
    if v.is_build(kind) and v.build_kinds[kind] == MIX_ARM:
        from stages.depth_merge import mix_driver as MX
        need = MX.relay_need()
        evidence["relay_need"] = need
        res = would_accept(MAIN_RELAY, SL.chunks(need["need_bytes"]), tok.read_text().strip())
        evidence["relay_room"] = str(res)
        return res.accepted, f"the relay would accept the selected initialization and the margin ({need['need_gib']} GiB): {res}"
    if v.is_build(kind):
        #: the WHOLE chain, not the build's products alone: an init built for a training session the relay cannot
        #: hold would wait on storage after its money was spent (storage.py; design storage.chain_rule)
        import tempfile
        from stages.depth_merge import build_driver as BD
        try:
            rec, prev = resume_records(resume_from)
            with BD.bound(v.build_kinds[kind]), tempfile.TemporaryDirectory() as tmp:
                ident = BD.current_identity(Path(tmp))
            need = build_need(ident, rec, prev, relay_present(tok.read_text().strip()), arm=v.build_kinds[kind])
        except Exception as exc:  # noqa: BLE001
            return False, f"what the relay already holds of this build is unknown: {type(exc).__name__}: {exc}"
        evidence["relay_need"] = need
        res = would_accept(MAIN_RELAY, SL.chunks(need["need_bytes"]), tok.read_text().strip())
        evidence["relay_room"] = str(res)
        return res.accepted, (f"the relay would accept what the chain still adds ({need['need_gib']} GiB: its peak "
                              f"{need['remaining_peak_gib']} GiB at {need['peak_at']} with the margin; held on the "
                              f"relay: {need['held'] or 'nothing'}): {res}")
    pa = pair_arms(v, kind, arm)
    if pa:
        needs = {}
        for x in pa:
            before = DC.bind_for(x, v.design_for(kind, x))
            try:
                plan = json.loads((REPO / kind_plan(v, kind, x)).read_text())
                evidence.setdefault("relay_reclaim", {})[x] = SL.reclaim_superseded(
                    x, plan=plan, record=REPO / v.logs / "storage/relay_reclaim.json")
                state = SL.relay_state(x, plan=plan, content=restorable_content(plan))
            finally:
                from stages.single_operator_budget import common as SC
                SC.restore(before)
            needs[x] = training_relay_need(x, plan, state, checkpoint_bytes(arm=x))
        margin = max(int(n["margin_bytes"]) for n in needs.values())
        need = pair_relay_need(needs, margin)
        evidence["relay_need"] = need
        if (need.get("measured") or {}).get("fits") is False:
            return False, (f"the measured object sizes ({need['measured']['peak_bytes']} B at the peak) do not fit the "
                           f"allowance ({need['peak_bytes']} B): the per-object allowance is too small")
        res = would_accept(MAIN_RELAY, SL.chunks(need["need_bytes"]), tok.read_text().strip())
        evidence["relay_room"] = str(res)
        return res.accepted, (f"the pair's rotations need {need['need_gib']} GiB with the relay lock "
                              f"({need['unlocked_need_gib']} GiB without it): {res}")
    arm = v.arm_of(kind, arm)
    before = DC.bind_for(arm, v.design_for(kind, arm))
    try:
        plan = json.loads((REPO / kind_plan(v, kind, arm)).read_text())
        evidence["relay_reclaim"] = SL.reclaim_superseded(arm, plan=plan,
                                                          record=REPO / v.logs / "storage/relay_reclaim.json")
        state = SL.relay_state(arm, plan=plan, content=restorable_content(plan))
    finally:
        from stages.single_operator_budget import common as SC
        SC.restore(before)
    need = training_relay_need(arm, plan, state, sizes)
    evidence["relay_state"], evidence["relay_need"] = state, {k: x for k, x in need.items() if k != "trace"}
    if (need.get("measured") or {}).get("fits") is False:
        return False, (f"the measured object sizes ({need['measured']['peak_bytes']} B at the peak) do not fit the "
                       f"allowance ({need['peak_bytes']} B): the per-object allowance is too small")
    res = would_accept(MAIN_RELAY, SL.chunks(need["need_bytes"]), tok.read_text().strip())
    evidence["relay_room"] = str(res)
    return res.accepted, (f"the remaining rotation needs {need['need_gib']} GiB (its peak {need['peak_bytes'] / GIB:.2f} "
                          f"GiB + the {need['margin_bytes'] / GIB:.2f} GiB margin): {res}")


# ---- the launch ---------------------------------------------------------------------------------------------------

DRIVERS = {"build": "scripts/stages/stage-1/depth_merge/build_driver.py",
           "train": "scripts/stages/stage-1/depth_merge/train_driver.py",
           "pair": "scripts/stages/stage-1/depth_merge/pair_driver.py",
           "mix": "scripts/stages/stage-1/depth_merge/mix_driver.py"}
#: V1-mix's arm: its kind runs the selection driver (`mix_driver`), not the build driver
MIX_ARM = "depth_merge_mix"


def command(v: Variant, launch, kind: str, arm: str | None, ctx, plan) -> str:
    ev, status = SE.evidence_dir(launch, ctx.args.run_id), launch.status()
    resume = (f"--resume {SE.POD_REPO}/{resume_dest(v)}/{Path(launch.relay_inputs[-1].path).name}"
              if launch.relay_inputs and launch.relay_inputs[-1].dest == resume_dest(v) else "")
    sc = getattr(getattr(ctx, "auth", None), "stage_conditions", None) or {}
    py = (f"cd {SE.POD_REPO} && HF_HUB_OFFLINE=1 PYTHONPATH={SE.POD_REPO}/src:{SE.POD_REPO}/scripts:"
          f"{SE.POD_REPO}/scripts/stages/stage-1:{SE.POD_REPO}/scripts/stages/stage-0/calibration_volume "
          "/opt/train/bin/python")
    if kind in v.custom:
        ck = v.custom[kind]
        work = f"/workspace/{v.session_kind}_work"
        deadline = (ctx.evidence or {}).get("billed_window_deadline_utc") if ck.takes_deadline else None
        cmd = (f"{ck.driver} --run-id {shlex.quote(ctx.args.run_id)} --out {ev} --work {work} --status {status} "
               f"--device cuda {ck.driver_args} "
               + (f"--session-deadline-utc {deadline} " if deadline else "") + resume)
    elif v.is_build(kind):
        from stages.depth_merge import build_driver as BD
        b_arm = v.build_kinds[kind]
        work = f"{DC.pod_root('depth_merge')}/build_work" + ("" if b_arm == "depth_merge" else f"_{b_arm}")
        if b_arm == MIX_ARM:
            cmd = (f"{DRIVERS['mix']} --run-id {shlex.quote(ctx.args.run_id)} --out {ev} --work {work} "
                   f"--status {status} --device {BD.BUILD_DEVICE} {resume}")
        else:
            cmd = (f"{DRIVERS['build']} --arm {b_arm} --run-id {shlex.quote(ctx.args.run_id)} --out {ev} "
                   f"--work {work} --status {status} --device {BD.BUILD_DEVICE} {resume}")
    elif pair_arms(v, kind, arm):
        pa = pair_arms(v, kind, arm)
        auth = f"{SE.POD_REPO}/{v.study().authorization_path(ctx.args.run_id)}"
        deadline = (ctx.evidence or {}).get("billed_window_deadline_utc")
        g = kind_grant(v, kind, dry_run=getattr(ctx.args, "dry_run", False), arm=None)
        at = attempt_of(ctx.auth)
        #: the artifact's attempt deadlines per arm (`attempt_budget.pair_attempt_terms`), never the grant's first ones
        hours = ",".join(str(at["unit_deadline_hours"][x] if at is not None else
                             session_terms(v, kind, x, g)["unit_deadline_hours"]) for x in pa)
        rule = (session_terms(v, kind, None, g).get("attempt_rule") or {}).get("pair") or {}
        need = (ctx.evidence or {}).get("relay_need") or {}
        if "peak_bytes" not in need:
            raise SE.AuthorizationError("the pair's relay allowance is unknown (no relay_need in the launch's evidence)")
        rs = resume_on_pod(v, sc.get("resume_from"))
        if rs and set(rs) != set(pa):
            raise SE.AuthorizationError(f"a pair resume names every arm {list(pa)}, the artifact's names {sorted(rs)}")
        cmd = (f"{DRIVERS['pair']} --authorization {auth} --out {ev} --status {status} "
               f"--plans {','.join(kind_plan(v, kind, x) for x in pa)} --unit-deadline-hours {hours} "
               f"--gpus {','.join(str(i) for i in range(len(pa)))} --prefix-root {kind_relay_root(v, kind, pa)} "
               + (f"--session-deadline-utc {deadline} " if deadline else "")
               + f"--vllm-python /opt/vllm/bin/python --attempt {shlex.quote(ctx.args.run_id)} "
               f"--work /workspace/{v.session_kind}_parallel --relay-capacity-bytes {int(need['peak_bytes'])} "
               f"--relay-object-allowance-bytes {int(need.get('object_allowance_bytes') or 0)} "
               + (f"--barrier-timeout-minutes {rule['barrier_timeout_minutes']} "
                  f"--first-ready-timeout-minutes {rule['first_ready_timeout_minutes']} " if rule else "")
               + (f"--resume {','.join(f'{x}={rs[x]}' for x in pa)}" if rs else ""))
    else:
        arm = v.arm_of(kind, arm)
        auth = f"{SE.POD_REPO}/{v.study().authorization_path(ctx.args.run_id)}"
        deadline = (ctx.evidence or {}).get("billed_window_deadline_utc")
        at = attempt_of(ctx.auth)
        #: the artifact's own attempt deadline when it binds one (`attempt_budget`), else the grant's
        hours = (at["unit_deadline_hours"] if at is not None else
                 session_terms(v, kind, arm, kind_grant(v, kind, dry_run=getattr(ctx.args, "dry_run", False),
                                                        arm=arm))["unit_deadline_hours"])
        #: an arm of a pair kind resumed alone keeps the pair's byte ledger rule (`parallel_units.RelayLedger`)
        need = (ctx.evidence or {}).get("relay_need") or {}
        if kind in v.concurrent and not need.get("allocated"):
            raise SE.AuthorizationError(f"{kind} runs beside other sessions: its pod's relay ledger needs the "
                                        "allocator's terms (no allocated relay_need in the launch's evidence)")
        cap = (f"--relay-capacity-bytes {int(need['peak_bytes'])} "
               f"--relay-object-allowance-bytes {int(need.get('object_allowance_bytes') or 0)} "
               if (kind in v.pair_kinds or kind in v.concurrent) and "peak_bytes" in need else "")
        if kind in v.concurrent and v.concurrent[kind].final_room_wait_s is not None:
            #: a final waits for the allocator's one slot as long as another unit's swap may hold it
            cap += f"--final-room-wait-seconds {int(v.concurrent[kind].final_room_wait_s())} "
        cmd = (f"{DRIVERS['train']} --authorization {auth} --out {ev} --status {status} --plan {kind_plan(v, kind, arm)} "
               f"--prefix-root {kind_relay_root(v, kind, (arm,))} --unit-deadline-hours {hours} "
               + (f"--session-deadline-utc {deadline} " if deadline else "") + cap
               + f"--vllm-python /opt/vllm/bin/python --attempt {shlex.quote(ctx.args.run_id)} {resume}")
    return (f"mkdir -p {ev} && {py} {cmd.strip()}; "
            f"grep -qE 'MARKER:(ALL_DONE|RUN_FAILED)' {status} || "
            f"echo \"$(date -u +%Y-%m-%dT%H:%M:%SZ) MARKER:RUN_FAILED\" >> {status}")


def resume_dest(v: Variant) -> str:
    return f"artifacts/{v.logs.relative_to('logs')}/resume"


def relay_transfer(v: Variant) -> str:
    return f"transfer/{v.plan_id.replace('.', '_')}"


def parse_resume(spec: str | None) -> dict:
    """``--resume-from``: one archive ``<path>@<sha256>`` (key None), or a pair's archives, one per arm,
    ``<arm>=<path>@<sha256>,<arm>=<path>@<sha256>``."""
    if not spec:
        return {}
    if "=" not in spec.split("@", 1)[0]:
        return {None: spec}
    out = {}
    for part in spec.split(","):
        arm, _, one = part.partition("=")
        if not arm or not one or arm in out:
            raise SE.AuthorizationError(f"--resume-from {spec!r} is not <arm>=<path>@<sha256>,...")
        out[arm] = one
    return out


def resume_input(v: Variant, spec: str | None):
    from aadistill.infrastructure.session import RelayInput
    from shared.deployment import MAIN_RELAY
    out = []
    for one in parse_resume(spec).values():
        path, _, sha = one.partition("@")
        if not path.startswith(relay_transfer(v) + "/") or len(sha) != 64:
            raise SE.AuthorizationError(f"--resume-from {one!r} is not <{relay_transfer(v)}/...>@<sha256>")
        out.append(RelayInput(path=path, repo=MAIN_RELAY, dest=resume_dest(v), sha256=sha))
    if len({Path(x.path).name for x in out}) != len(out):
        raise SE.AuthorizationError(f"--resume-from {spec!r}: two archives with one file name")
    return tuple(out)


def resume_on_pod(v: Variant, spec: str | None) -> dict:
    """Each archive's path on the pod (where its relay input lands), keyed like `parse_resume`."""
    return {k: f"{SE.POD_REPO}/{resume_dest(v)}/{Path(one.partition('@')[0]).name}"
            for k, one in parse_resume(spec).items()}


def driver_minutes(v: Variant, kind: str, arm: str | None) -> float:
    try:
        g = kind_grant(v, kind, arm=arm)
    except SE.AuthorizationError:
        prop = REPO / v.proposal_path(kind)
        if not prop.is_file():
            raise SE.AuthorizationError(f"{kind} has no grant and no proposal ({v.proposal_path(kind)}): nothing to "
                                        "launch") from None
        g = json.loads(prop.read_text())
    return float(session_terms(v, kind, arm, g)["driver_minutes"])


def launch_spec(v: Variant, authorization: type, kind: str, minutes: float = 0.0, resume_from: str | None = None,
                arm: str | None = None) -> SE.Launch:
    from aadistill.infrastructure.session import LocalAsset
    from stages.reasoning_inheritance import launch as RIL
    d = DC.design()
    if kind not in v.kinds:
        raise SE.AuthorizationError(f"kind {kind!r} is not one of {list(v.kinds)}")

    def asset(path: str) -> LocalAsset:
        return LocalAsset(repo_path=path, dest_name=Path(path).name, install_to=str(Path(path).parent))
    disk_gb, teacher = 150, (d["teacher"]["model"], d["teacher"]["revision"])
    if kind in v.custom:
        ck = v.custom[kind]
        assets, relay, driver, desc = tuple(asset(a) for a in ck.local_assets), (), ck.driver, ck.description
        disk_gb, teacher = int(ck.disk_gb), tuple(ck.teacher)
    elif v.is_build(kind):
        assets = (asset("artifacts/stages/stage-2/teacher_modes/calibration_v3"),
                  asset("artifacts/stages/stage-2/teacher_modes/state_eval_hybrid_v3"))
        relay, driver = (), DRIVERS["build"]
        desc = ("DMR1-M build: the alpha-merged initialization from the teacher" if v.build_kinds[kind] == "depth_merge"
                else "V1-mix: Keep / Alpha / Delta chosen span by span by the whole model's KL to the teacher"
                if v.build_kinds[kind] == MIX_ARM
                else f"DMR1-M build of {v.build_kinds[kind]} (v1-new): the separate runs merged, V1's spans reused")
    else:
        from stages.teacher_modes import token_matched_phase as TM
        assets = (asset("artifacts/stages/stage-3/eval/battery_v2"),)
        relay = TM.stage3_relay_inputs("train_sr_mix")                   #: the A-MIX pack, at hub speed
        from stages.depth_merge import plan as PL
        pa = pair_arms(v, kind, arm)
        if pa:
            #: one container disk per arm (each its init, its save-point rotation, its final and its evaluations),
            #: unless the kind registers its pod's measured need (``pair_disk_gb``)
            disk_gb = int(v.pair_disk_gb.get(kind, 150 * len(pa)))
            desc, driver = (f"{v.key}: {', '.join(pa)} trained together on one pod, one GPU each, released at once "
                            "(SOB1's depth recipe) and evaluated at 8,192 tokens", DRIVERS["pair"])
        else:
            arm = v.arm_of(kind, arm)
            n = len(PL.seeds_of(DC.design_of(arm, v.design_for(kind, arm)), arm))
            seeds = {1: "one seed", 2: "two seeds"}.get(n, f"{n} seeds")
            desc, driver = (f"{v.key}: {arm}'s {seeds} trained (SOB1's depth recipe) and evaluated at 8,192 tokens",
                            DRIVERS["train"])
    relay += resume_input(v, resume_from)
    admission = v.custom[kind].host_admission if kind in v.custom else None
    launch = SE.Launch(
        host_admission=admission,
        accounted_resources=((lambda: __import__("stages.depth_merge.concurrent_sessions", fromlist=["x"]).accounted_pods(
            v.concurrent[kind], v.arm_of(kind, arm))) if kind in v.concurrent and arm is not None else None),
        session_kind=v.session_kind, authorization=authorization, teacher_model=teacher[0],
        teacher_revision=teacher[1], kind=kind, local_assets=assets, disk_gb=disk_gb, relay_inputs=relay,
        driver=driver, extra_prechecks=gates(v, arm),
        validation_minutes=float(minutes or driver_minutes(v, kind, arm)), setup_minutes=25.0,
        contingency_fraction=0.05, description=desc, artifact_spec=v.artifact_spec,
        teardown_note=("delete the pod, verify from the provider that it is gone, STOP; every finished file is on the "
                       "dev box, every weight on the relay; nothing stays on the provider"))
    return dataclasses.replace(launch, command=functools.partial(command, v, launch, kind, arm),
                               on_poll=RIL.secure_incremental(launch), products_secured=RIL.products_secured(launch),
                               completion_check=functools.partial(completion, v, kind, arm))


# ---- closeout: the session's completion ($0, dev box) -------------------------------------------------------------

def completion(v: Variant, kind: str, arm: str | None, run_id: str, scr: Path, *, root: Path = REPO,
               lfs_sha=None) -> dict:
    """`_completion`; a concurrent kind's run then leaves the kind's allocator whatever the completion found or
    raised (`concurrent_sessions.end`: its slot released only once the run created nothing or the provider confirms its pod
    gone, and the relay shows it within its base)."""
    if kind not in v.concurrent or arm is None:
        return _completion(v, kind, arm, run_id, scr, root=root, lfs_sha=lfs_sha)
    from stages.depth_merge import concurrent_sessions as CC
    try:
        return _completion(v, kind, arm, run_id, scr, root=root, lfs_sha=lfs_sha)
    finally:
        CC.leave(v.concurrent[kind], v.arm_of(kind, arm), run_id, Path(root) / v.study().run_dir(run_id))


def _completion(v: Variant, kind: str, arm: str | None, run_id: str, scr: Path, *, root: Path = REPO,
                lfs_sha=None) -> dict:
    """A build session: the init record durable on the secured copy under this tree's identity of the build's
    products (`build_driver.durable_init`, `build_driver.current_identity`). A training
    session: each seed's final and its sets in both modes complete against it (`completion.session`, SOB1's chain
    bound to the arm's design) and every final at its placement (`single_operator_budget.launch.retain`). Writes
    ``runs/<run_id>/closeout/session_completion.json``."""
    from stages.depth_merge import build_driver as BD
    out = Path(scr) / "store" / "out"
    unfinished: dict = {}
    doc: dict = {"schema": "aadistill.dmr1.session_completion/v1", "run_id": run_id, "kind": kind, "arm": arm,
                 "scr": str(scr)}
    if kind in v.custom:
        doc["build_arm"] = v.custom[kind].arm
        unfinished.update(v.custom[kind].completion(out) if out.is_dir() else {"evidence": f"no secured evidence at {out}"})
        doc["report"] = str(out / "report.json")
    elif v.is_build(kind) and v.build_kinds[kind] == MIX_ARM:
        from stages.depth_merge import mix_driver as MX
        doc["build_arm"] = MIX_ARM
        unfinished.update(MX.completion_problems(out))
        doc["selection_record"] = str(out / MX.ARM / "records/selection.json")
    elif v.is_build(kind):
        import tempfile
        with BD.bound(v.build_kinds[kind]):
            with tempfile.TemporaryDirectory() as tmp:      #: this tree's identity of the build's products ($0, CPU)
                ident = BD.current_identity(Path(tmp))
            rec = BD.durable_init(out, ident) if out.is_dir() else None
            if rec is None:
                p = out / BD.ARM / "init_record.json"
                unfinished["init"] = BD.product_problems(json.loads(p.read_text()) if p.is_file() else None, ident)
            doc["init_record"] = None if rec is None else str((out / BD.ARM / "init_record.json"))
            doc["build_arm"] = BD.ARM
    elif pair_arms(v, kind, arm):
        #: each arm closed out on its own evidence (``out/<arm>``, its child's), exactly as a single-arm session: an
        #: arm that finished keeps its finals record COMPLETE whatever the other arm's state
        doc["arms"] = {}
        for x in pair_arms(v, kind, arm):
            part, bad = _train_completion(v, kind, x, run_id, scr, out / x, root, lfs_sha)
            doc["arms"][x] = {**part, "status": "COMPLETE" if not bad else "INCOMPLETE", "unfinished": bad}
            if bad:
                unfinished[x] = bad
    else:
        arm = v.arm_of(kind, arm)
        part, bad = _train_completion(v, kind, arm, run_id, scr, out, root, lfs_sha)
        doc.update(part)
        unfinished.update(bad)
    doc.update(status="COMPLETE" if not unfinished else "INCOMPLETE", unfinished=unfinished,
               checked_utc=__import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()))
    dest = Path(root) / v.study().run_dir(run_id) / "closeout/session_completion.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    return {"status": doc["status"], "unfinished": sorted(unfinished),
            "record": str(dest.relative_to(root)) if dest.is_relative_to(root) else str(dest)}


def _train_completion(v: Variant, kind: str, arm: str, run_id: str, scr: Path, out: Path, root: Path,
                      lfs_sha) -> tuple[dict, dict]:
    """One arm's closeout of a training session: each seed's final and its sets in both modes complete against it
    (`completion.session`, SOB1's chain bound to the arm's design) and every final at its placement
    (`single_operator_budget.launch.retain`). Returns (the record's part, what is unfinished)."""
    from stages.single_operator_budget import common as SC
    from stages.single_operator_budget import completion as CP
    from stages.single_operator_budget import launch as SL
    unfinished: dict = {}
    before = DC.bind_for(arm, v.design_for(kind, arm))
    try:
        plan = json.loads((root / kind_plan(v, kind, arm)).read_text())
        ses = CP.session(out, arm, plan=plan) if out.is_dir() else None
        if ses is None:
            unfinished["evidence"] = f"no secured evidence at {out}"
        else:
            bad_f = {u: f["problems"] for u, f in ses["finals"].items() if f["problems"]}
            bad_s = {k: x["problems"] for k, x in ses["sets"].items() if not x["complete"]}
            unfinished.update({k: x for k, x in (("finals", bad_f), ("sets", bad_s), ("modes", ses["modes"])) if x})
        ret = SL.retain(kind, run_id, Path(scr), arm=arm, out=out,
                        record=root / finals_record(v, kind, arm).relative_to(REPO), lfs_sha=lfs_sha)
        if ret["status"] != "COMPLETE":
            unfinished["final_retention"] = ret["missing"]
        part = {"session": ses, "final_placement": SC.final_placement(arm),
                "final_retention": {"status": ret["status"], "missing": ret["missing"]}}
    finally:
        SC.restore(before)
    return part, unfinished


def resume_manifest(v: Variant, kind: str | None, arm: str | None, root: Path, run_id: str, *,
                    plan_file: Path | None = None) -> dict:
    """What an archive of ``root`` is (written into it as `RESUME_MANIFEST`): the source session, the arm, the plan
    (path and sha256: it binds the init), the pair's release of the arm, and every file's sha256."""
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    files = {str(p.relative_to(root)): R.sha256_file(p) for p in sorted(Path(root).rglob("*"))
             if p.is_file() and not TD.is_live(p.relative_to(root)) and not p.name.startswith(".")
             and p.name != RESUME_MANIFEST}
    plan = Path(plan_file) if plan_file is not None else (
        (REPO / kind_plan(v, kind, arm)) if kind in v.train_kinds and arm else None)
    return {"schema": "aadistill.dmr1.resume_manifest/v1", "source_run": run_id, "kind": kind, "arm": arm,
            "plan": None if plan is None else {"path": _rel(plan), "sha256": R.sha256_file(plan)},
            "pair_release": pair_release_of(root) if kind in v.pair_kinds else None, "files_sha256": files}


def stage_resume(v: Variant, run_id: str, src_scr: Path, *, kind: str | None = None, arm: str | None = None,
                 plan_files: dict | None = None) -> str:
    """The resume archive(s) to the relay's transfer area; prints the ``--resume-from`` spec. A pair session's
    evidence (``store/out/pair.json``) gives ONE archive per arm (or the named ``arm``'s), each re-rooted at that arm's
    own evidence so a single-arm or pair takeover finds ``<unit>/savepoints.json`` where it reads it, each with its
    manifest (`resume_manifest`); the spec is ``<arm>=<path>@<sha256>,...`` for a pair, ``<path>@<sha256>`` for one."""
    from stages.teacher_parent_initialization import launch as TL
    from stages.teacher_parent_initialization import relay as R
    out = Path(src_scr) / "store" / "out"
    pair = out / "pair.json"
    if pair.is_file():
        arms = [arm] if arm else sorted(json.loads(pair.read_text())["arms"])
        roots = {x: out / x for x in arms}
    else:
        roots = {arm: out}
    specs = {}
    for x, root in roots.items():
        tgz = Path(src_scr) / (f"resume_{run_id}_{x}.tgz" if pair.is_file() else f"resume_{run_id}.tgz")
        TL.resume_archive(Path(src_scr), tgz, out=root, manifest=resume_manifest(
            v, kind, x, root, run_id, plan_file=(plan_files or {}).get(x)))
        sha = R.sha256_file(tgz)
        rec = R.run_online("put", {"files": {tgz.name: str(tgz)}, "prefix": f"{relay_transfer(v)}/{run_id}",
                                   "message": f"{v.key} {run_id}: resume archive", "scratch": str(src_scr)},
                           timeout_s=3600)
        if not rec.get("verified"):
            raise SE.AuthorizationError(f"the resume archive did not verify on the relay: {str(rec)[:400]}")
        specs[x] = f"{relay_transfer(v)}/{run_id}/{tgz.name}@{sha}"
    if pair.is_file() and arm is None:
        return ",".join(f"{x}={sp}" for x, sp in specs.items())
    return next(iter(specs.values()))


# ---- the CLI ------------------------------------------------------------------------------------------------------

def _pop(argv: list[str], flag: str) -> tuple[list[str], str | None]:
    if flag in argv:
        i = argv.index(flag)
        val = argv[i + 1] if i + 1 < len(argv) else None
        return argv[:i] + argv[i + 2:], val
    return argv, None


def run_identity(v: Variant, run_id: str | None) -> dict:
    """The kind and arm a run's own authorization names (``runs/<run_id>/governance/authorization.json ::
    stage_conditions``); {} when the run has no authorization."""
    if not run_id:
        return {}
    p = v.study().run_dir(run_id) / "governance/authorization.json"
    if not p.is_file():
        return {}
    sc = json.loads(p.read_text()).get("stage_conditions") or {}
    return {k: sc[k] for k in ("kind", "arm") if sc.get(k)}


def main(v: Variant, authorization: type, argv=None, *, description: str = "") -> int:
    import argparse
    st = v.study()
    argv = list(sys.argv[1:] if argv is None else argv)
    argv, kind = _pop(argv, "--kind")
    argv, minutes = _pop(argv, "--minutes")
    argv, resume = _pop(argv, "--resume-from")
    argv, arm = _pop(argv, "--arm")
    if argv and argv[0] == "closeout":
        #: a record about a run takes the run's kind and arm from the run's own authorization, never from the study's
        #: first kind (logs/experiences/stage-1/records/closeout-takes-the-kind-from-the-command-line.md)
        own = run_identity(v, _pop(argv[1:], "--run-id")[1])
        clash = {k: (x, own[k]) for k, x in (("kind", kind), ("arm", arm)) if x and own.get(k) and x != own[k]}
        if clash:
            print(f"REFUSED at $0: the command line disagrees with the run's authorization (given, authorized): {clash}")
            return 11
        kind, arm = kind or own.get("kind"), arm or own.get("arm")
    kind = kind or v.kinds[0]
    if argv and argv[0] == "budget":
        try:
            out = budget(v, kind, arm, authorization=authorization, resume=resume)
        except SE.AuthorizationError as exc:
            print(f"REFUSED at $0: {exc}")
            return 11
        print(json.dumps(out, indent=1, default=str))
        return 0 if out["fundable"] else 11
    if argv and argv[0] == "stage-resume":
        ap = argparse.ArgumentParser(prog=f"{v.key} stage-resume")
        ap.add_argument("--run-id", required=True)
        ap.add_argument("--from", dest="src", required=True)
        a = ap.parse_args(argv[1:])
        archive = stage_resume(v, a.run_id, Path(a.src), kind=kind, arm=arm)
        if kind in v.train_kinds:
            #: what each archive's evidence holds, for `issue` to price the attempt that takes it over
            pair = (Path(a.src) / "store/out/pair.json").is_file()
            for x, one in parse_resume(archive).items():
                x = x or arm or v.arm_of(kind, arm)
                root = Path(a.src) / "store/out" / x if pair else None
                print(f"resume record: {write_resume_record(v, kind, x, one, a.run_id, Path(a.src), root=root)}",
                      file=sys.stderr)
        print(archive)
        return 0
    if argv and argv[0] in ("issue", "launch"):
        try:
            SE.require_open(st)
            SE.require_kind_open(st, kind)
        except SE.AuthorizationError as exc:
            print(f"REFUSED at $0: {exc}")
            return 11
    if argv and argv[0] in ("issue", "launch") and kind in v.train_kinds:
        try:
            g0 = kind_grant(v, kind, dry_run="--dry-run" in argv, arm=arm)
        except SE.AuthorizationError:
            g0 = None                                   #: the issue path reports the missing grant itself
        bad = grant_scope_problems(v, kind, arm, g0) if g0 else []
        if bad:
            print(f"REFUSED at $0: the grant does not fund this session: {bad}\nNo provider resource was created.")
            return 11
    if argv and argv[0] == "launch" and kind in v.train_kinds:
        def val(flag):
            return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None
        path = val("--authorization") or (str(REPO / st.authorization_path(val("--run-id"))) if val("--run-id") else None)
        sc = json.loads(Path(path).read_text()).get("stage_conditions") if path and Path(path).is_file() else None
        bad = arm_binding_problems(v, sc or {}, v.arm_of(kind, arm)) if sc is not None else []
        if bad:
            print(f"REFUSED at $0: the artifact does not fund the plan this launch would run: {bad}\n"
                  "No provider resource was created.")
            return 11
        at = json.loads(sc["attempt_terms"]) if sc and sc.get("attempt_terms") else None
        if at is None and sc is not None:
            try:
                need_rule = attempt_rule(v, kind, arm, kind_grant(v, kind, dry_run="--dry-run" in argv, arm=arm))
            except SE.AuthorizationError:
                need_rule = None
            if need_rule is not None:
                print("REFUSED at $0: the kind's grant gives an attempt rule and the artifact binds no attempt terms "
                      "(issue computes them)\nNo provider resource was created.")
                return 11
        if at is not None:
            #: the attempt runs the minutes and takes over the archive it was issued with (`attempt_budget`)
            if minutes is not None and abs(float(minutes) - float(at["driver_minutes"])) > 1e-9:
                print(f"REFUSED at $0: --minutes {minutes} is not the artifact's attempt "
                      f"({at['driver_minutes']} driver minutes)\nNo provider resource was created.")
                return 11
            if (resume or "") != (sc.get("resume_from") or ""):
                print(f"REFUSED at $0: --resume-from {resume or '(none)'} is not the archive the artifact's attempt "
                      f"was priced on ({sc.get('resume_from') or '(none)'})\nNo provider resource was created.")
                return 11
            minutes = str(at["driver_minutes"])
    if argv and argv[0] == "grant":
        ap = argparse.ArgumentParser(prog=f"{v.key} grant --kind {kind}")
        ap.add_argument("--decision", required=True)
        ap.add_argument("--granted-by", required=True)
        ap.add_argument("--arms", default=None, help="comma-separated: grant only these arms of the proposal")
        ap.add_argument("--project-cap-usd", type=float, default=None, help="the project cap the decision sets")
        ap.add_argument("--proposal", default=None,
                        help="an arm's own proposal: grant that arm into the kind's EXISTING grant file "
                             "(arm_grants.<arm>, SE.write_arm_grant); needs exactly one --arms")
        ap.add_argument("--ceiling-usd", type=float, default=None,
                        help="with --proposal: the decision's cumulative ceiling for every attempt of the arm")
        a = ap.parse_args(argv[1:])
        arms = tuple(x for x in (a.arms or "").split(",") if x) or None
        if arms:
            for x in arms:
                v.arm_of(kind, x)
        if a.proposal:
            if not arms or len(arms) != 1:
                print("REFUSED at $0: --proposal grants exactly one arm (--arms <arm>)")
                return 11
            print(SE.write_arm_grant(st, kind=kind, arm=arms[0], proposal=a.proposal, decision=a.decision,
                                     granted_by=a.granted_by, ceiling_usd=a.ceiling_usd,
                                     project_cap_usd=a.project_cap_usd, bindings=grant_bindings(v, kind, arms)))
            return 0
        print(SE.write_grant(st, decision=a.decision, granted_by=a.granted_by, kind=kind, arms=arms,
                             project_cap_usd=a.project_cap_usd,
                             bindings=grant_bindings(v, kind, arms) if arms else None))
        return 0
    if argv and argv[0] == "issue":
        from stages.reasoning_inheritance.layer_merge_launch import reserve_problems
        ap = argparse.ArgumentParser(prog=f"{v.key} issue")
        ap.add_argument("--run-id", required=True)
        ap.add_argument("--expected-usd", type=float, required=True)
        ap.add_argument("--hard-cap-usd", type=float, required=True)
        ap.add_argument("--dry-run", action="store_true")
        ap.add_argument("--out", default=None)
        ap.add_argument("--note", default="")
        x = ap.parse_args(argv[1:])
        try:
            a_ = v.arm_of(kind, arm)
            g = kind_grant(v, kind, dry_run=x.dry_run, arm=a_)
            cap = session_terms(v, kind, a_, g).get("per_session_hard_cap_usd")
            if cap is None:
                raise SE.AuthorizationError(f"{g['_source']} names no cap for the {kind} kind")
            if x.hard_cap_usd > float(cap) + 1e-9:
                raise SE.AuthorizationError(f"${x.hard_cap_usd} exceeds the {kind} cap ${cap}")
            env_, pos_ = SE.envelope(st, g, REPO, kind), SE.live_position(REPO, expect_pods=expected_pods(v, kind, a_))
            #: the kind's own pre-issue checks, on THIS attempt: its arm, cap, resume, grant, envelope and position
            ready = (v.issue_checks[kind](a_, {"hard_cap_usd": x.hard_cap_usd, "resume": resume, "grant": g,
                                               "envelope": env_, "position": pos_})
                     if kind in v.issue_checks else None)
            if ready is not None and not ready["ok"]:
                raise SE.AuthorizationError(f"the {kind} pre-issue checks refuse: {ready['problems']}")
            bad = reserve_problems(x.hard_cap_usd, g, env_, pos_)
            if bad:
                raise SE.AuthorizationError("; ".join(bad))
            #: an arm with an attempt rule: this attempt's minutes, training deadline and caps from what is left now
            at = attempt(v, authorization, kind, a_, hard_cap_usd=x.hard_cap_usd, resume=resume, g=g, env=env_,
                         pos=pos_)
            path = SE.issue(st, x.run_id, expected_usd=x.expected_usd, hard_cap_usd=x.hard_cap_usd, dry_run=x.dry_run,
                            out=Path(x.out) if x.out else None, note=x.note, kind=kind,
                            expect_pods=expected_pods(v, kind, a_),
                            conditions={**kind_conditions(v, kind, arm=a_), "resume_from": resume or "",
                                        **({"attempt_terms": json.dumps(at, sort_keys=True, allow_nan=False)}
                                           if at is not None else {})})
            if ready is not None:                       #: the checks this artifact was issued on, beside it
                Path(path).with_name("readiness.json").write_text(json.dumps(ready, indent=1, ensure_ascii=False) + "\n")
        except (SE.AuthorizationError, AB.NoFeasibleAttempt, OSError, KeyError) as exc:
            print(f"REFUSED at $0: {exc}")
            return 11
        print(path)
        return 0
    return SE.cli(st, lambda: launch_spec(v, authorization, kind, float(minutes or 0.0), resume, arm), argv, gpu=GPU,
                  description=description)
