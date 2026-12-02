"""Rehearsal of the characterization continuation: every way it must refuse.

The continuation session spends money on one thing — characterizing two controls
it did not train — so the load-bearing property is that an imported artifact
which is not the permanent control is rejected *before* any measurement is bound
to it.

    wrong imported weights hash          -> import refused
    wrong control_binding                -> import refused
    missing material evidence            -> import refused, field named
    attestation mismatch                 -> characterization refused
    v2 tool smoke failure                -> stop before the controls
    normal success path                  -> through collection and teardown

The happy path runs against the **real** permanent controls where they are
staged, so the gate is exercised on the artifacts it will actually admit rather
than on a fixture built to satisfy it.
"""

from __future__ import annotations

import os
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "src"))

from stages.recovery_continuation.plan import CONTINUATION_AUTHORIZATION, CONTINUATION_PLAN_V1, CONTINUATION_SCOPE, IMPORT_REQUIRED_FIELDS, ControlImportError, continuation_manifest, import_permanent_control  # noqa: E402
from aadistill.initialization.planning.recovery import EquivalenceRule, FeasibilityRule  # noqa: E402
from aadistill.initialization.planning.recovery import RecoveryAdmissionError  # noqa: E402

RECORDS = REPO / "logs/stages/stage-1/phase_a/results/autoinit_permanent_controls"
# Located through `$HOME`, not hardcoded: the C1 CPU-test contract runs pytest
# under a fresh empty HOME so host-local state is invisible on BOTH machines.
# An absolute literal is immune to that, which is what let host-local cases run
# in the launch-bound diagnostic and skip on the pod. On the real dev box this
# resolves identically. Precedent: verify_c1_scoring_equivalence.EVIDENCE_ROOTS.
STAGED = Path.home() / "aad-artifacts/autoinit"
CONTROLS = ("preflight_ctl_r0860k_sa", "preflight_ctl_r0860k_sb")

have_controls = pytest.mark.skipif(
    not (STAGED / CONTROLS[0] / "step_001023/model/model.safetensors").is_file(),
    reason="the permanent controls are local artifacts, not tracked in git")


def staged(name: str) -> Path:
    return STAGED / name / "step_001023/model"


def evidence_dir(tmp_path: Path, name: str) -> Path:
    d = tmp_path / f"evidence_{name}"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(RECORDS / f"{name}_run_manifest.json", d / "run_manifest.json")
    shutil.copy(RECORDS / f"{name}_run_completion.json", d / "run_completion.json")
    return d


def record_copy(tmp_path: Path, name: str, **edits) -> Path:
    record = json.loads((RECORDS / f"{name}_probe_identity.json").read_text())
    for dotted, value in edits.items():
        target, _, leaf = dotted.rpartition(".")
        node = record
        for part in filter(None, target.split(".")):
            node = node[part]
        if value is _DELETE:
            node.pop(leaf, None)
        else:
            node[leaf] = value
    path = tmp_path / f"{name}_record.json"
    path.write_text(json.dumps(record, indent=2))
    return path


class _Delete:
    pass


_DELETE = _Delete()


# --- the success path -------------------------------------------------------


@have_controls
def test_the_real_permanent_controls_import(tmp_path):
    """The gate admits exactly what it should, on the real artifacts."""
    for name, seed in zip(CONTROLS, (20260726, 20260801)):
        imported = import_permanent_control(
            name, record_path=RECORDS / f"{name}_probe_identity.json",
            checkpoint_dir=staged(name),
            run_evidence_dir=evidence_dir(tmp_path, name),
            repo_root=REPO, strict=True)
        assert imported.seed == seed
        assert imported.reconstructed_from_run_evidence, (
            "the protocol must be re-derived from the run's own evidence, not "
            "taken from the record")
        reconstruction = imported.evidence["reconstruction"]
        assert reconstruction["fingerprint"] == imported.observed_protocol_fingerprint
        assert reconstruction["missing_fields"] == []
        assert reconstruction["step_accounting"]["completed_all_steps"] is True
        assert reconstruction["pack_recomputed"].startswith("6f324cb0")
        assert imported.weights_sha256 == \
            imported.control_binding["checkpoint_weights_sha256"]
    # Both controls share one protocol and differ only by seed — the
    # single-variable structure Phase A needs, re-established on import.
    a, b = (import_permanent_control(
        n, record_path=RECORDS / f"{n}_probe_identity.json",
        checkpoint_dir=staged(n), run_evidence_dir=evidence_dir(tmp_path, n),
        repo_root=REPO, strict=True) for n in CONTROLS)
    assert a.observed_protocol_fingerprint == b.observed_protocol_fingerprint
    assert a.seed != b.seed and a.probe_id != b.probe_id
    assert a.initialization_artifact_digest == b.initialization_artifact_digest


# --- 1. wrong imported weights ----------------------------------------------


@have_controls
def test_wrong_imported_weights_hash_is_refused(tmp_path):
    name = CONTROLS[0]
    record = record_copy(tmp_path, name, weights_sha256="0" * 64)
    with pytest.raises(ControlImportError, match="not the same checkpoint"):
        import_permanent_control(name, record_path=record,
                                 checkpoint_dir=staged(name),
                                 run_evidence_dir=evidence_dir(tmp_path, name),
                                 repo_root=REPO, strict=True)


@have_controls
def test_a_checkpoint_that_is_not_there_is_refused(tmp_path):
    with pytest.raises(ControlImportError, match="nothing was staged"):
        import_permanent_control(
            CONTROLS[0], record_path=RECORDS / f"{CONTROLS[0]}_probe_identity.json",
            checkpoint_dir=tmp_path / "absent", repo_root=REPO, strict=True)


# --- 2. wrong control_binding -----------------------------------------------


@have_controls
def test_a_control_binding_that_disagrees_is_refused(tmp_path):
    name = CONTROLS[0]
    for edit, expect in (
        ({"control_binding.checkpoint_weights_sha256": "1" * 64},
         "not the ones the binding was issued for"),
        ({"control_binding.probe_id": "2" * 64},
         "disagrees with the recorded probe id"),
    ):
        record = record_copy(tmp_path, name, **edit)
        with pytest.raises(ControlImportError, match=expect):
            import_permanent_control(name, record_path=record,
                                     checkpoint_dir=staged(name),
                                     run_evidence_dir=evidence_dir(tmp_path, name),
                                     repo_root=REPO, strict=True)


@have_controls
def test_two_copies_of_the_fingerprint_must_agree(tmp_path):
    """The record states it twice; a record that contradicts itself is not one."""
    name = CONTROLS[0]
    record = record_copy(tmp_path, name,
                         **{"control_binding.observed_protocol_fingerprint": "3" * 64})
    with pytest.raises(ControlImportError, match="disagree"):
        import_permanent_control(name, record_path=record,
                                 checkpoint_dir=staged(name),
                                 run_evidence_dir=evidence_dir(tmp_path, name),
                                 repo_root=REPO, strict=True)


# --- 3. missing material evidence -------------------------------------------


@have_controls
def test_missing_material_evidence_is_refused_and_named(tmp_path):
    name = CONTROLS[0]
    for dotted, field in (("weights_sha256", "weights_sha256"),
                          ("probe_id", "probe_id"),
                          ("seed", "seed"),
                          ("initialization_artifact_digest",
                           "initialization_artifact_digest"),
                          ("control_binding", "control_binding")):
        record = record_copy(tmp_path, name, **{dotted: _DELETE})
        with pytest.raises(ControlImportError, match=field):
            import_permanent_control(name, record_path=record,
                                     checkpoint_dir=staged(name),
                                     run_evidence_dir=evidence_dir(tmp_path, name),
                                     repo_root=REPO, strict=True)


@have_controls
def test_no_run_evidence_is_refused_in_strict_mode(tmp_path):
    """A sidecar summary is not evidence that a protocol was executed."""
    name = CONTROLS[0]
    with pytest.raises(ControlImportError, match="could not be re-derived"):
        import_permanent_control(
            name, record_path=RECORDS / f"{name}_probe_identity.json",
            checkpoint_dir=staged(name), run_evidence_dir=None,
            repo_root=REPO, strict=True)


@have_controls
def test_run_evidence_that_reconstructs_a_different_protocol_is_refused(tmp_path):
    name = CONTROLS[0]
    evidence = evidence_dir(tmp_path, name)
    manifest = json.loads((evidence / "run_manifest.json").read_text())
    manifest["execution"]["optimizer_defaults"]["lr"] = 9e-9
    manifest["config"]["optim"]["lr"] = 9e-9
    (evidence / "run_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ControlImportError, match="reconstructs protocol"):
        import_permanent_control(
            name, record_path=RECORDS / f"{name}_probe_identity.json",
            checkpoint_dir=staged(name), run_evidence_dir=evidence,
            repo_root=REPO, strict=True)


@have_controls
def test_a_control_that_never_verified_cannot_be_imported(tmp_path):
    name = CONTROLS[0]
    record = record_copy(tmp_path, name, protocol_verified=False)
    with pytest.raises(ControlImportError, match="protocol_verified is false"):
        import_permanent_control(name, record_path=record,
                                 checkpoint_dir=staged(name),
                                 run_evidence_dir=evidence_dir(tmp_path, name),
                                 repo_root=REPO, strict=True)


# --- 4/5. the plan's own gating ---------------------------------------------


def test_the_continuation_plan_orders_the_gates_and_blocks_on_them():
    stages = {s.stage: s for s in CONTINUATION_PLAN_V1.stages}
    assert [stages[i].name for i in range(4)] == [
        "import the permanent controls",
        "current evaluation attestation",
        "v2 tool and RAG generation smoke",
        "characterize the imported controls"]
    # Import, attestation and smoke all block; characterization does not, so a
    # scoring failure cannot retroactively invalidate what came before it.
    assert all(stages[i].blocking for i in (0, 1, 2))
    assert stages[3].blocking is False

    # An attestation failure stops before the smoke and before characterization.
    with pytest.raises(RecoveryAdmissionError, match="did not pass"):
        CONTINUATION_PLAN_V1.advance_to(
            2, {0: {"passed": True}, 1: {"passed": False, "reason": "drift"}})
    # A smoke failure stops before characterization.
    with pytest.raises(RecoveryAdmissionError, match="did not pass"):
        CONTINUATION_PLAN_V1.advance_to(
            3, {0: {"passed": True}, 1: {"passed": True},
                2: {"passed": False, "reason": "tool prompt did not render"}})
    # And a missing predecessor is refused outright, not assumed.
    with pytest.raises(RecoveryAdmissionError, match="no recorded result"):
        CONTINUATION_PLAN_V1.advance_to(3, {0: {"passed": True}, 1: {"passed": True}})


def test_the_smoke_stage_names_the_tool_set_as_its_reason_to_exist():
    smoke = next(s for s in CONTINUATION_PLAN_V1.stages if s.stage == 2)
    joined = " ".join(smoke.stop_conditions) + smoke.purpose + " ".join(smoke.produces)
    assert "tool" in joined and "rag" in joined
    assert "renders no tool prompt" in joined, (
        "the stage must say that a smoke which never renders a tool prompt is "
        "the failure it exists to prevent")


def test_the_continuation_does_not_train_and_cannot_reach_phase_a():
    scope = CONTINUATION_SCOPE.as_dict()
    assert scope["trains_anything"] is False
    assert scope["retrains_controls"] is False
    assert scope["reaches_phase_a"] is False
    assert scope["battery"] == "recovery_search_v2"
    assert sorted(scope["controls"]) == sorted(CONTROLS)
    manifest = continuation_manifest()
    assert manifest["manifest_sha256"]
    assert manifest["import_required_fields"] == list(IMPORT_REQUIRED_FIELDS)
    # It is a different plan from the preflight, not a mutation of it.
    from shared.recovery_policy import PREFLIGHT_PLAN_V1
    assert CONTINUATION_PLAN_V1.plan_hash != PREFLIGHT_PLAN_V1.plan_hash
    assert CONTINUATION_PLAN_V1.plan_id != PREFLIGHT_PLAN_V1.plan_id


def test_advance_to_was_not_weakened():
    """The preflight gate must still refuse what it refused before."""
    from shared.recovery_policy import PREFLIGHT_PLAN_V1

    with pytest.raises(RecoveryAdmissionError, match="no recorded result"):
        PREFLIGHT_PLAN_V1.advance_to(3, {0: {"passed": True}, 1: {"passed": True}})
    with pytest.raises(RecoveryAdmissionError, match="did not pass"):
        PREFLIGHT_PLAN_V1.advance_to(
            2, {0: {"passed": True}, 1: {"passed": False, "reason": "peak memory"}})


# --- full lifecycle ---------------------------------------------------------


def load_continuation_driver(tmp_path: Path):
    """Import the continuation driver with its pod paths redirected."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "continuation_driver", REPO / "scripts/stages/stage-1/recovery_continuation/autoinit_continuation_driver.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["continuation_driver"] = mod
    spec.loader.exec_module(mod)
    mod.WS = tmp_path
    mod.STATUS = tmp_path / "continuation.status"
    mod.AUDIT = tmp_path / "audit"
    mod.AUDIT.mkdir(parents=True, exist_ok=True)
    return mod


class ContArgs:
    stage = "all"
    image_digest = "sha256:rehearsal"
    rate = 0.99
    spent_usd = 0.15
    soft_stop_usd = 1.50
    authorized_usd = 1.75
    characterization_minutes = 18.0


def build_continuation(tmp_path, *, import_ok=True, attest_ok=True,
                       smoke_ok=True, characterize_ok=True):
    """The real driver with every paid call replaced by a scripted outcome."""
    mod = load_continuation_driver(tmp_path)
    d = mod.ContinuationDriver.__new__(mod.ContinuationDriver)
    d.a = ContArgs()
    d.t0 = __import__("time").time()
    d.results, d.imported, d.ev = {}, {}, {"stages": {}}
    d.evaluation_protocol = None
    d.mod = mod

    class Auth:
        hard_cap_usd = 1.75
        def require_stage(self, s): pass
        def require_within_cap(self, usd, what=""): pass
        def as_dict(self): return {"authorization_id": "rehearsal"}
    d.auth = Auth()

    def stage0():
        d.enter(0)
        if not import_ok:
            return d.record(0, False, "weights sha256 does not match the record")
        d.imported = {n: object() for n, _ in mod.CONTROLS}
        return d.record(0, True, **{"import": {"controls": list(d.imported)}})

    def stage1():
        d.enter(1)
        if not attest_ok:
            return d.record(1, False, "the battery does not verify")
        class E:
            evaluation_protocol_hash = "EVAL"
        d.evaluation_protocol = E()
        return d.record(1, True, evaluation_protocol_hash="EVAL")

    def stage2():
        d.enter(2)
        if not smoke_ok:
            return d.record(2, False, "smoke: the tool prompt did not render")
        return d.record(2, True, smoke={"sets": ["tool", "rag"],
                                        "covers_tool_set": True})

    def stage3():
        d.enter(3)
        if not characterize_ok:
            return d.record(3, False, "preflight_ctl_r0860k_sa scoring rc=1")
        return d.record(3, True, thresholds={"battery": "recovery_search_v2"})

    d.stage0, d.stage1, d.stage2, d.stage3 = stage0, stage1, stage2, stage3
    for name in ("enter", "record", "usd", "afford", "save", "run", "finish"):
        setattr(d, name, getattr(mod.ContinuationDriver, name).__get__(d))
    return d, mod


def markers_of(mod) -> list[str]:
    if not mod.STATUS.is_file():
        return []
    return [ln.split("MARKER:")[1] for ln in mod.STATUS.read_text().splitlines()
            if "MARKER:" in ln]


def test_the_success_lifecycle_completes_and_trains_nothing(tmp_path):
    d, mod = build_continuation(tmp_path)
    assert d.run() == 0
    assert sorted(d.results) == [0, 1, 2, 3]
    assert all(r["passed"] for r in d.results.values())
    assert "ALL_DONE" in markers_of(mod)
    ev = json.loads((mod.AUDIT / "continuation_evidence.json").read_text())
    assert ev["continuation_successful"] is True
    assert ev["outcome"] == "SUCCESS"
    assert ev["trains_anything"] is False
    assert ev["phase_a_started"] is False
    assert ev["phase_a_reachable_from_this_driver"] is False


def test_characterization_failure_still_collects_and_tears_down_but_FAILS(tmp_path):
    """The semantics the maintainer locked: cleanup is not success.

        import PASS -> attestation PASS -> smoke PASS -> characterization FAIL
        -> evidence collected -> teardown -> outcome FAILED
    """
    d, mod = build_continuation(tmp_path, characterize_ok=False)
    rc = d.run()

    # Everything before characterization passed, and characterization did not.
    assert [d.results[i]["passed"] for i in (0, 1, 2)] == [True, True, True]
    assert d.results[3]["passed"] is False
    assert rc == 23 and rc != 0

    # The evidence exists — collection is not blocked by the failure.
    evidence = mod.AUDIT / "continuation_evidence.json"
    assert evidence.is_file(), "a failed characterization suppressed the evidence"
    ev = json.loads(evidence.read_text())
    assert ev["stages"]["3"]["passed"] is False
    assert ev["stages"]["3"]["reason"]

    # And the outcome is a failure, whatever cleanup did afterwards.
    assert ev["continuation_successful"] is False
    assert ev["outcome"] in ("FAILED", "INCOMPLETE")
    assert ev["failed_stages"] == [3]
    assert "cleanup" in ev["cleanup_is_not_success"]

    # The marker the launcher reads is NOT the success marker.
    marks = markers_of(mod)
    assert "CONTINUATION_INCOMPLETE" in marks
    assert "ALL_DONE" not in marks, (
        "a failed characterization emitted the success marker; the launcher "
        "gates teardown and the session verdict on it")
    # Non-blocking means cleanup proceeds, not that the stage passed.
    assert "STAGE_NONBLOCKING_FAIL" in marks
    assert ev["phase_a_started"] is False


@pytest.mark.parametrize("kwargs,stage", [
    (dict(import_ok=False), 0),
    (dict(attest_ok=False), 1),
    (dict(smoke_ok=False), 2),
])
def test_a_blocking_failure_stops_before_characterization(tmp_path, kwargs, stage):
    d, mod = build_continuation(tmp_path, **kwargs)
    assert d.run() == 20 + stage
    assert 3 not in d.results, "the controls were characterized after a blocking failure"
    marks = markers_of(mod)
    assert "CONTINUATION_FAILED" in marks and "ALL_DONE" not in marks
    ev = json.loads((mod.AUDIT / "continuation_evidence.json").read_text())
    assert ev["continuation_successful"] is False
    assert ev["stages"][str(stage)]["reason"]


def test_the_launcher_reports_failure_when_the_driver_does():
    """`collect PASS + teardown PASS` must not become a successful session."""
    runner = (REPO / "src/aadistill/infrastructure/session_runner.py").read_text()
    # `run_session` is now the shape of every launcher's `main`, so no session
    # can forget to record the outcome or to write the record.
    assert 'runner.ev["passed"] = bool(ok)' in runner
    assert "cleanup_is_not_success" in runner
    assert "return 0 if ok else 11" in runner
    # `ok` comes from collect_and_teardown, which returns `done`.
    tail = runner[runner.index("def collect_and_teardown"):]
    assert "return done" in tail
    assert "done = terminal == success" in tail
    launch = (REPO / "scripts/stages/stage-1/recovery_continuation/autoinit_continuation_launch.py").read_text()
    assert "run_session(" in launch


def test_transport_is_separate_from_identity():
    """The driver imports a local artifact; how it arrived is not its business."""
    driver = (REPO / "scripts/stages/stage-1/recovery_continuation/autoinit_continuation_driver.py").read_text()
    for forbidden in ("snapshot_download", "hf_hub_download", "scp", "relay"):
        assert forbidden not in driver.split('"""')[2], (
            f"the driver mentions {forbidden}: transport has leaked into the "
            "component that decides what a control IS")
    assert "CONTROL_ROOT" in driver
    launch = (REPO / "scripts/stages/stage-1/recovery_continuation/autoinit_continuation_launch.py").read_text()
    assert "def materialize_controls" in launch
    assert '"relay"' in launch and '"scp"' in launch
    assert "--transport" in launch


def test_the_continuation_driver_cannot_train_or_reach_phase_a():
    driver = (REPO / "scripts/stages/stage-1/recovery_continuation/autoinit_continuation_driver.py").read_text()
    for forbidden in ("train_stage3.py", "Trainer(", "BeamSearch", "admit_leaves",
                      "probe_configs", "SuccessiveHalvingPlan", "run_phase_a"):
        assert forbidden not in driver, f"the continuation driver can reach {forbidden}"
    assert 'choices=("all",)' in driver, "a stage outside the plan is expressible"


# --- the launcher paths that had never been executed ------------------------
#
# Everything below was found by *running* the launcher's own methods rather than
# reading them. Each test corresponds to a defect that a source-level review had
# already passed over, and that would have surfaced only on a paid pod.


def load_continuation_launcher():
    """Import the real launcher module.

    It used to subclass the preflight launcher and mutate that module's globals.
    Since 2026-08-18 it is a spec provider: `mod.spec(args)` is the whole
    session, and there is no base class to reach through.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "continuation_launch", REPO / "scripts/stages/stage-1/recovery_continuation/autoinit_continuation_launch.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["continuation_launch"] = mod
    spec.loader.exec_module(mod)
    return mod


def launch_args(mod, **overrides):
    """The namespace the launcher's REAL parser produces.

    Was a hand-written class listing the defaults it expected. That is a
    transcription, and a transcription is how a launcher and its parser come to
    disagree — the failure mode that cost device-canary attempt 1.
    """
    args = mod.build_parser().parse_args(
        ["--scr", "/tmp/unused", "--session-commit", "HEAD",
         "--bundle", "aad_test.bundle", "--transport", "relay"])
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


def bare_launcher(mod, **overrides):
    """A runner with no provider, no ssh and no pod — real methods, real spec.

    Constructed through `__new__` so that `__init__`'s provider and
    authorization work is skipped; every attribute the exercised methods read is
    then set explicitly, which is what makes it visible when the runner starts
    reading something new.
    """
    from stages.recovery_continuation.plan import CONTINUATION_AUTHORIZATION
    from aadistill.infrastructure.session_runner import SessionRunner

    args = launch_args(mod, **overrides)
    obj = SessionRunner.__new__(SessionRunner)
    obj.spec = mod.spec(args).validate()
    obj.a = args
    obj.repo_root = REPO
    obj.scr = Path(args.scr)
    obj.ev = {}
    obj.plan = None
    obj.price = None
    obj.pod_id = ""
    obj.start_epoch = 0.0
    obj.endpoint = ("", "")
    obj.image_digest = ""
    obj.said: list[str] = []
    obj.say = obj.said.append
    obj.auth = CONTINUATION_AUTHORIZATION
    return obj


def test_make_plan_actually_prices_and_stays_inside_the_authorization():
    """It raised `BudgetError` before a pod could exist and nothing caught it.

    `make_plan` passed a 3.15 s/step `StepTime` with no `below_floor_reason`,
    which `plan_session` refuses. The continuation could never have launched:
    `run()` calls this first, and the exception is not a `BudgetError` the
    launcher handles. Nothing executed it, because every rehearsal stopped at
    the driver.
    """
    mod = load_continuation_launcher()
    obj = bare_launcher(mod)
    obj.check_gpu_offered = lambda: True          # the one real provider query
    assert obj.make_plan() is True
    plan = obj.plan
    # The authorized bound is the HARD threshold; that is what the launcher
    # enforces before a pod can exist. Raising the cap to $2.30 to cover a
    # failed attempt must NOT loosen a single session: its own hard threshold
    # stays at $1.6896, so one launch cannot spend five launches' headroom.
    assert plan.hard_terminate_usd <= 1.69, plan.as_dict()
    assert plan.hard_terminate_usd < CONTINUATION_AUTHORIZATION.hard_cap_usd
    # The expected figure is the harness's own conservative ceiling for ONE
    # session — $1.39 at 24 min/control and a measured 11 min setup; the
    # authorization's $4.10 additionally carries the four attempts that bought
    # nothing. Asserted
    # so the plan and the authorization cannot drift apart unnoticed.
    assert 1.35 <= plan.expected_usd <= 1.40, plan.as_dict()
    # And the leash is long enough to characterize BOTH controls even if the
    # unmeasured per-control cost is a third over the historical guess.
    assert obj.a.characterization_minutes >= 24.0
    assert plan.expected_usd < CONTINUATION_AUTHORIZATION.expected_usd
    assert obj.ev["budget_plan"]["expected_usd"] == pytest.approx(
        plan.expected_usd, abs=1e-4)
    # The floor waiver is recorded in the plan, not hidden in a comment.
    assert any("below-floor" in n for n in plan.as_dict()["notes"])


def test_the_precheck_fails_at_zero_when_a_control_is_not_staged():
    """The staged controls are this session's whole input, so $0 is where an
    unstaged one must be discovered — not after a paid setup."""
    mod = load_continuation_launcher()
    staged = {f"permanent_controls/{c}/model/model.safetensors" for c in mod.CONTROLS}
    # The rest of this session's declaration, taken FROM the declaration rather
    # than transcribed. It was two literals until 2026-08-18, when the session
    # started declaring the ten science files the shared setup had been staging
    # for it all along — and a transcription is exactly what then goes stale.
    science = {r.path for r in bare_launcher(mod).spec.setup.relay_inputs
               if "permanent_controls" not in r.path}
    init = "stage1/qwen3_0p6b_init_v0/checkpoint/model.safetensors"
    pack = "stage3_recovery_corpus_v2/ladder_uniform/blocks.npz"
    assert {init, pack} <= science, "the session stopped declaring its own inputs"

    class FakeApi:
        def __init__(self, files):
            self.files = files

        def list_repo_files(self, repo, repo_type=None):
            return sorted(self.files)

    import huggingface_hub

    def with_files(files, **overrides):
        import dataclasses
        obj = bare_launcher(mod, **overrides)
        # The commit gate and the local-record gates run first and have their own
        # tests; this one is about the RELAY inputs, so the spec is rebuilt with
        # an empty precheck tuple rather than stubbing a method that no longer
        # exists.
        obj.spec = dataclasses.replace(obj.spec, precheck=())
        obj.save = lambda: None
        original = huggingface_hub.HfApi
        huggingface_hub.HfApi = lambda *a, **k: FakeApi(files)
        try:
            return obj.run_prechecks(), obj
        finally:
            huggingface_hub.HfApi = original

    ok, obj = with_files({*science, *staged})
    assert ok is True
    assert all(f"permanent_controls/{c}/model/model.safetensors"
               in obj.ev["precheck"]["relay_needed"] for c in mod.CONTROLS)
    # The pack stays required: Stage 0 recomputes each control's pack hash from
    # it rather than trusting what the training run recorded.
    assert pack in obj.ev["precheck"]["relay_needed"]

    # One control staged, the other not: the old precheck said OK.
    ok, obj = with_files({*science, sorted(staged)[0]})
    assert ok is False
    assert obj.ev["precheck"]["relay_missing"]
    assert any("ABORT at $0" in s for s in obj.said)

    # Over scp the relay need not hold the controls at all. The transport is a
    # session fact, so it is recorded once — in the session record — rather than
    # repeated inside the precheck block.
    ok, obj = with_files(set(science), transport="scp")
    assert obj.spec.evidence_fields["transport"] == "scp"
    assert not [m for m in obj.ev["precheck"]["relay_missing"]
                if "permanent_controls" in m]
    assert not [r for r in obj.spec.setup.relay_inputs
                if "permanent_controls" in r.path], (
        "over scp the relay is not asked for the control weights at all")


def continuation_output_tree(root: Path) -> None:
    """Exactly what the continuation driver writes on a successful session."""
    audit = root / "audit/autoinit_continuation"
    (audit / "session").mkdir(parents=True)
    for name in ("continuation_evidence.json", "imported_controls.json",
                 "attested_evaluation_protocol.json",
                 "materialized_thresholds.json", "engine_probe.json",
                 "generation_smoke.json"):
        (audit / name).write_text('{"rehearsal": true}\n')
    (audit / "engine_probe.log").write_text("rc=0\n")
    for ctl in ("preflight_ctl_r0860k_sa", "preflight_ctl_r0860k_sb"):
        (audit / f"{ctl}_recovery_search.json").write_text('{"n": 190}\n')
        (audit / f"{ctl}_per_sample.jsonl").write_text('{"id": "x"}\n')
        gen = root / "eval/continuation" / ctl
        gen.mkdir(parents=True)
        (gen / f"{ctl}.generations.jsonl").write_text('{"text": "y"}\n')
        (gen / f"{ctl}.json").write_text('{"summary": true}\n')


def test_the_success_spec_accepts_what_the_driver_writes(tmp_path):
    """A successful continuation must not fail its own artifact manifest.

    It would have: the inherited spec required `preflight_evidence.json`,
    per-control `train_log.jsonl`, `run_manifest.json` and checkpoints — none of
    which a session that trains nothing produces. `required_files_present` is a
    teardown-gate check, so the failure mode was: characterize both controls,
    fail the manifest, BLOCK teardown, and keep billing to the hard threshold.
    """
    sys.path.insert(0, str(REPO / "scripts/pod"))
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "collect_artifacts", REPO / "scripts/shared/pod/collect_artifacts.py")
    collect = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collect)
    from aadistill.infrastructure.artifact_gate import build_manifest

    root = tmp_path / "artifacts"
    root.mkdir()
    continuation_output_tree(root)

    good = build_manifest(root, collect.load_specs(
        str(REPO / "configs/stages/stage-1/recovery_continuation/continuation_artifacts.json")))
    assert good.ok, good.missing

    # The same tree under the preflight's success spec: this is the bug.
    bad = build_manifest(root, collect.load_specs(
        str(REPO / "configs/shared/pod/preflight/preflight_artifacts.json")))
    assert not bad.ok
    assert any(m["artifact_class"] == "preflight_evidence" for m in bad.missing)
    assert any("train_log" in m["pattern"] for m in bad.missing)

    # And the reduced spec still accepts a session that produced almost nothing.
    sparse = tmp_path / "sparse"
    (sparse / "audit/autoinit_continuation").mkdir(parents=True)
    (sparse / "audit/autoinit_continuation/continuation_evidence.json").write_text("{}\n")
    reduced = build_manifest(sparse, collect.load_specs(
        str(REPO / "configs/stages/stage-1/recovery_continuation/continuation_artifacts_failed.json")))
    assert reduced.ok, reduced.missing


def test_the_launcher_recognises_the_markers_its_own_driver_emits():
    """The poll loop watched for PREFLIGHT_* while the driver emits CONTINUATION_*."""
    mod = load_continuation_launcher()
    driver = (REPO / "scripts/stages/stage-1/recovery_continuation/autoinit_continuation_driver.py").read_text()
    import re

    emitted = set(re.findall(r'mark\("([A-Z_]+)"\)', driver))
    terminal = {m for m in emitted if m in {"ALL_DONE", "CONTINUATION_FAILED",
                                            "CONTINUATION_INCOMPLETE"}}
    assert terminal == {"ALL_DONE", "CONTINUATION_FAILED", "CONTINUATION_INCOMPLETE"}
    spec = mod.spec(launch_args(mod))
    recognised = {spec.markers.success, *spec.markers.failure}
    assert terminal <= recognised, terminal - recognised
    # INCOMPLETE means the blocking stages passed, so products still exist.
    assert spec.markers.incomplete == ("CONTINUATION_INCOMPLETE",)
    assert spec.markers.products_are_eligible("CONTINUATION_INCOMPLETE", {}) is True, (
        "an incomplete continuation would have its products left on the pod")


def test_the_continuation_fetches_no_checkpoints_and_waits_on_no_train_log():
    """It creates neither, and demanding either would block its teardown."""
    from aadistill.infrastructure.session import SessionContext

    mod = load_continuation_launcher()
    spec = mod.spec(launch_args(mod))
    ctx = SessionContext(scr=Path("/tmp"), args=None, auth=None, evidence={},
                         say=lambda m: None, products_eligible=True)
    assert spec.artifacts.fetch_products(ctx) == []
    assert spec.artifacts.event_streams(ctx) == ()
    assert spec.artifacts.audit_dirname == "autoinit_continuation"
    assert spec.artifacts.spec_success.endswith("continuation_artifacts.json")

    # The preflight's own declaration is untouched. It is a separate spec now
    # rather than a base class with defaults, so "untouched" is structural: there
    # is nothing for the continuation to have overridden.
    import importlib.util
    s = importlib.util.spec_from_file_location(
        "preflight_launch", REPO / "scripts/shared/pod/autoinit_preflight_launch.py")
    pf = importlib.util.module_from_spec(s)
    sys.modules["preflight_launch"] = pf
    s.loader.exec_module(pf)
    pre = pf.spec(pf.build_parser().parse_args(
        ["--scr", "/tmp/unused", "--session-commit", "HEAD",
         "--bundle", "aad_test.bundle"]))
    assert pre.artifacts.audit_dirname == "autoinit_preflight"
    assert pre.markers.failure == ("PREFLIGHT_FAILED", "PREFLIGHT_INCOMPLETE")
    assert pre.artifacts.spec_success == "configs/shared/pod/preflight/preflight_artifacts.json"
    assert pre.artifacts.report_names[0] == "preflight_evidence.json"


def test_the_authorization_binds_the_code_that_actually_runs():
    """It digested the preflight's files, so an edited continuation driver —
    the executable that spends the money — passed the gate unnoticed."""
    from aadistill.governance.authorization import harness_source_digest
    from shared.preflight import HARNESS_SOURCE_FILES_V1
    from stages.recovery_continuation.plan import CONTINUATION_AUTHORIZATION, CONTINUATION_HARNESS_SOURCE_FILES_V1

    files = set(CONTINUATION_HARNESS_SOURCE_FILES_V1)
    for executable in ("scripts/stages/stage-1/recovery_continuation/autoinit_continuation_launch.py",
                       "scripts/stages/stage-1/recovery_continuation/autoinit_continuation_driver.py",
                       "scripts/stages/stage-1/recovery_continuation/plan.py"):
        assert executable in files
        assert executable not in HARNESS_SOURCE_FILES_V1   # the gap that existed
    assert CONTINUATION_AUTHORIZATION.harness_source_files == \
        CONTINUATION_HARNESS_SOURCE_FILES_V1
    assert CONTINUATION_AUTHORIZATION.as_dict()["harness_source_files"] == \
        list(CONTINUATION_HARNESS_SOURCE_FILES_V1)

    # The digest is over the continuation set, and it differs from the
    # preflight's — the two authorizations cannot be confused for each other.
    observed = harness_source_digest(REPO, files=CONTINUATION_HARNESS_SOURCE_FILES_V1)
    assert observed["digest"] != harness_source_digest(
        REPO, files=HARNESS_SOURCE_FILES_V1)["digest"]


def test_the_continuation_authorization_is_narrow_and_cannot_train():
    from aadistill.governance.authorization import AuthorizationError
    from stages.recovery_continuation.plan import CONTINUATION_AUTHORIZATION as auth

    # Raised to $4.82/$5.12 after the attempt-7 review. The cap is CUMULATIVE
    # over the continuation -- $3.4244 spent across seven attempts plus one more
    # launch at $1.3860 expected / $1.6896 hard = $4.8104 / $5.1140 -- and a
    # single launch is bound separately by per_launch_hard_usd, enforced in
    # make_plan. The cumulative figure is not one run's budget.
    assert (auth.expected_usd, auth.hard_cap_usd) == (4.82, 5.12)
    assert auth.per_launch_hard_usd == 1.6896
    assert 3.4244 + 1.3860 <= auth.expected_usd
    assert 3.4244 + 1.6896 <= auth.hard_cap_usd
    assert auth.plan_hash == CONTINUATION_PLAN_V1.plan_hash
    #: Absence of permission, which under the policy mechanism IS the denial:
    #: `phase_a` is in neither `allowed` nor any grant this artifact can make.
    assert not auth.allows("phase_a") and not auth.allows("automatic_phase_a_start")
    with pytest.raises(AuthorizationError):
        auth.require_within_cap(5.13, what="session")
    with pytest.raises(AuthorizationError):
        auth.require_stage(4)
    with pytest.raises(AuthorizationError, match="not authorized|separately unauthorized"):
        auth.refuse("phase_a")
    assert "does not permit training" in auth.scope_note


def test_the_session_commit_is_verified_against_the_authorization():
    """`authorized_session_commit` was recorded and never enforced.

    The pod clones a bundle and checks out `--session-commit`; the harness gate
    reads the dev box's working tree. Nothing connected the two, so the pod
    could have run a commit the authorization never covered.
    """
    import subprocess

    mod = load_continuation_launcher()
    auth_path = REPO / "logs/stages/stage-1/recovery_continuation/budget/approvals/autoinit_continuation_authorization.json"
    if not auth_path.is_file():
        pytest.skip("no continuation authorization has been issued yet")

    # The continuation's own type, not the bare primitive. `SpendAuthorization`
    # has no policy and now refuses to load anything at all, which would make
    # this test fail for a reason that has nothing to do with the commit gate.
    from shared.preflight import PreflightAuthorization
    auth = PreflightAuthorization.load(auth_path)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                          text=True, cwd=REPO).stdout.strip()

    from aadistill.infrastructure.session import SessionContext
    from aadistill.infrastructure.session_prechecks import session_commit_gate

    gate = session_commit_gate(REPO, mod.AUTH_PATH, check_lineage=False)
    ctx = SessionContext(scr=Path("/tmp"), args=launch_args(mod, session_commit=head),
                         auth=auth, evidence={}, say=lambda m: None)
    verified, _msg = gate(ctx)
    check = ctx.evidence["session_commit_check"]
    # Whether HEAD passes depends on where in the edit/issue/commit cycle the
    # tree is, and asserting either outcome makes this test a calendar. What
    # must always hold is that the gate REPORTS both facts and only admits a
    # commit when both are true — an authorization is not transferable to a
    # harness it was not granted against, nor to a commit that does not carry
    # it. (After a harness edit, `harness_matches` is legitimately False; that
    # is the gate working, and the fix is to re-issue, not to relax this.)
    assert set(check) >= {"harness_matches", "commit_carries_this_authorization",
                          "harness_digest_at_commit", "authorized_harness_digest"}
    assert verified == (check["harness_matches"]
                        and check["commit_carries_this_authorization"])
    assert (check["harness_digest_at_commit"] ==
            check["authorized_harness_digest"]) == check["harness_matches"]

    # An old commit's harness is not this one, and is refused by digest. Pinned,
    # not `HEAD~3`: relative references drift, and after two more commits HEAD~3
    # WAS the authorized commit, so this assertion passed a valid commit off as
    # a stale one and proved nothing.
    stale_commit = "a54591011aa4527b679c5c62912b7df8d7e74255"   # pre-continuation
    stale_ctx = SessionContext(
        scr=Path("/tmp"),
        args=launch_args(mod, session_commit=stale_commit),
        auth=auth, evidence={}, say=lambda m: None)
    stale_ok, stale_msg = gate(stale_ctx)
    assert stale_ok is False
    assert "digests to" in stale_msg or "does not contain" in stale_msg
    assert stale_ctx.evidence["session_commit_check"][
        "harness_digest_at_commit"] != auth.harness_source_digest

    # And the continuation really runs this gate — the non-lineage variant,
    # which is the one it has always had.
    names = [getattr(c, "__name__", "") for c in mod.spec(launch_args(mod)).precheck]
    assert "session_commit" in names, (
        "the continuation no longer verifies its session commit")


def test_the_relay_transport_does_not_depend_on_an_unexported_env_var(tmp_path):
    """`HF_TOKEN` is exported inside setup.sh and dies with that shell.

    `materialize_controls` runs over a FRESH ssh session, which inherits none of
    setup's environment, so `os.environ['HF_TOKEN']` raises KeyError — after the
    session has already paid for setup, and for the only transport this
    continuation actually uses. The token has to come from the staged file.
    """
    from aadistill.infrastructure.session import SessionContext

    mod = load_continuation_launcher()
    args = launch_args(mod)
    evidence: dict = {}

    class FakeResult:
        returncode = 0
        stdout = "PRESENT=1"

    class FakeTarget:
        def __init__(self):
            self.commands: list[str] = []

        def run(self, cmd, timeout=None):
            self.commands.append(cmd)
            return FakeResult()

    target = FakeTarget()
    ctx = SessionContext(scr=tmp_path, args=args, auth=None, evidence=evidence,
                         say=lambda m: None, host="1.2.3.4", target=target,
                         scp=("scp",))
    # scp of the two record files is a real subprocess; point it at /bin/true.
    import subprocess as sp
    original = sp.run
    sp.run = lambda *a, **k: FakeResult()
    try:
        assert mod.materialize_controls(ctx) is True
    finally:
        sp.run = original

    relay = [c for c in target.commands if "snapshot_download" in c]
    assert len(relay) == len(mod.CONTROLS)
    for cmd in relay:
        assert 'HF_TOKEN="$(cat /workspace/hf/token)"' in cmd, cmd
        # The token must reach the child through the environment it sets here,
        # not through one it hopes to inherit.
        assert cmd.index("HF_TOKEN=") < cmd.index("python3")
    assert evidence["transport_detail"]["route"] == "relay"
    assert all(c["materialized"] for c in
               evidence["transport_detail"]["controls"].values())
    # And the session really wires it in, rather than defining it unused.
    assert mod.spec(args).materialize_inputs is mod.materialize_controls


@pytest.mark.skipif(
    not (REPO / "artifacts/stages/stage-1/batteries/recovery_search_v2/manifest.json").is_file(),
    reason="the battery is a local artifact, not tracked in git")
def test_stage3_aggregation_consumes_what_the_real_scorer_emits(tmp_path):
    """The writer was validated; this consumer never ran on its output.

    `score_recovery_search.py` was checked against nine policies over 190
    prompts. Stage 3's aggregation — pooling, the equivalence interval, the
    feasibility floor, the per-capability baseline — reads that output, and the
    preflight never reached Stage 3, so the two had never met. A missing key
    here would crash AFTER both controls had been generated and paid for.
    """
    import importlib.util
    import subprocess


    from shared.recovery_policy import POOLED_COUNTS_V2

    spec = importlib.util.spec_from_file_location(
        "rs_tests",
        REPO / "scripts/shared/tests/test_recovery_search_scoring.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    results, per_seed = {}, []
    for policy, seed in (("oracle", 20260726), ("oracle_then_loop", 20260801)):
        gen = tmp_path / f"{policy}_{seed}"
        mod.write_generations(gen, policy)
        out = tmp_path / f"{policy}_{seed}.json"
        rc = subprocess.run(
            [sys.executable,
             str(REPO / "scripts/shared/evaluation/score_recovery_search.py"),
             "--generations", str(gen), "--label", f"ctl_{seed}",
             "--seed", str(seed), "--out", str(out)],
            capture_output=True, text=True, cwd=REPO,
            env={"PYTHONPATH": str(REPO / "src"), "PATH": "/usr/bin:/bin",
                 "HOME": str(tmp_path)})
        assert rc.returncode == 0, rc.stdout[-800:] + rc.stderr[-800:]
        result = json.loads(out.read_text())
        results[seed] = result
        per_seed.append({"seed": seed,
                         **{k: result[k] for k in POOLED_COUNTS_V2.required_counts}})

    sa, sb = results[20260726], results[20260801]
    pooled = POOLED_COUNTS_V2.pool(per_seed)
    assert pooled["n"] == sa["n"] + sb["n"] == 380
    # The point of v2: correctness is pooled over the SCORABLE denominator, so
    # 340, not 380. The scorer never divided a seed by 190 either.
    assert pooled["n_scorable"] == sa["n_scorable"] + sb["n_scorable"] == 340
    assert pooled["correct_overall"] == pytest.approx(
        (sa["correct"] + sb["correct"]) / 340)
    assert pooled["usable_scorable"] == sa["usable_scorable"] + sb["usable_scorable"]

    EquivalenceRule(n_pooled=pooled["n_scorable"]).materialize(
        p_pool=pooled["correct_overall"], p_sa=sa["correct_overall"],
        p_sb=sb["correct_overall"]).as_dict()
    FeasibilityRule(n_pooled=pooled["n"]).materialize(
        u_pool=pooled["usable_rollout_rate"], u_sa=sa["usable_rollout_rate"],
        u_sb=sb["usable_rollout_rate"]).as_dict()
    for cap in sa["per_capability"]:
        assert {"usable", "n", "usable_rollout_rate"} <= set(sa["per_capability"][cap])
        assert cap in sb["per_capability"]
    # The identities stage 3 binds each result to.
    # v3 since the scorer relocation. The contract this run BINDS is the live
    # one; the historical records keep saying v2, which is what makes an old
    # result refuse rather than silently mix identities.
    assert sa["scoring_contract"]["contract"] == "recovery_search_scoring@v4"
    assert {"artifact", "manifest_sha256", "content_sha256"} <= set(sa["battery"])


# --- offline dependency materialization -------------------------------------


def test_the_paid_setup_contains_no_pypi_on_its_critical_path():
    """Four of five host draws died resolving and downloading from PyPI.

    The property is not "it is faster" — it is that the install cannot reach the
    network at all, so a slow host cannot be mistaken for a hung one 20 minutes
    into a paid setup. A fallback to the network would reinstate exactly that,
    silently, so its absence is asserted too.
    """
    setup = (REPO / "scripts/shared/pod/autoinit_preflight_setup.sh").read_text()
    #: Executable lines only. The comments still explain why `uv sync` and the
    #: unpinned pip installs cannot work here, and deleting that explanation to
    #: satisfy a substring match would throw away why two attempts died.
    code = "\n".join(l for l in setup.splitlines()
                     if not l.lstrip().startswith("#"))

    # `uv pip install`, not `uv sync`: attempt 3 proved `uv sync --frozen`
    # installs from the source recorded in the LOCK, and torch's is the pytorch
    # registry, which `--find-links` does not override. Both the dependency
    # install and the project build must be offline and index-less.
    assert "uv pip install --python /opt/train/bin/python --offline --no-index" in setup
    assert "-r \"$REPO/requirements-cu128.txt\"" in setup
    assert "--find-links \"$WHEELHOUSE\" --no-deps -e \"$REPO\"" in setup
    # The vLLM environment gets the same treatment, and the whole environment
    # rather than one wheel: it hung 76 min on an unpinned `pip install vllm`.
    assert "uv pip install --python /opt/vllm/bin/python --offline --no-index" in setup
    assert '-r "$REPO/requirements-vllm.txt"' in setup
    assert "uv venv /opt/vllm --python 3.12" in setup
    assert (REPO / "requirements-vllm.txt").is_file()
    # Both network installs are gone: the unpinned vllm, and the pip upgrade.
    assert "pip install -q vllm" not in code
    assert "upgrade pip" not in code
    assert "python3 -m venv /opt/vllm" not in code
    # The environments stay separate — two venvs, two wheelhouses, two pin sets.
    assert "$WH_VLLM" in setup and "$WHEELHOUSE" in setup
    assert "wheelhouse_vllm_cp312" in setup and "wheelhouse_cu128_cp312" in setup
    # And pinning does not replace observing what actually ran.
    assert "autoinit_engine_probe.py" in (
        REPO / "scripts/stages/stage-1/recovery_continuation/autoinit_continuation_driver.py").read_text()

    # Absent as COMMANDS. The comments still explain why `uv sync` cannot work
    # here, and deleting that explanation to satisfy a substring match would
    # throw away the reason attempt 3 died.
    assert "uv sync" not in code, "uv sync cannot install a registry-pinned wheel offline"
    assert "uv lock" not in code
    # A pinned interpreter, and uv may not fetch one.
    assert "uv venv /opt/train --python 3.12" in setup
    assert "UV_PYTHON_DOWNLOADS=never" in setup
    # `uv lock` no longer runs on the pod: the resolution is committed.
    assert (REPO / "uv-cu128.lock").is_file()
    assert (REPO / "requirements-cu128.txt").is_file()
    # No fallback that would go back to PyPI when the wheelhouse is unusable.
    assert "WHEELHOUSE_UNSATISFIED" in setup
    for fallback in ("|| uv sync --group dev\n", "--offline || ", "; uv sync --group dev"):
        assert fallback not in setup, f"network fallback {fallback!r} reinstates the failure"
    # uv itself is pinned: the resolver that reads the wheelhouse must be the one
    # it was built against.
    assert "astral.sh/uv/${UV_VERSION:-" in setup
    # The cold-host tripwire is gone, not merely bypassed.
    assert "HOST_COLD:${el}s" not in setup
    assert "UV_STALL_LIMIT" not in setup


def test_the_vllm_wheelhouse_is_frozen_by_bytes_not_only_by_version():
    """A version pin names a file; it does not fix the file's contents.

    The relay is a mutable path. A pin says `vllm==0.27.1`; it does not say
    which bytes the pod installed, and the run that matters produces permanent
    canonical artifacts. It is also the concrete failure already seen: the quota
    stopped the upload at 175 of 196 wheels, and a wheelhouse that is merely
    *short* installs nothing at all only if something counts it.

    So the manifest is committed and the pod verifies every wheel against it
    before the venv exists. Asserted here in the order it must run, because a
    check after the install would be checking bytes that had already executed.
    """
    import hashlib
    import json
    import re

    manifest = json.loads((REPO / "wheelhouse_vllm_sha256.json").read_text())
    wheels = manifest["wheels"]
    pins = [m.group(1).lower().replace("_", "-") for m in re.finditer(
        r"(?m)^([A-Za-z0-9._-]+)==", (REPO / "requirements-vllm.txt").read_text())]
    assert len(wheels) == len(pins) == 196
    # Every pin is covered, and nothing beyond them is: an extra wheel on the
    # relay is an unreviewed input, not a harmless spare.
    named = {w["file"].split("-")[0].lower().replace("_", "-") for w in wheels}
    assert named == set(pins)
    for w in wheels:
        assert w["file"].endswith(".whl")
        assert re.fullmatch(r"[0-9a-f]{64}", w["sha256"])
        assert w["bytes"] > 0

    # The manifest is self-describing: an edit to it is detectable without
    # re-downloading 3.6 GiB. The formula is recorded IN the file, because the
    # first version of this hash could not be reproduced by any formula — a
    # pinned hash whose input is unrecorded pins nothing.
    from aadistill.infrastructure.manifest import sha256_json
    assert "sha256_json" in manifest["hash_formula"]
    body = {k: v for k, v in manifest.items()
            if k not in ("manifest_sha256", "hash_formula")}
    assert manifest["manifest_sha256"] == sha256_json(body)

    setup = (REPO / "scripts/shared/pod/autoinit_preflight_setup.sh").read_text()
    assert "wheelhouse_vllm_sha256.json" in setup
    # Before the environment is built from those bytes, not after.
    assert setup.index("VLLM_WHEELHOUSE_HASH_MISMATCH") < setup.index(
        "uv venv /opt/vllm"), "verification must precede the install it guards"

    # And it is EXECUTED here, not pattern-matched. The guard is extracted from
    # the real script and run under the same `set -euo pipefail` the pod uses,
    # against a synthetic two-wheel house: this caught the guard sitting after
    # the heredoc, where `set -e` killed the script at the python call and the
    # marker the launcher classifies by was never written.
    import subprocess
    import tempfile
    lines = setup.splitlines(True)
    start = next(i for i, l in enumerate(lines)
                 if l.startswith('python3 - "$WH_VLLM"'))
    end = next(i for i, l in enumerate(lines) if l.rstrip() == "VERIFYWHEELEOF")
    harness = ('set -euo pipefail\n'
               'say() { echo "  $*"; }\n'
               'mark() { echo "$*" >> "$REPO/logs/markers"; }\n'
               'WH_VLLM="$1"; REPO="$2"\n'
               + "".join(lines[start:end + 1]) + 'say REACHED_THE_INSTALL\n')

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "wh").mkdir()
        (root / "repo" / "logs").mkdir(parents=True)
        blobs = {n: n.encode() * 64 for n in ("alpha-1.0-py3-none-any.whl",
                                              "beta-2.0-py3-none-any.whl")}
        for name, blob in blobs.items():
            (root / "wh" / name).write_bytes(blob)
        tiny = {"n_wheels": len(blobs),
                "wheels": [{"file": n,
                            "sha256": hashlib.sha256(b).hexdigest(),
                            "bytes": len(b)} for n, b in sorted(blobs.items())]}
        (root / "repo" / "wheelhouse_vllm_sha256.json").write_text(
            json.dumps(tiny))
        (root / "run.sh").write_text(harness)

        def run() -> subprocess.CompletedProcess:
            return subprocess.run(["bash", str(root / "run.sh"),
                                   str(root / "wh"), str(root / "repo")],
                                  capture_output=True, text=True)

        ok = run()
        assert ok.returncode == 0, ok.stdout + ok.stderr
        assert "REACHED_THE_INSTALL" in ok.stdout

        # A truncated wheel: the install must not be reached, the exit code must
        # be the one the launcher expects, and the marker must exist.
        (root / "wh" / "beta-2.0-py3-none-any.whl").write_bytes(b"x")
        bad = run()
        assert bad.returncode == 96, f"rc={bad.returncode}: {bad.stdout}"
        assert "REACHED_THE_INSTALL" not in bad.stdout
        assert (root / "repo" / "logs" / "markers").read_text().strip() == (
            "VLLM_WHEELHOUSE_HASH_MISMATCH")

        # A missing wheel: the exact shape the relay quota produced at 175/196.
        (root / "wh" / "beta-2.0-py3-none-any.whl").unlink()
        assert run().returncode == 96


def test_setup_verifies_THIS_sessions_authorization_and_fails_closed():
    """Extracted from the real script and executed, not pattern-matched.

    Attempt 5 died here ($0.1369): setup hardcoded the micro-preflight artifact
    and the preflight plan, so the continuation was gated on an unrelated
    session's binding, which had gone stale when `pooled_counts@v2` moved that
    plan's hash. The guard was correct and the binding was wrong.

    The only substitution is the interpreter path — `/opt/train/bin/python`
    exists on the pod, not here. Everything else is the shipped text.
    """
    import subprocess
    import sys
    import tempfile

    from stages.recovery_continuation.plan import CONTINUATION_PLAN_V1

    setup = (REPO / "scripts/shared/pod/autoinit_preflight_setup.sh").read_text()
    lines = setup.splitlines(True)
    start = next(i for i, l in enumerate(lines)
                 if l.startswith(': "${SESSION_AUTH_PATH'))
    end = next(i for i, l in enumerate(lines)
               if l.rstrip() == "mark AUTHORIZATION_OK")
    block = "".join(lines[start:end + 1]).replace("/opt/train/bin/python",
                                                  sys.executable)

    with tempfile.TemporaryDirectory() as tmp:
        markers = Path(tmp) / "markers"
        script = Path(tmp) / "gate.sh"
        script.write_text(
            'set -euo pipefail\n'
            'say() { echo "  $*"; }\n'
            f'mark() {{ echo "$*" >> "{markers}"; }}\n'
            f'REPO="{REPO}"\n' + block + 'echo REACHED_THE_DRIVER\n')

        def run(auth: str | None, plan: str | None):
            env = dict(os.environ)
            env.pop("SESSION_AUTH_PATH", None)
            env.pop("SESSION_PLAN_HASH", None)
            # SESSION_KIND is the third session variable the block reads, and it
            # must be controlled here for the same reason as the other two.
            # The launcher invokes setup as `SESSION_KIND=phase_a bash setup.sh`,
            # so on a Phase-A pod it is exported into the test gate — and this
            # test would then run the block's phase_a branch against the
            # CONTINUATION's authorization, which is correctly refused with 98.
            # Leaving it inherited makes the result depend on who invoked
            # pytest: it passed on the dev box and failed on the pod, which cost
            # a $0.11 setup abort on 2026-08-15 to discover. The gate was right;
            # the test's environment was not controlled.
            env.pop("SESSION_KIND", None)
            if auth is not None:
                env["SESSION_AUTH_PATH"] = auth
            if plan is not None:
                env["SESSION_PLAN_HASH"] = plan
            markers.write_text("")
            r = subprocess.run(["bash", str(script)], capture_output=True,
                               text=True, env=env, cwd=str(REPO))
            return r, markers.read_text()

        # This session's own authorization and plan: must reach the driver.
        ok, marks = run("logs/stages/stage-1/recovery_continuation/budget/approvals/autoinit_continuation_authorization.json",
                        CONTINUATION_PLAN_V1.plan_hash)
        assert ok.returncode == 0, ok.stdout + ok.stderr
        assert "REACHED_THE_DRIVER" in ok.stdout
        assert marks.strip() == "AUTHORIZATION_OK"

        # A plan that is not this session's: fail closed, classified, no driver.
        bad, marks = run("logs/stages/stage-1/recovery_continuation/budget/approvals/autoinit_continuation_authorization.json", "0" * 64)
        assert bad.returncode == 98, f"rc={bad.returncode}: {bad.stdout}{bad.stderr}"
        assert "REACHED_THE_DRIVER" not in bad.stdout
        assert marks.strip() == "AUTHORIZATION_MISMATCH"

        # The exact attempt-5 failure: an unrelated session's artifact. It must
        # still be refused -- the fix is that we no longer ASK it, not that it
        # would now pass.
        stale, marks = run("logs/shared/validations/micro-preflight/budget/approvals/autoinit_micro_preflight_authorization.json",
                           CONTINUATION_PLAN_V1.plan_hash)
        assert stale.returncode == 98
        assert marks.strip() == "AUTHORIZATION_MISMATCH"

        # And the launcher must name them: an unset variable cannot silently
        # skip the gate.
        for auth, plan in ((None, CONTINUATION_PLAN_V1.plan_hash),
                           ("logs/stages/stage-1/recovery_continuation/budget/approvals/autoinit_continuation_authorization.json", None)):
            missing, marks = run(auth, plan)
            assert missing.returncode != 0
            assert "REACHED_THE_DRIVER" not in missing.stdout
            assert "AUTHORIZATION_OK" not in marks


def test_setup_writes_its_markers_where_the_launcher_looks():
    """The contract that cost $0.1324, executed.

    The continuation's setup ran to SETUP_DONE with SETUP_RC=0. It wrote its
    markers to the hardcoded `autoinit_preflight.status`; the launcher grepped
    `autoinit_continuation.status`, found no SETUP_DONE, and reported
    `setup_failed` on a session that had succeeded. Nothing compared the two
    names, because each side was individually correct.
    """
    import re
    import subprocess
    import tempfile

    setup = (REPO / "scripts/shared/pod/autoinit_preflight_setup.sh").read_text()
    # No session-specific filename may be baked into the shared script.
    assert "autoinit_preflight.status" not in setup
    assert "SESSION_STATUS" in setup

    # The session must forward the SAME path the runner probes with. It is one
    # field now, read twice, so the two cannot disagree — but that is asserted
    # rather than assumed, because "each side was individually correct" is
    # exactly how the $0.1324 was spent.
    runner_src = (REPO / "src/aadistill/infrastructure/session_runner.py").read_text()
    assert '"SESSION_STATUS": self.status_path' in (
        REPO / "src/aadistill/infrastructure/session.py").read_text()
    assert "PROBE_COMMAND.format(status=self.spec.status_path" in runner_src
    for name, extra in (("autoinit_preflight_launch", ()),
                        ("autoinit_phase_a_launch", ()),
                        ("autoinit_continuation_launch", ("--transport", "relay")),
                        ("autoinit_device_canary_launch", ())):
        import importlib.util
        s = importlib.util.spec_from_file_location(
            name, next(q for q in sorted((REPO / "scripts").rglob(f"{name}.py"))
                       if "__pycache__" not in q.parts))
        m = importlib.util.module_from_spec(s)
        sys.modules[name] = m
        s.loader.exec_module(m)
        sp = m.spec(m.build_parser().parse_args(
            ["--scr", "/tmp/u", "--session-commit", "HEAD",
             "--bundle", "b.bundle", *extra]))
        env = sp.setup_environment(session_commit="HEAD", bundle="b.bundle")
        assert env["SESSION_STATUS"] == sp.status_path, name

    # And `mark` must actually land in the named file. Take the two real lines.
    lines = setup.splitlines(True)
    status_line = next(l for l in lines if l.startswith('STATUS="${SESSION_STATUS'))
    mark_line = next(l for l in lines if l.startswith("mark() {"))
    with tempfile.TemporaryDirectory() as tmp:
        named = Path(tmp) / "some_session.status"
        script = Path(tmp) / "m.sh"
        script.write_text(f'set -euo pipefail\nWS="{tmp}"\n'
                          + status_line + mark_line + 'mark SETUP_DONE\n')
        env = {**os.environ, "SESSION_STATUS": str(named)}
        r = subprocess.run(["bash", str(script)], capture_output=True, text=True,
                           env=env)
        assert r.returncode == 0, r.stdout + r.stderr
        assert named.is_file(), "mark did not write to the file the launcher named"
        assert "MARKER:SETUP_DONE" in named.read_text()

        # The probe the runner actually runs must find it there.
        from aadistill.infrastructure import session_runner as sr
        probe = sr.PROBE_COMMAND.format(status=str(named), log="/dev/null")
        out = subprocess.run(["bash", "-c", probe], capture_output=True,
                             text=True).stdout
        assert sr.parse_setup_probe(out)["setup_done"] not in ("", "0")

        # Unset: fail closed rather than write markers to an empty path.
        env.pop("SESSION_STATUS")
        assert subprocess.run(["bash", str(script)], capture_output=True,
                              text=True, env=env).returncode != 0

    # The driver still hardcodes its own status path. It agrees with the
    # launcher today, and agreement by coincidence is what cost $0.1324, so the
    # equality is pinned rather than assumed.
    driver = (REPO / "scripts/stages/stage-1/recovery_continuation/autoinit_continuation_driver.py").read_text()
    named = re.search(r'STATUS = WS / "([^"]+)"', driver).group(1)
    cont = load_continuation_launcher()
    assert cont.STATUS.endswith("/" + named), (
        f"the driver writes {named} but the session names {cont.STATUS}")


def test_stage0_checks_evaluation_readiness_separately_from_identity():
    """Attempt 7 cost $0.4500 proving these are different questions.

    `preflight_ctl_r0860k_sb` passed every identity check -- weights, seed, probe
    id, protocol fingerprint, and a re-run of the strict reconstruction -- and
    then could not render one prompt, because its package was missing the
    tokenizer and chat template. The two checks must stay separate: identity says
    which control this is, readiness says whether the frozen evaluator can use
    the package.
    """
    from stages.recovery_continuation.plan import EVALUATION_READY_ASSETS_V1, EvaluationReadinessError, check_evaluation_ready

    assert set(EVALUATION_READY_ASSETS_V1) == {
        "chat_template.jinja", "tokenizer.json", "tokenizer_config.json"}
    # Pinned to the canonical initialization, which is the source of truth.
    init = REPO / "artifacts/stages/stage-1/qwen3_0p6b_init_v0/checkpoint"
    if init.is_dir():
        from aadistill.infrastructure.manifest import sha256_file
        for name, want in EVALUATION_READY_ASSETS_V1.items():
            assert sha256_file(init / name) == want, (
                f"{name} no longer matches the canonical initialization")
        assert check_evaluation_ready(init)["assets"]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # Missing entirely -- sb's state before the repair.
        with pytest.raises(EvaluationReadinessError, match="MISSING"):
            check_evaluation_ready(root)
        # Present but WRONG is also refused: a different chat template would
        # render prompts the controls were never trained to answer, and would
        # produce numbers rather than crash.
        for name in EVALUATION_READY_ASSETS_V1:
            (root / name).write_text("not the canonical asset")
        with pytest.raises(EvaluationReadinessError, match="expected"):
            check_evaluation_ready(root)

    # And the driver runs it in stage 0, after the import and before any battery.
    driver = (REPO / "scripts/stages/stage-1/recovery_continuation/autoinit_continuation_driver.py").read_text()
    assert "check_evaluation_ready" in driver
    assert driver.index("check_evaluation_ready(control.checkpoint_dir)") < \
        driver.index("def stage1"), "readiness must be gated in stage 0"
    # Kept out of the recovery identity, not folded into it.
    from stages.recovery_continuation.plan import ImportedControl
    assert not any("chat_template" in f or "tokenizer" in f
                   for f in ImportedControl.__dataclass_fields__)


def test_each_launcher_names_its_own_authorization_to_setup():
    """The preflight and the continuation must not share a binding."""
    sys.path.insert(0, str(REPO / "scripts/pod"))
    from stages.recovery_continuation import autoinit_continuation_launch as C
    from stages.recovery_continuation.plan import CONTINUATION_PLAN_V1

    import importlib.util

    def spec_for(name, extra=()):
        #: launchers live with their owners; basenames stay unique
        hits = [p for p in sorted((REPO / "scripts").rglob(f"{name}.py"))
                if "__pycache__" not in p.parts]
        assert len(hits) == 1, f"{name}.py: expected one owner, found {hits}"
        s = importlib.util.spec_from_file_location(name, hits[0])
        m = importlib.util.module_from_spec(s)
        sys.modules[name] = m
        s.loader.exec_module(m)
        return m.spec(m.build_parser().parse_args(
            ["--scr", "/tmp/u", "--session-commit", "HEAD",
             "--bundle", "b.bundle", *extra]))

    c = spec_for("autoinit_continuation_launch", ("--transport", "relay"))
    assert c.authorization_path == "logs/stages/stage-1/recovery_continuation/budget/approvals/autoinit_continuation_authorization.json"
    assert c.plan_hash == CONTINUATION_PLAN_V1.plan_hash

    p = spec_for("autoinit_preflight_launch")
    assert p.authorization_path == "logs/shared/validations/micro-preflight/budget/approvals/autoinit_micro_preflight_authorization.json"
    assert p.plan_hash != CONTINUATION_PLAN_V1.plan_hash

    # Every session names a DIFFERENT authorization and a different plan. Sharing
    # one binding is what killed continuation attempt 5 at $0.1369.
    specs = [c, p, spec_for("autoinit_phase_a_launch"),
             spec_for("autoinit_device_canary_launch")]
    paths = [s.authorization_path for s in specs]
    assert len(set(paths)) == len(paths), paths
    hashes = [s.plan_hash for s in specs]
    assert len(set(hashes)) == len(hashes), hashes

    # And the setup environment actually ships them.
    for s in specs:
        env = s.setup_environment(session_commit="HEAD", bundle="b.bundle")
        assert env["SESSION_AUTH_PATH"] == s.authorization_path
        assert env["SESSION_PLAN_HASH"] == s.plan_hash


def test_the_committed_cu128_lock_is_the_one_the_pods_actually_ran():
    """The lock is reviewed, not resolved on the pod. Its pins are the observed ones."""
    import tomllib

    lock = tomllib.load((REPO / "uv-cu128.lock").open("rb"))
    versions = {p["name"]: p["version"] for p in lock["package"]}
    # Read off the 2026-08-14 pod's own `uv sync` output.
    assert versions["torch"] == "2.11.0+cu128"
    assert versions["triton"] == "3.6.0"
    assert versions["setuptools"] == "81.0.0"
    assert versions["transformers"] == "5.13.1"
    # And it resolves torch from the cu128 index, not the default cpu one.
    torch = next(p for p in lock["package"] if p["name"] == "torch")
    assert "download.pytorch.org/whl/cu128" in torch["source"]["registry"]


def test_the_wheelhouse_builder_selects_for_the_pods_interpreter():
    """cp312/manylinux x86_64 — taken from a real run's recorded fingerprint."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_wheelhouse", REPO / "scripts/shared/pod/build_wheelhouse.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.POD_PYTHON == (3, 12)

    ok = mod.compatible
    # The shapes that actually appear in this lock.
    assert ok("torch-2.11.0+cu128-cp312-cp312-manylinux_2_28_x86_64.whl")
    assert ok("nvidia_cublas_cu12-12.8.4.1-py3-none-manylinux_2_27_x86_64.whl")
    assert ok("safetensors-0.8.0-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl")
    assert ok("multiprocess-0.70.19-py312-none-any.whl")
    assert ok("aiohappyeyeballs-2.7.1-py3-none-any.whl")
    # And the ones that must not be shipped to this pod.
    assert not ok("torch-2.11.0+cu128-cp311-cp311-manylinux_2_28_x86_64.whl")
    assert not ok("nvidia_cublas_cu12-12.8.4.1-py3-none-manylinux_2_27_aarch64.whl")
    assert not ok("hf_xet-1.5.1-cp313-cp313t-musllinux_1_2_x86_64.whl")
    assert not ok("aiohttp-3.14.1-cp312-cp312-macosx_10_9_x86_64.whl")
    assert not ok("safetensors-0.8.0-cp313-abi3-manylinux_2_17_aarch64.whl")
