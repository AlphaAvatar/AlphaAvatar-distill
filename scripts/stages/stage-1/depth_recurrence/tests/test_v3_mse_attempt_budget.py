"""V3-MSE-R's budget per attempt (maintainer 2026-12-12, after reviewing 6792129f): the integer-tick search of the
driver's minutes and every attempt's minutes, training deadline and caps recomputed from what is left
(`stages.depth_merge.attempt_budget`, wired by `stages.depth_merge.session`).

$0 throughout: no grant is written, no artifact is issued into the repository, no provider resource is touched. The
grant, the envelope and the live position are isolated local fixtures; the launcher's own arithmetic prices every
tick; the real driver (`depth_merge.train_driver`, SOB1's harness: the trainer, the engines and the relay's transport
stood in for) runs each resume.

* the float bisection this replaced loops at $37.9076 (lo 1865.3, hi 1865.4, the midpoint rounding back to lo); the
  tick search ends, and at $36, $38, $37.9076, $35.95 and at exact boundary caps its tick fits and the next does
  not; a cap below one tick's all-in is refused, never answered with a floor;
* the $38 quote: 1,869.9 driver minutes, a 28.07 h training deadline, the launcher's all-in $37.9981 (1,870.0:
  $38.0001);
* the four states: a first run; a resume after a setup failure (no evidence, the cap what the failure left); a resume
  from a durable save point (the training after it, a refusal when it does not fit); a resume after part of the
  evaluation (no training, the open mode only) -- each priced from the cap available NOW, never the first attempt's
  minutes or deadline;
* (2026-12-12, the maintainer's second review) a training attempt fits BOTH of the driver's deadlines: the unit
  deadline and the hard deadline less the elapsed time at the training's start (setup allowance, pre-training bound,
  the save point's floor-rate restore) and the driver's own reserve (one save point and the final at the floor rates
  and the closeout, from the PLAN's bytes and durability: 16,019.8 s). The reviewer's counter-example -- the save
  point at 8,832 with $7.30 left -- is refused; the driver itself refuses to start a trainer whose remaining
  training does not fit the window it really has left; an evaluation-only resume carries no training reserve;
* `attempt_budget.py` is part of the authorization's harness: changing it changes the digest the pod re-verifies;
* the chain: the artifact's attempt terms give the launch's minutes (another ``--minutes`` or another archive is
  refused at $0), the gate holds the priced plan to them, the driver's command carries the artifact's deadline;
* the driver: a setup failure's resume trains from step 0, a save point's resume trains from it, a partial
  evaluation's resume trains nothing and completes only the open mode.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from stages.depth_merge import attempt_budget as AB
from stages.depth_merge import session as S
from stages.depth_recurrence import launch as L
from stages.depth_recurrence import v3_mse_training as VT

KIND, ARM = VT.KIND, VT.ARM
UNIT = f"{ARM}-s{VT.SEED}"
#: the live position this round read (2026-12-11 20:14Z): $39.3132 left under the $1,350 cap, balance $49.35
POSITION = {"fetched_utc": "2026-12-11T20:14:00Z", "project_cap_usd": 1350.0, "project_remaining_usd": 39.3132,
            "balance_usd": 49.35}


def grant() -> dict:
    """The $38 / $38 / $1 envelope as a grant would carry it (in memory: no grant is written)."""
    return {"_source": "fixture (no grant written)", "study": "DMR1-R", "status": "granted", "ceiling_usd": 38.0,
            "per_session_hard_cap_usd": 38.0, "teardown_reserve_usd": 1.0, "project_cumulative_cap_usd": 1350.0,
            "kinds": {KIND: {"per_arm": {ARM: {"per_session_hard_cap_usd": 38.0, "driver_minutes": 1869.9,
                                               "unit_deadline_hours": 28.07, "attempt_rule": VT.attempt_rule()}}}}}


def after(spent: float) -> tuple[dict, dict]:
    """The envelope and the position after earlier attempts spent ``spent`` (each closeout counted)."""
    env = {"ceiling_usd": 38.0, "spent_usd": spent, "remaining_usd": round(38.0 - spent, 4), "runs": []}
    pos = {**POSITION, "project_remaining_usd": round(POSITION["project_remaining_usd"] - spent, 4),
           "balance_usd": round(POSITION["balance_usd"] - spent, 4)}
    return env, pos


def launcher_fits(cap: float):
    return lambda minutes: VT._launcher_check(minutes, cap)["within_cap"]


# ---- the search ------------------------------------------------------------------------------------------------------

def test_the_float_bisection_loops_where_integer_ticks_end():
    """The replaced loop, run with a bound on its rounds: at $37.9076 it never ends (independently reproduced by the
    maintainer); the tick search ends on the same cap with the largest fitting tick."""
    fits = launcher_fits(37.9076)
    lo, hi, rounds = 60.0, 4000.0, 0
    while hi - lo > 0.1 and rounds < 200:
        mid = round((lo + hi) / 2, 1)
        lo, hi = (mid, hi) if fits(mid) else (lo, mid)
        rounds += 1
    assert rounds == 200 and (lo, hi) == (1865.3, 1865.4) and hi - lo > 0.1 and round((lo + hi) / 2, 1) == lo
    got = VT._driver_search(37.9076)
    assert got["driver_minutes"] == 1865.3 and got["search"]["evaluations"] < 30
    assert fits(1865.3) and not fits(1865.4)


def test_largest_tick_on_monotone_predicates():
    for t_star in (1, 2, 17, 999, 18698):
        assert AB.largest_tick(lambda t: t <= t_star, 18699) == t_star
    assert AB.largest_tick(lambda t: False, 100) is None              #: nothing fits: no answer, never a floor
    with pytest.raises(ValueError):
        AB.largest_tick(lambda t: True, 100)                          #: an upper bound that fits bounds nothing


@pytest.mark.parametrize("cap", [38.0, 36.0, 37.9076, 35.95])
def test_the_largest_tick_fits_and_the_next_does_not(cap):
    got = VT._driver_search(cap)
    fits = launcher_fits(cap)
    assert fits(got["driver_minutes"]) and not fits(got["next_tick_minutes"])
    assert got["all_in_usd"] <= cap < got["next_tick_all_in_usd"]
    assert round(got["next_tick_minutes"] - got["driver_minutes"], 1) == 0.1
    assert VT._max_driver_minutes(cap) == got["driver_minutes"]


def test_the_38_dollar_quote_through_the_launcher():
    got = VT._driver_search(38.0)
    assert (got["driver_minutes"], got["all_in_usd"], got["next_tick_all_in_usd"]) == (1869.9, 37.9981, 38.0001)
    assert VT._driver_search(36.0)["driver_minutes"] == 1768.9
    lc = VT._launcher_check(1869.9, 38.0)
    assert lc["within_cap"] and lc["disk_gb"] == 150 and lc["price_per_hour"] == 1.11
    t = AB.attempt_terms(VT.attempt_rule(), driver_minutes=1869.9, state=AB.resume_state(None, PLAN),
                         session=window(38.0))
    assert t["unit_deadline_hours"] == 28.07 and t["feasible"]
    #: with the conservative start estimate (30 min of setup allowance + the 38.7 min pre-training bound) the session
    #: bound (1,679.7 min) is a little shorter than the unit deadline (1,684.2 min): 22.2% over the expected 22.92 h
    w = t["training_window"]
    assert (w["unit_deadline_minutes"], w["session_bound_minutes"], w["effective_minutes"]) == (1684.2, 1679.7, 1679.7)
    assert t["training_margin_fraction"] == 0.222 and w["training_reserve_minutes"] == 267.0


def test_boundary_caps_and_caps_too_small_to_start():
    at = VT._launcher_check(1869.9, 38.0)["all_in"]["all_in_usd"]                 #: 37.9981 exactly
    assert VT._driver_search(at)["driver_minutes"] == 1869.9
    assert VT._driver_search(round(at - 0.0001, 4))["driver_minutes"] == 1869.8
    one = VT._launcher_check(0.1, 38.0)["all_in"]["all_in_usd"]                   #: one tick: $1.0054
    assert VT._driver_search(one)["driver_minutes"] == 0.1
    for cap in (round(one - 0.0001, 4), 0.5, 0.0):
        with pytest.raises(AB.NoFeasibleAttempt):
            VT._driver_search(cap)


# ---- the attempt's terms from what is left (pure: the rule, a state, the minutes) -----------------------------------

PLAN = json.loads((VT.REPO / S.kind_plan(L.VARIANT, KIND, ARM)).read_text())


def window(cap: float, minutes: float | None = None) -> dict:
    """The billed window the launcher gives ``minutes`` (the largest the cap admits by default)."""
    minutes = VT._driver_search(cap)["driver_minutes"] if minutes is None else minutes
    lc = VT._launcher_check(minutes, cap)
    return AB.session_window(hard_terminate_minutes=lc["hard_terminate_minutes_exact"],
                             before_driver_minutes=lc["before_driver_minutes"], plan=PLAN)


def state(from_step=0, final=False, done=(), evidence=True) -> dict:
    return {"schema": AB.RESUME_SCHEMA, "fresh": not evidence,
            "units": {UNIT: {"from_step": from_step, "total_steps": 9701, "final_durable": final,
                             "modes": ["H-T", "H-N"], "modes_complete": list(done), "evidence": evidence}}}


def priced(cap: float, st: dict) -> dict:
    return AB.attempt_terms(VT.attempt_rule(), driver_minutes=VT._driver_search(cap)["driver_minutes"], state=st,
                            session=window(cap))


def test_the_remaining_work_decides_the_deadline_and_the_refusal():
    first = priced(38.0, state(evidence=False))
    assert (first["driver_minutes"], first["unit_deadline_hours"]) == (1869.9, 28.07)
    setup_failed = priced(37.65, state(evidence=False))                         #: $0.35 spent, no evidence
    assert setup_failed["driver_minutes"] == 1852.3 and setup_failed["unit_deadline_hours"] == 27.78
    assert setup_failed["training_need_minutes_expected"] == first["training_need_minutes_expected"]
    late = priced(15.00, state(from_step=9000))                                 #: a save point at 9,000
    assert late["feasible"] and late["remaining"]["from_step"] == 9000
    assert late["training_need_minutes_expected"] == pytest.approx(701 * 8.481 / 60 + 37.5 / 60, abs=0.01)
    assert late["training_window"]["of_which"]["restore"] == pytest.approx(167.75, abs=0.01)  #: the save point's
    assert not priced(10.00, state(from_step=9000))["feasible"]                 #: less money: its window is too short
    early = priced(15.00, state(from_step=7000))                                #: the same money, 2,701 steps left
    assert not early["feasible"] and "from step 7000" in early["why"]
    partial = priced(4.00, state(from_step=9701, final=True, done=["H-T"]))     #: only H-N left, nothing to train
    assert partial["feasible"] and partial["remaining"] == {"train": False, "from_step": 9701, "total_steps": 9701,
                                                            "modes_open": ["H-N"], "modes_complete": ["H-T"]}
    assert partial["post_training_minutes"] == 31.6 and partial["unit_deadline_hours"] == 0.0
    #: no training reserve: the final's floor-rate restore (64.2 min), the pre-training bound and the open evaluation
    assert "session_bound_minutes" not in partial["training_window"]
    assert partial["training_window"]["of_which"]["restore"] == pytest.approx(64.24, abs=0.01)
    assert not priced(3.00, state(from_step=9701, final=True, done=["H-T"]))["feasible"]
    with pytest.raises(AB.NoFeasibleAttempt, match="nothing to fund"):
        priced(4.00, state(from_step=9701, final=True, done=["H-T", "H-N"]))


def test_the_reviewers_resume_is_refused_by_the_drivers_session_deadline():
    """The independent review's counter-example: the save point at step 8,832, $7.30 left, 869 steps (123.46 min
    expected). The unit deadline alone (132.6 min) admits it; the driver's real window does not -- even at an elapsed
    time of 0, the hard terminate (386.11 min) less the reserve (16,019.8 s: one save point and the final at the floor
    rates and the closeout, from the plan) leaves 119.10 min."""
    w = window(7.30)
    assert w["training_reserve_seconds"] == 16019.8
    t = priced(7.30, state(from_step=8832))
    assert t["driver_minutes"] == 318.2 and round(w["hard_terminate_minutes"], 2) == 386.11
    assert t["training_need_minutes_expected"] == 123.46 and t["training_window"]["unit_deadline_minutes"] == 132.6
    assert w["hard_terminate_minutes"] - w["training_reserve_seconds"] / 60 == pytest.approx(119.1, abs=0.02)
    assert not t["feasible"] and t["training_window"]["binding"] == "session_deadline"
    assert t["training_window"]["effective_minutes"] < 119.1                       #: and the start is not at 0
    assert priced(12.00, state(from_step=8832))["feasible"]                       #: with $12.00 it fits
    #: the driver's own check, at the moment the trainer would start
    ok = AB.start_check(VT.attempt_rule()["training"], from_step=8832, total_steps=9701, deadline_seconds=119.1 * 60)
    assert not ok["fits"] and ok["need_seconds"] == pytest.approx(123.46 * 60, abs=1)
    assert AB.start_check(VT.attempt_rule()["training"], from_step=8832, total_steps=9701,
                          deadline_seconds=124 * 60)["fits"]


def test_the_cap_available_now_is_the_smallest_of_four():
    env, pos = after(0.0)
    a = AB.available_cap(per_session_cap_usd=38, teardown_reserve_usd=1, envelope_remaining_usd=env["remaining_usd"],
                         project_remaining_usd=pos["project_remaining_usd"], balance_usd=pos["balance_usd"])
    assert a["cap_usd"] == 38.0 and a["binding"] == "per_session_cap"
    env, pos = after(0.35)
    a = AB.available_cap(per_session_cap_usd=38, teardown_reserve_usd=1, envelope_remaining_usd=env["remaining_usd"],
                         project_remaining_usd=pos["project_remaining_usd"], balance_usd=pos["balance_usd"])
    assert a["cap_usd"] == 37.65 and a["binding"] == "envelope_remaining"
    a = AB.available_cap(per_session_cap_usd=38, teardown_reserve_usd=1, envelope_remaining_usd=38,
                         project_remaining_usd=30.009, balance_usd=49)
    assert a["cap_usd"] == 29.0 and a["binding"] == "project_remaining_less_reserve"   #: cents round down
    a = AB.available_cap(per_session_cap_usd=38, teardown_reserve_usd=1, envelope_remaining_usd=38,
                         project_remaining_usd=39, balance_usd=20.5)
    assert a["cap_usd"] == 19.5 and a["binding"] == "balance_less_reserve"


# ---- the four states through the real driver and the session's pricing ($0) ---------------------------------------

@pytest.fixture
def harness(tmp_path, monkeypatch):
    from stages.depth_recurrence.tests import test_depth_recurrence as TDR
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization.tests.test_takeover import FakeRelay
    TDR._eval_set_or_skip()
    relay = FakeRelay()
    monkeypatch.setattr(R, "run_online", relay)
    _, plan = TDR._plan_for(tmp_path, ARM, monkeypatch)
    return SimpleNamespace(tdr=TDR, plan=plan, relay=relay, tmp=tmp_path, logs=tmp_path / "logs")


def _stop_at(step: int):
    """A trainer that saves the given save point and stops at its deadline (exit 124)."""
    from stages.teacher_parent_initialization.tests.test_takeover import save_point

    def factory(trained):
        def train(cfg_path, *, resume, deadline_s, log):
            save_point(Path(json.loads(Path(cfg_path).read_text())["out_dir"]), step)
            return 124
        return train
    return factory


def _new_pod(h) -> None:
    shutil.rmtree(h.tmp / "pod", ignore_errors=True)


def _archive(h, name: str) -> str:
    return f"transfer/stage1_depth_recurrence/{name}/resume_{name}.tgz@" + hashlib.sha256(name.encode()).hexdigest()


def _price(h, archive: str | None, spent: float, cap: float | None = None) -> dict:
    env, pos = after(spent)
    g = grant()
    cap = cap if cap is not None else S.available(L.VARIANT, KIND, ARM, g, env, pos)["cap_usd"]
    return S.attempt(L.VARIANT, L.Authorization, KIND, ARM, hard_cap_usd=cap, resume=archive, g=g, env=env, pos=pos,
                     logs=h.logs, plan=h.plan)


def test_first_run_and_resume_after_a_setup_failure(harness, monkeypatch):
    h = harness
    first = _price(h, None, 0.0)
    assert (first["cap_usd"], first["driver_minutes"], first["unit_deadline_hours"]) == (38.0, 1869.9, 28.07)
    assert first["resume"]["fresh"] and first["launcher"]["all_in"]["all_in_usd"] == 37.9981
    #: attempt 1 refused at setup after $0.35: its secured evidence is empty; attempt 2 is priced from $37.65
    (h.tmp / "attempt1/store/out").mkdir(parents=True)
    arc = _archive(h, "attempt2")
    S.write_resume_record(L.VARIANT, KIND, ARM, arc, "attempt2", h.tmp / "attempt1", logs=h.logs, plan=h.plan)
    second = _price(h, arc, 0.35)
    assert second["cap_usd"] == 37.65 and second["available"]["binding"] == "envelope_remaining"
    assert (second["driver_minutes"], second["unit_deadline_hours"]) == (1852.3, 27.78)    #: never 1869.9 / 28.07
    assert second["remaining"]["from_step"] == 0 and second["resume"]["record"]["sha256"]
    assert second["launcher"]["all_in"]["all_in_usd"] <= 37.65
    #: the driver takes the empty evidence over and trains from step 0
    got = h.tdr._run(h.tmp, monkeypatch, ARM, h.tmp / "attempt2/store/out", resume=h.tmp / "attempt1/store/out")
    assert got["rc"] == 0 and [s["resume"] for s in got["seen"] if "resume" in s] == [False]


def test_the_driver_refuses_to_start_a_trainer_whose_remaining_training_does_not_fit(harness, monkeypatch):
    """The real driver with an artifact that binds an attempt's terms: after a save point at 9,000 (701 steps, 99.7
    min expected), a session whose hard deadline leaves 0.55 h after the driver's 4.45 h reserve refuses to start the
    trainer (the save point stays verified and unretired); with a 3 h unit deadline and no session deadline it starts
    from that save point."""
    import datetime as dt
    from stages.single_operator_budget.tests import test_single_operator_budget as SOB
    h = harness
    real = SOB._trainer
    monkeypatch.setattr(SOB, "_trainer", _stop_at(9000))
    out1 = h.tmp / "attempt1/store/out"
    assert h.tdr._run(h.tmp, monkeypatch, ARM, out1)["rc"] != 0
    monkeypatch.setattr(SOB, "_trainer", real)
    cond = {"attempt_terms": json.dumps({"training_rule": VT.attempt_rule()["training"]})}
    _new_pod(h)
    end = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    got = h.tdr._run(h.tmp, monkeypatch, ARM, h.tmp / "attempt2/store/out", resume=out1, conditions=cond,
                     extra_argv=("--session-deadline-utc", end))
    row = got["units"]["units"][UNIT]
    assert got["rc"] != 0 and not row["start_gate"]["fits"] and row["start_gate"]["from_step"] == 9000
    assert "not starting the trainer" in got["units"]["error"]["error"] and got["trained"] == []
    sp = json.loads((h.tmp / "attempt2/store/out" / UNIT / "savepoints.json").read_text())
    assert [r["step"] for r in sp if r.get("verified") and not r.get("removed")] == [9000]
    _new_pod(h)
    got = h.tdr._run(h.tmp, monkeypatch, ARM, h.tmp / "attempt3/store/out", resume=h.tmp / "attempt2/store/out",
                     conditions=cond, extra_argv=("--unit-deadline-hours", "3"))
    row = got["units"]["units"][UNIT]
    assert got["rc"] == 0 and row["start_gate"]["fits"] and row["resume_from"] == "step_009000"


def test_resume_from_a_durable_save_point(harness, monkeypatch):
    from stages.single_operator_budget.tests import test_single_operator_budget as SOB
    h = harness
    real = SOB._trainer
    monkeypatch.setattr(SOB, "_trainer", _stop_at(9000))
    out1 = h.tmp / "attempt1/store/out"
    got = h.tdr._run(h.tmp, monkeypatch, ARM, out1)
    assert got["rc"] != 0 and "deadline" in got["units"]["error"]["error"]
    st = AB.resume_state(out1, h.plan)
    assert st["units"][UNIT]["from_step"] == 9000 and not st["units"][UNIT]["final_durable"]
    arc = _archive(h, "attempt2")
    S.write_resume_record(L.VARIANT, KIND, ARM, arc, "attempt2", h.tmp / "attempt1", logs=h.logs, plan=h.plan)
    #: attempt 1 billed $23.00 before it stopped: $15.00 is left, and the 701 steps after 9,000 fit both deadlines
    second = _price(h, arc, 23.00)
    assert second["cap_usd"] == 15.0 and second["remaining"]["from_step"] == 9000
    assert second["driver_minutes"] == VT._driver_search(15.0)["driver_minutes"] and second["unit_deadline_hours"] < 9
    assert second["training_window"]["effective_minutes"] >= second["training_need_minutes_expected"]
    #: the same money with the save point at 7,000 is refused (the 2,701 steps left do not fit the deadline)
    rec_p = AB.resume_record_path(h.logs, arc)
    rec = json.loads(rec_p.read_text())
    rec["state"]["units"][UNIT]["from_step"] = 7000
    rec_p.write_text(json.dumps(rec))
    with pytest.raises(AB.NoFeasibleAttempt, match="from step 7000"):
        _price(h, arc, 23.00)
    #: the driver, on a new pod: the save point comes back from the relay and training resumes from it
    _new_pod(h)
    monkeypatch.setattr(SOB, "_trainer", real)
    got = h.tdr._run(h.tmp, monkeypatch, ARM, h.tmp / "attempt2/store/out", resume=out1)
    assert got["rc"] == 0, got["units"].get("error")
    runs = [s for s in got["seen"] if "resume" in s]
    assert runs == [{**runs[0], "resume": True, "resumed_from": "step_009000"}]


def test_resume_after_part_of_the_evaluation(harness, monkeypatch):
    h = harness
    out1 = h.tmp / "attempt1/store/out"
    got = h.tdr._run(h.tmp, monkeypatch, ARM, out1)
    assert got["rc"] == 0
    shutil.rmtree(out1 / UNIT / "evaluation_non_thinking")                    #: H-N never completed in attempt 1
    st = AB.resume_state(out1, h.plan)
    assert st["units"][UNIT]["final_durable"] and st["units"][UNIT]["modes_complete"] == ["H-T"]
    arc = _archive(h, "attempt2")
    S.write_resume_record(L.VARIANT, KIND, ARM, arc, "attempt2", h.tmp / "attempt1", logs=h.logs, plan=h.plan)
    second = _price(h, arc, 34.0)                                             #: $4.00 left
    assert second["cap_usd"] == 4.0 and second["remaining"]["train"] is False
    assert second["remaining"]["modes_open"] == ["H-N"] and second["unit_deadline_hours"] == 0.0
    with pytest.raises(AB.NoFeasibleAttempt, match="open evaluation"):
        _price(h, arc, 35.0)                                                  #: $3.00: 100.9 min < the 134.5 it needs
    #: the driver trains nothing, generates nothing more for the thinking set (its sealed generations are the ones
    #: attempt 1 made; only its completion record is rewritten for the new evidence directory) and completes the
    #: non-thinking set
    def sealed(out):
        return sorted((str(q.relative_to(out)), q.read_bytes()) for q in (out / UNIT / "evaluation_thinking").rglob("*")
                      if q.is_file() and q.name != "completion.json")
    ht = sealed(out1)
    _new_pod(h)
    out2 = h.tmp / "attempt2/store/out"
    got = h.tdr._run(h.tmp, monkeypatch, ARM, out2, resume=out1)
    assert got["rc"] == 0 and got["trained"] == [] and not [s for s in got["seen"] if "resume" in s]
    assert ht and sealed(out2) == ht
    assert [m for m in got["units"]["units"][UNIT]["evaluations"]] == ["H-T", "H-N"]
    assert AB.resume_state(out2, h.plan)["units"][UNIT]["modes_complete"] == ["H-N", "H-T"]


def test_a_resume_needs_its_record_and_the_record_its_archive(harness):
    h = harness
    with pytest.raises(S.SE.AuthorizationError, match="no resume record"):
        _price(h, _archive(h, "nowhere"), 0.35)
    (h.tmp / "attempt1/store/out").mkdir(parents=True)
    arc = _archive(h, "attempt2")
    p = S.write_resume_record(L.VARIANT, KIND, ARM, arc, "attempt2", h.tmp / "attempt1", logs=h.logs, plan=h.plan)
    doc = json.loads(p.read_text())
    doc["archive"] = _archive(h, "other")[: -64] + arc[-64:]
    p.write_text(json.dumps(doc))
    with pytest.raises(S.SE.AuthorizationError, match="records"):
        _price(h, arc, 0.35)
    assert not (VT.REPO / L.VARIANT.logs / "resume").exists()                 #: nothing written into the repository


def test_an_attempt_above_the_cap_available_now_is_refused(harness):
    with pytest.raises(AB.NoFeasibleAttempt, match="one attempt may be issued at now"):
        _price(harness, None, 0.35, cap=38.0)                                  #: the first attempt's cap, reused


# ---- the chain: artifact -> launch minutes -> gate -> the driver's deadline ------------------------------------

def _artifact_conditions(at: dict, resume: str = "") -> dict:
    return {**L.kind_conditions(KIND, arm=ARM), "kind": KIND, "arm": ARM, "resume_from": resume,
            "attempt_terms": json.dumps(at, sort_keys=True)}


def test_the_artifacts_attempt_gives_the_launch_its_minutes_the_gate_and_the_drivers_deadline(harness, tmp_path):
    h = harness
    at = _price(h, None, 0.35)                                                #: 1,852.3 min, 27.78 h at $37.65
    auth = SimpleNamespace(stage_conditions=_artifact_conditions(at), hard_cap_usd=at["cap_usd"])
    launch = S.launch_spec(L.VARIANT, L.Authorization, KIND, at["driver_minutes"], None, ARM)
    ctx = SimpleNamespace(auth=auth, args=SimpleNamespace(run_id="v3_mse_train_fixture", dry_run=True, max_price=1.11),
                          evidence={"billed_window_deadline_utc": "2026-12-20T00:00:00Z"}, plan=None)
    cmd = launch.command(ctx, None)
    assert f"--unit-deadline-hours {at['unit_deadline_hours']} " in cmd and "--unit-deadline-hours 28.07" not in cmd
    gate = next(f for f in S.gates(L.VARIANT, ARM) if f.__name__ == "the_launch_is_the_artifacts_attempt")
    pricing = S.launcher_pricing(L.VARIANT, L.Authorization, KIND, ARM, 1.11)
    ctx.plan = pricing(at["driver_minutes"])["plan"]
    ok, why = gate(ctx)
    assert ok, why
    ctx.plan = pricing(1869.9)["plan"]                                        #: the first attempt's minutes, reused
    ok, why = gate(ctx)
    assert not ok and "1852.3 driver minutes" in why
    ctx.plan, ctx.args.max_price = pricing(at["driver_minutes"])["plan"], 1.20
    assert not gate(ctx)[0]
    #: the CLI refuses, at $0 and before any provider call, a launch with other minutes or another archive
    art = tmp_path / "artifact.json"
    art.write_text(json.dumps({"stage_conditions": _artifact_conditions(at)}))
    base = ["launch", "--kind", KIND, "--arm", ARM, "--authorization", str(art), "--run-id", "v3_mse_train_fixture"]
    assert L.main(base + ["--minutes", "1869.9"]) == 11
    assert L.main(base + ["--resume-from", _archive(h, "attempt2")]) == 11


def test_a_kind_without_an_attempt_rule_keeps_the_grants_terms():
    g = copy.deepcopy(grant())
    del g["kinds"][KIND]["per_arm"][ARM]["attempt_rule"]
    env, pos = after(0.0)
    assert S.attempt(L.VARIANT, L.Authorization, KIND, ARM, hard_cap_usd=38.0, resume=None, g=g, env=env,
                     pos=pos) is None
    assert S.attempt_of(SimpleNamespace(stage_conditions={"kind": KIND})) is None


def test_the_real_issue_and_launch_commands_carry_a_recomputed_attempt(tmp_path, monkeypatch):
    """`launch.py issue` and `launch.py launch` themselves (`depth_merge.session.main`), with the grant, the envelope
    and the live position as fixtures (an attempt after a $0.35 setup failure) and a DRY-RUN artifact written to a
    temporary path: the artifact binds the recomputed attempt (1,852.3 driver minutes, 27.78 h at $37.65, never the
    first attempt's 1,869.9 / 28.07); a cap above what is left is refused at issue; the launch takes the artifact's
    minutes into the session it prices (stopped there: no runner, no provider call)."""
    from shared import study_engineering as SE
    from stages.reasoning_inheritance import layer_merge_launch as LML
    g = {**grant(), "granted_by": "fixture", "decision": "fixture (no grant written)", "gpus": {"NVIDIA L40S": 1.11},
         "gpu_count_max": 1}
    src = tmp_path / "grant_fixture.json"           #: the artifact hashes its grant's file: a temporary one
    src.write_text(json.dumps(g))
    g["_source"] = str(src)
    env, pos = after(0.35)

    def fixture_grant(*a, **k):
        return copy.deepcopy(g)
    monkeypatch.setattr(SE, "grant", fixture_grant)
    monkeypatch.setattr(S, "kind_grant", fixture_grant)
    #: the real kind is CLOSED since its unit completed (2026-12-13); this test exercises the chain on its fixture grant
    monkeypatch.setattr(SE, "require_kind_open", lambda *a, **k: None)
    monkeypatch.setattr(SE, "kind_closure", lambda *a, **k: None)
    monkeypatch.setattr(SE, "envelope", lambda *a, **k: dict(env))
    monkeypatch.setattr(SE, "live_position", lambda *a, **k: dict(pos))
    monkeypatch.setattr(LML, "reserve_problems", LML.reserve_problems)
    out = tmp_path / "artifact.json"
    base = ["--kind", KIND, "--arm", ARM, "issue", "--run-id", "v3_mse_train_fixture", "--expected-usd", "27.35",
            "--dry-run"]
    assert L.main(base + ["--hard-cap-usd", "38.0", "--out", str(tmp_path / "refused.json")]) == 11
    assert not (tmp_path / "refused.json").exists()
    assert L.main(base + ["--hard-cap-usd", "37.65", "--out", str(out)]) == 0
    sc = json.loads(out.read_text())["stage_conditions"]
    at = json.loads(sc["attempt_terms"])
    assert sc["dry_run"] == "true" and (at["cap_usd"], at["driver_minutes"], at["unit_deadline_hours"]) == \
        (37.65, 1852.3, 27.78)
    assert at["launcher"]["all_in"]["all_in_usd"] <= 37.65 and at["search"]["next_tick_all_in_usd"] > 37.65
    seen = {}

    def runner(study, factory, argv, **k):
        seen["minutes"] = factory().validation_minutes
        return 0
    monkeypatch.setattr(SE, "cli", runner)
    assert L.main(["--kind", KIND, "--arm", ARM, "launch", "--authorization", str(out), "--dry-run",
                   "--run-id", "v3_mse_train_fixture"]) == 0
    assert seen["minutes"] == 1852.3
    assert not (VT.REPO / L.VARIANT.logs / "runs/v3_mse_train_fixture").exists()



# ---- the authorization's source identity ------------------------------------------------------------------------------

def test_the_attempt_budget_is_part_of_the_authorizations_harness(tmp_path):
    """`attempt_budget.py` decides what an artifact binds and what the driver checks: it is in the study's harness
    files, so the digest the pod re-verifies (`SpendAuthorization.require_harness`) changes with it, and an artifact
    issued against one version refuses another."""
    from shared import study_engineering as SE
    from aadistill.governance.authorization import AuthorizationError, SpendAuthorization, harness_source_digest
    files = SE.harness_files(L.STUDY)
    assert "scripts/stages/stage-1/depth_merge/attempt_budget.py" in files
    assert "scripts/stages/stage-1/depth_merge/train_driver.py" in files
    for f in files:
        dst = tmp_path / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(VT.REPO / f, dst)
    d0 = harness_source_digest(tmp_path, files=files)["digest"]
    assert d0 == harness_source_digest(VT.REPO, files=files)["digest"]
    issued = SimpleNamespace(harness_source_files=files, harness_source_digest=d0)
    SpendAuthorization.require_harness(issued, tmp_path)
    mod = tmp_path / "scripts/stages/stage-1/depth_merge/attempt_budget.py"
    mod.write_text(mod.read_text() + "\n# changed\n")
    assert harness_source_digest(tmp_path, files=files)["digest"] != d0
    with pytest.raises(AuthorizationError, match="harness on disk digests"):
        SpendAuthorization.require_harness(issued, tmp_path)
