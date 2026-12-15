"""The relay ledger's capacity against the objects' REAL sizes (maintainer review 2026-12-15, P1: the capacity was the
formula sizes' peak while the mirror admits the real files, so each arm uploaded one save point and deferred the rest).

Replayed through the real code -- the FL plans, `session.training_relay_need` / `pair_relay_need`, `RelayLedger`,
`SavepointMirror`, `secure_final` / `final_room` -- with sparse files of V3-MSE-R's sealed sizes (nothing is written
for real) and a relay double that keeps each object's bytes."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from shared.pod import parallel_units as PU
from stages.depth_merge import session as S

REPO = Path(__file__).resolve().parents[5]
ARMS = ("depth_loop_rfl_mse", "depth_loop_ufl_mse")
V3_EV = REPO / "logs/stages/stage-1/depth_recurrence/runs/v3_mse_train_20261212_122313/evidence/depth_loop_real_mse-s20260726"
SAVES = [1104 * k for k in range(1, 9)]                 #: the plan's eight save points (save_every 1104, 9,701 steps)


def plan(arm):
    return json.loads((REPO / f"logs/stages/stage-1/depth_recurrence/plans/training_plan_{arm}.json").read_text())


def formula():
    return S.checkpoint_bytes(arm=ARMS[0])


def sealed_sizes():
    sp = json.loads((V3_EV / "savepoints.json").read_text())
    return sp[0]["bytes"], json.loads((V3_EV / "final.json").read_text())["bytes"]


def capacity(state=None, *, allowance=True, arms=ARMS):
    """The ledger capacity the launch passes (the need's peak): with the design's allowance (the fix) or at the formula
    sizes (what the review base computed)."""
    f = formula()
    needs = {}
    for a in arms:
        n = S.training_relay_need(a, plan(a), (state or {}).get(a, {}), f)
        if not allowance:
            from stages.single_operator_budget import launch as SL
            rot = SL.rotation_need(plan(a), (state or {}).get(a, {}), f)
            n = {**n, "trace": rot["trace"], "end_bytes": rot["end_bytes"],
                 "peak_bytes": max(rot["peak_bytes"], rot["end_bytes"] + n["archive_bytes"])}
        needs[a] = n
    if len(arms) == 1:
        return needs[arms[0]]["peak_bytes"]
    return S.pair_relay_need(needs, 0)["peak_bytes"]


class Relay:
    def __init__(self):
        self.objects, self.peak, self.handoff_fail, self.remove_fail = {}, 0, set(), set()

    def total(self):
        return sum(self.objects.values())

    def run_online(self, op, payload, timeout_s=0):
        if op == "put":
            sizes = {k: Path(v).stat().st_size for k, v in payload["files"].items()}
            self.objects[payload["prefix"]] = sum(sizes.values())
            self.peak = max(self.peak, self.total())
            return {"relay": "r", "prefix": payload["prefix"], "files_sha256": {k: "x" * 64 for k in sizes},
                    "bytes": sizes, "uploaded": sorted(sizes), "verified": True}
        if op == "remove":
            prefix = payload["record"]["prefix"]
            if prefix in self.remove_fail:
                return {"verified_absent": False, "error": "refused"}
            self.objects.pop(prefix, None)
            return {"verified_absent": True}
        raise AssertionError(op)


def _standin_sha(p) -> str:
    import hashlib
    import os
    st = Path(p).stat()
    return hashlib.sha256(f"{os.path.realpath(p)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()


@pytest.fixture()
def relay(monkeypatch, tmp_path):
    from stages.teacher_modes import a1_units as AU
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    rl = Relay()
    monkeypatch.setattr(R, "run_online", rl.run_online)
    #: sparse files: no hashing, but each file its own content stand-in (path, size, modification time) -- the ledger
    #: counts stored objects once per content, so one sha256 for every file would make them one object
    monkeypatch.setattr(R, "sha256_file", _standin_sha)
    monkeypatch.setattr(TD, "handoff", lambda rec, scratch, listing, msg, newest, d=None: {
        "verified": not any(u in listing for u in rl.handoff_fail)})
    monkeypatch.setattr(TD, "_sleep", lambda s: None)
    monkeypatch.setattr(AU, "completion", lambda o, config=None, steps=None: (Path(o) / "run_completion.json", None))
    monkeypatch.setenv(PU.LOCK_ENV, str(tmp_path / "relay.lock"))
    #: owned here so the ledger `ledger()` points the process at is unset again after the test (a later test's mirror
    #: must not find this test's ledger: process-global state)
    monkeypatch.setenv(PU.LEDGER_ENV, "")
    return rl


def sparse(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.truncate(size)


class Unit:
    """One arm's unit on the pod: the real mirror over sparse save points of the sealed sizes."""

    def __init__(self, tmp: Path, arm: str, alerts: list):
        from stages.teacher_parent_initialization import train_driver as TD
        self.arm, self.name = arm, f"{arm}-s20260726"
        self.pod, self.ev = tmp / "pod" / arm, tmp / "out" / arm / self.name
        self.pod.mkdir(parents=True, exist_ok=True)
        self.ev.mkdir(parents=True, exist_ok=True)
        self.mirror = TD.SavepointMirror(self.name, self.pod, self.ev, 9701, f"root/{arm}/{self.name}", attempt="A1",
                                         formula_bytes=formula()["save_point"],
                                         alert=lambda m: alerts.append(m))

    def save(self, step: int):
        files, _ = sealed_sizes()
        ck = self.pod / "checkpoints" / f"step_{step:06d}"
        for k, n in files.items():
            sparse(ck / k, int(n))
        (self.pod / "checkpoints" / "latest.txt").write_text(f"step_{step:06d}")
        return self.mirror.mirror_once()

    def durable(self):
        return [r["step"] for r in self.mirror.records() if r.get("verified") and not (r.get("removed") or {}).get(
            "verified_absent") and (r.get("handoff") or {}).get("verified")]

    def final(self, row: dict):
        from stages.single_operator_budget import train_driver as SD
        _, ff = sealed_sizes()
        model = self.pod / "final"
        for k, n in ff.items():
            sparse((self.pod if k == "run_completion.json" else model) / k, int(n))
        return SD.secure_final(self.name, model, self.pod, {"schedule": {"total_steps": 9701}}, self.ev,
                               f"root/{self.arm}/{self.name}", {**json.loads("{}"), "handoff_attempts": 1,
                                                                 "handoff_wait_seconds": 0, "upload_floor_bytes_per_second": 1e9,
                                                                 "download_floor_bytes_per_second": 1e9,
                                                                 "transfer_margin": 1.0, "listing_attempts": 1,
                                                                 "listing_wait_seconds": 0}, row, room_wait_s=0,
                               sleep=lambda s: None, formula_bytes=formula()["final_fp32"],
                               alert=lambda m: row.setdefault("alerts", []).append(m))


def ledger(tmp: Path, cap: int, arms=ARMS, allowance=True):
    oa = S.training_relay_need(ARMS[0], plan(ARMS[0]), {}, formula())["object_allowance_bytes"] if allowance else 0
    led = PU.RelayLedger.create(tmp / "ledger.json", capacity_bytes=cap, roots=[tmp / "out" / a for a in arms],
                                register=True, object_allowance_bytes=oa)
    os.environ[PU.LEDGER_ENV] = str(led.path)
    return led


def replay(tmp: Path, relay: Relay, *, allowance: bool) -> dict:
    """Both arms' eight save points, interleaved (A then B at each step), then both finals."""
    alerts: list = []
    cap = capacity(allowance=allowance)
    led = ledger(tmp, cap, allowance=allowance)
    us = {a: Unit(tmp, a, alerts) for a in ARMS}
    up = de = 0
    for step in SAVES:
        for a in ARMS:
            got = us[a].save(step)
            de += bool(got and got.get("deferred"))
            up += bool(got and got.get("verified"))
    return {"capacity": cap, "uploaded": up, "deferred": de, "last_durable": {a: max(us[a].durable(), default=0)
                                                                               for a in ARMS},
            "peak": relay.peak, "alerts": alerts, "units": us, "ledger": led}


def test_the_sealed_sizes_are_the_review_s(relay):
    files, ff = sealed_sizes()
    assert sum(files.values()) == 20_934_765_367 and sum(ff.values()) == 8_015_444_943
    assert formula()["save_point"] == 20_934_572_032 and formula()["final_fp32"] == 8_015_407_104


def test_before_the_fix_two_of_sixteen_save_points_upload_after_it_all_sixteen(tmp_path, relay, monkeypatch):
    before = replay(tmp_path / "before", relay, allowance=False)
    assert (before["uploaded"], before["deferred"]) == (2, 14) and before["last_durable"] == {a: 1104 for a in ARMS}
    assert any(m.startswith("RELAY_ROTATION_STALLED") for m in before["alerts"])           #: reported, not silent
    relay.objects.clear()
    relay.peak = 0
    after = replay(tmp_path / "after", relay, allowance=True)
    assert (after["uploaded"], after["deferred"]) == (16, 0) and after["last_durable"] == {a: 8832 for a in ARMS}
    assert after["peak"] <= after["capacity"] and not after["alerts"]
    #: then both finals, the first while the other arm still holds its last save point
    for a in ARMS:
        row = {}
        after["units"][a].final(row)
        assert row["final_ledger"]["fits"] and "final_above_bound" not in row
    assert relay.peak <= after["capacity"]


def test_a_failed_handoff_and_a_failed_removal_recover_inside_the_capacity(tmp_path, relay):
    alerts: list = []
    led = ledger(tmp_path, capacity())
    us = {a: Unit(tmp_path, a, alerts) for a in ARMS}
    for a in ARMS:
        us[a].save(1104)
    relay.handoff_fail.add(us[ARMS[0]].name)
    us[ARMS[0]].save(2208)                             #: A holds two (its handoff failed)
    got = us[ARMS[1]].save(2208)
    assert got["deferred"] and relay.total() <= led.doc["capacity_bytes"]
    relay.handoff_fail.clear()
    relay.remove_fail.add(f"root/{ARMS[0]}/{us[ARMS[0]].name}/savepoints/step_001104")
    us[ARMS[0]].save(3312)                             #: A's rotation completes, its old removal fails (held)
    relay.remove_fail.clear()
    for step in SAVES[2:]:
        for a in ARMS:
            us[a].save(step)
    assert {a: max(us[a].durable()) for a in ARMS} == {a: 8832 for a in ARMS}
    assert relay.peak <= led.doc["capacity_bytes"]


def _earlier(tmp: Path, relay: Relay, steps: tuple) -> dict:
    """An earlier attempt left these save points of each arm on the relay (the last one handed off)."""
    from stages.teacher_parent_initialization import train_driver as TD
    files, _ = sealed_sizes()
    state = {}
    for a in ARMS:
        u = Unit(tmp / "earlier", a, [])
        recs = []
        for step in steps:
            rec = {"tag": f"step_{step:06d}", "step": step, "verified": True, "prefix": f"root/{a}/{u.name}/savepoints/"
                   f"step_{step:06d}", "bytes": files, "files_sha256": {k: "x" for k in files}, "relay": "r",
                   "handoff": {"verified": step == steps[-1]}}
            relay.objects[rec["prefix"]] = sum(files.values())
            recs.append(rec)
        TD.write_json(u.mirror.path, recs)
        state[a] = {f"{a}-s20260726": {"save_points": list(steps)}}
    return state


def _finals(tmp: Path, relay: Relay, state: dict, arms, allowance: bool) -> bool:
    import shutil
    shutil.copytree(tmp / "earlier" / "out", tmp / f"w_{len(arms)}_{allowance}" / "out")
    work = tmp / f"w_{len(arms)}_{allowance}"
    held = dict(relay.objects)
    cap = capacity({a: state[a] for a in arms}, allowance=allowance, arms=arms)
    ledger(work, cap, arms=arms, allowance=allowance)
    ok = True
    for a in arms:
        try:
            Unit(work, a, []).final({})
        except Exception:  # noqa: BLE001 -- the review's refusal (no room for the final)
            ok = False
    relay.objects = held
    return ok


@pytest.mark.parametrize("arms", [ARMS[:1], ARMS], ids=["one_arm", "pair"])
def test_resuming_from_8832_puts_the_final_only_with_the_allowance(tmp_path, relay, arms):
    """The review's case: only 8,832 held; the remaining need is the final alone. At the formula size (the review base)
    the real final is 37,839 B over and refused; with the allowance it is put. (A pair now has room for both finals at
    once, review 2026-12-15 P1-2, so at the formula sizes the first final's 37,839 B fit beside the second's room.)"""
    state = _earlier(tmp_path, relay, (8832,))
    if len(arms) == 1:
        assert _finals(tmp_path, relay, state, arms, allowance=False) is False
    assert _finals(tmp_path, relay, state, arms, allowance=True) is True


def test_resuming_beside_two_held_save_points_frees_the_superseded_one_for_the_final(tmp_path, relay):
    state = _earlier(tmp_path, relay, (7728, 8832))
    assert _finals(tmp_path, relay, state, ARMS, allowance=True) is True


def test_true_lack_of_room_is_refused_and_reported(tmp_path, relay):
    alerts: list = []
    led = ledger(tmp_path, capacity() - 2 ** 30)       #: a GiB short of three save points
    us = {a: Unit(tmp_path, a, alerts) for a in ARMS}
    for step in SAVES[:3]:
        for a in ARMS:
            us[a].save(step)
    assert relay.peak <= led.doc["capacity_bytes"]
    assert any(m.startswith("RELAY_DEFERRED") for m in alerts) and any(m.startswith("RELAY_ROTATION_STALLED")
                                                                       for m in alerts)
    assert (us[ARMS[0]].ev / "relay_alerts.jsonl").is_file() or (us[ARMS[1]].ev / "relay_alerts.jsonl").is_file()


def test_an_object_above_its_bound_is_reported(tmp_path, relay):
    alerts: list = []
    ledger(tmp_path, capacity() * 2)
    u = Unit(tmp_path, ARMS[0], alerts)
    files, _ = sealed_sizes()
    ck = u.pod / "checkpoints" / "step_001104"
    for k, n in files.items():
        sparse(ck / k, int(n) + (2 ** 21 if k == "trainer_state.pt" else 0))          #: 2 MiB over the formula
    (u.pod / "checkpoints" / "latest.txt").write_text("step_001104")
    u.mirror.mirror_once()
    assert any(m.startswith("RELAY_OBJECT_ABOVE_BOUND") for m in alerts)


def test_the_launch_check_replays_the_measured_sizes():
    f = formula()
    needs = {a: S.training_relay_need(a, plan(a), {}, f) for a in ARMS}
    pair = S.pair_relay_need(needs, 2 ** 30)
    assert pair["object_allowance_bytes"] == 2 ** 20 and pair["measured"]["fits"]
    assert pair["peak_bytes"] == 3 * (f["save_point"] + 2 ** 20)
    assert pair["measured"]["peak_bytes"] == 3 * 20_934_765_367
