#!/usr/bin/env python3
"""The relay-capacity replay of the maintainer review (2026-12-15, P1): the SAME inputs run through the code of any tree
(``--code-root``: this repository by default, or a worktree of the review base ``d39cd8c9``), $0, sparse files.

    .venv/bin/python scripts/stages/stage-1/depth_recurrence/fl_capacity_replay.py [--code-root <tree>] [--out <json>]

Inputs (the same for every tree): the two FL arms' training plans and formula sizes as the tree derives them; V3-MSE-R's
sealed save point and final sizes (files of exactly those byte counts, sparse); a relay double that keeps every
object's bytes. Real code of the tree: `session.training_relay_need` / `pair_relay_need` (the capacity the launch passes
to the pod), `parallel_units.RelayLedger`, `SavepointMirror`, `secure_final` / `final_room`.

Scenarios: both arms' eight save points interleaved; the same with arm A's handoff failing once; a one-arm and a pair
resume from step 8,832 putting the final(s).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ARMS = ("depth_loop_rfl_mse", "depth_loop_ufl_mse")
SAVES = [1104 * k for k in range(1, 9)]
V3 = "logs/stages/stage-1/depth_recurrence/runs/v3_mse_train_20261212_122313/evidence/depth_loop_real_mse-s20260726"


def setup(root: Path):
    for p in ("src", "scripts", "scripts/stages/stage-1"):
        sys.path.insert(0, str(root / p))


def sparse(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.truncate(size)


class Relay:
    def __init__(self):
        self.objects, self.peak, self.handoff_fail = {}, 0, set()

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
            self.objects.pop(payload["record"]["prefix"], None)
            return {"verified_absent": True}
        raise AssertionError(op)


def run(root: Path) -> dict:
    setup(root)
    from shared.pod import parallel_units as PU
    from stages.depth_merge import session as S
    from stages.single_operator_budget import train_driver as SD
    from stages.teacher_modes import a1_units as AU
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    rl = Relay()
    R.run_online = rl.run_online
    R.sha256_file = lambda p: "f" * 64
    TD.handoff = lambda rec, scratch, listing, msg, newest, d=None: {"verified": not any(u in listing for u in rl.handoff_fail)}
    TD._sleep = lambda s: None
    AU.completion = lambda o, config=None, steps=None: (Path(o) / "run_completion.json", None)
    plans = {a: json.loads((root / f"logs/stages/stage-1/depth_recurrence/plans/training_plan_{a}.json").read_text())
             for a in ARMS}
    sp_files = json.loads((root / V3 / "savepoints.json").read_text())[0]["bytes"]
    fin_files = json.loads((root / V3 / "final.json").read_text())["bytes"]
    sizes = S.checkpoint_bytes(arm=ARMS[0])
    dur = {**TD.DURABILITY, "handoff_attempts": 1, "handoff_wait_seconds": 0}

    def capacity(state: dict, arms) -> int:
        needs = {a: S.training_relay_need(a, plans[a], state.get(a, {}), sizes) for a in arms}
        return needs[arms[0]]["peak_bytes"] if len(arms) == 1 else S.pair_relay_need(needs, 0)["peak_bytes"]

    def units(tmp: Path, arms, cap: int):
        led = PU.RelayLedger.create(tmp / "ledger.json", capacity_bytes=cap, roots=[tmp / "out" / a for a in arms],
                                    register=True)
        os.environ[PU.LEDGER_ENV] = str(led.path)
        os.environ[PU.LOCK_ENV] = str(tmp / "relay.lock")
        out = {}
        for a in arms:
            name = f"{a}-s20260726"
            pod, ev = tmp / "pod" / a, tmp / "out" / a / name
            pod.mkdir(parents=True, exist_ok=True)
            ev.mkdir(parents=True, exist_ok=True)
            out[a] = {"name": name, "pod": pod, "ev": ev,
                      "mirror": TD.SavepointMirror(name, pod, ev, 9701, f"root/{a}/{name}", attempt="A1")}
        return out

    def save(u, step):
        ck = u["pod"] / "checkpoints" / f"step_{step:06d}"
        for k, n in sp_files.items():
            sparse(ck / k, int(n))
        (u["pod"] / "checkpoints" / "latest.txt").write_text(f"step_{step:06d}")
        return u["mirror"].mirror_once()

    def durable(u):
        return max([r["step"] for r in u["mirror"].records() if r.get("verified") and not (r.get("removed") or {}).get(
            "verified_absent") and (r.get("handoff") or {}).get("verified")], default=0)

    def final(u, a):
        model = u["pod"] / "final"
        for k, n in fin_files.items():
            sparse((u["pod"] if k == "run_completion.json" else model) / k, int(n))
        row = {}
        try:
            SD.secure_final(u["name"], model, u["pod"], {"schedule": {"total_steps": 9701}}, u["ev"],
                            f"root/{a}/{u['name']}", dur, row, room_wait_s=0, sleep=lambda s: None)
            return "put"
        except Exception as exc:  # noqa: BLE001
            return f"refused: {str(exc)[:160]}"

    res = {"code_root": str(root), "formula_sizes": {k: int(sizes[k]) for k in ("save_point", "final_fp32")},
           "real_sizes": {"save_point": sum(int(v) for v in sp_files.values()),
                          "final": sum(int(v) for v in fin_files.values())}}
    for label, fail_once in (("eight_save_points_each", False), ("eight_each_with_a_failed_handoff", True)):
        with tempfile.TemporaryDirectory() as t:
            rl.objects.clear()
            rl.peak = 0
            cap = capacity({}, ARMS)
            us = units(Path(t), ARMS, cap)
            up = de = 0
            for step in SAVES:
                if fail_once:
                    if step == 2208:
                        rl.handoff_fail.add(us[ARMS[0]]["name"])
                    if step == 3312:
                        rl.handoff_fail.clear()
                for a in ARMS:
                    got = save(us[a], step)
                    up += bool(got and got.get("verified") and not got.get("deferred"))
                    de += bool(got and got.get("deferred"))
            last = {a: durable(us[a]) for a in ARMS}            #: before the finals retire the save points
            fins = {a: final(us[a], a) for a in ARMS}
            res[label] = {"capacity_bytes": cap, "uploads": up, "deferred": de,
                          "last_durable_step_before_the_finals": last, "finals": fins,
                          "relay_peak_bytes": rl.peak, "peak_within_capacity": rl.peak <= cap}
    for label, arms in (("one_arm_resume_from_8832", ARMS[:1]), ("pair_resume_from_8832", ARMS)):
        with tempfile.TemporaryDirectory() as t:
            rl.objects.clear()
            rl.peak = 0
            tmp = Path(t)
            state = {}
            for a in arms:
                name = f"{a}-s20260726"
                ev = tmp / "out" / a / name
                ev.mkdir(parents=True, exist_ok=True)
                rec = {"tag": "step_008832", "step": 8832, "verified": True, "prefix": f"root/{a}/{name}/savepoints/"
                       "step_008832", "bytes": sp_files, "files_sha256": {k: "x" for k in sp_files}, "relay": "r",
                       "handoff": {"verified": True}}
                rl.objects[rec["prefix"]] = sum(int(v) for v in sp_files.values())
                (ev / "savepoints.json").write_text(json.dumps([rec]))
                state[a] = {name: {"save_points": [8832]}}
            cap = capacity(state, arms)
            us = units(tmp, arms, cap)
            res[label] = {"capacity_bytes": cap, "finals": {a: final(us[a], a) for a in arms}}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--code-root", default=str(Path(__file__).resolve().parents[4]))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    doc = run(Path(a.code_root).resolve())
    print(json.dumps(doc, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
