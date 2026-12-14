#!/usr/bin/env python3
"""Variant 1's storage, from the build to the training session's closeout, in the drivers' real order ($0).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_merge/storage.py \\
        [--write]        # reads the relay's live headroom (LFS batch endpoint, nothing sent) and its inventory

`sequence` is the relay's net change over the chain, step by step, against what it holds NOW (whose bytes are
already in the quota, so the live headroom excludes them): the build puts the init and the statistics; the training
session runs SOB1's depth rotation from an empty state (`single_operator_budget.launch.rotation_need`: each save
point uploaded while the previous one is still there, the final uploaded while the last save point is there, then
the save points go; seed 1's final stays while seed 2 rotates); each session's closeout archive. The dev box's side
is each session's evidence bound (`session.evidence_bound_gib`). `need_bytes` -- the chain's peak plus the design's
margin -- is what a first build session's launch gate asks the relay for (`session.relay_room`), so the init is never
built for a training session that would not fit. A build TAKEOVER asks for what the chain still adds (`remaining`:
the chain less each product the attempt holds on the relay under this identity, at the chain's own count), against a
live headroom that already excludes those products -- the same margin, never the whole chain twice.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_merge import common as DC  # noqa: E402

GIB = 2 ** 30
RECORD = DC.LOGS / "plans/storage_plan.json"
GROUPS_HELD = ("statistics", "init")


def sizes(root: Path = REPO, arm: str | None = None) -> dict:
    from stages.depth_merge import session as S
    return S.checkpoint_bytes(root, arm=arm)


def sequence(root: Path = REPO, arm: str = "depth_merge") -> dict:
    """The chain's relay steps (net bytes added vs now) and the dev box's bound (module docstring): ``arm``'s build
    (its init at its own size and the statistics bound), then its training session's rotation -- SOB1's depth units
    of the arm's seeds, at the arm's sizes."""
    from stages.depth_merge import session as S
    from stages.single_operator_budget import launch as SL
    d = DC.design_of(arm)
    sz = sizes(root, arm)
    st = d["storage"]
    build = int(sz["init_bf16"]) + int(st["statistics_bytes_bound"])
    archive = int(st["closeout_archive_bytes_bound"])
    src = json.loads((root / d["baseline"]["training_plan"]["path"]).read_text())
    seeds = [int(x) for x in ((d["arms"].get(arm) or {}).get("seeds") or d["training"]["seeds"])]
    src = {**src, "units": [u for u in src["units"] if int(u["seed"]) in seeds],
           "unit_order": [n for n in src["unit_order"] if any(u["unit"] == n and int(u["seed"]) in seeds
                                                              for u in src["units"])]}
    rot = SL.rotation_need(src, {}, sz)
    steps, net = [], 0

    def add(what, delta):
        nonlocal net
        net += int(delta)
        steps.append({"step": what, "net_bytes": net, "net_gib": round(net / GIB, 2)})
    add("build: the init (bf16) and the statistics put", build)
    add("build closeout: its evidence archive", archive)
    for t in rot["trace"]:
        #: SOB1's depth units ARE this arm's units outside the declared fields (plan.py): the same rotation
        steps.append({"step": "training: " + t["step"].replace(DC.SOB1_DEPTH, arm),
                      "net_bytes": build + archive + t["net_bytes"],
                      "net_gib": round((build + archive + t["net_bytes"]) / GIB, 2)})
    net = build + archive + rot["end_bytes"]
    add("training closeout: its evidence archive", archive)
    peak = max(s["net_bytes"] for s in steps)
    margin = int(float(st["relay_margin_gib"]) * GIB)
    dev = {k: S.evidence_bound_gib(k, S_variant()) for k in (*S_variant().build_kinds, *S_variant().train_kinds)}
    return {"relay": {"steps": steps, "peak_bytes": peak, "peak_gib": round(peak / GIB, 2), "end_bytes": net,
                      "end_gib": round(net / GIB, 2), "margin_bytes": margin, "need_bytes": peak + margin,
                      "need_gib": round((peak + margin) / GIB, 2),
                      "peak_at": max(steps, key=lambda s: s["net_bytes"])["step"]},
            "dev_box": {"evidence_bound_gib": dev, "peak_gib": max(dev.values()),
                        "rule": "one session's evidence, pull archive and teardown archive at a time (evidence_bound_gib)"},
            "sizes": {k: v for k, v in sz.items() if k != "rule"},
            "rule": "net bytes the relay must accept vs what it holds now, in the drivers' order (module docstring)"}


V2_RECORD = DC.RECURRENCE_LOGS / "plans/storage_plan.json"
#: storage option (a), executed 2026-11-28 (the maintainer's decision; logs/maintenance/storage/
#: dmr1_storage_option_a_20261128.json): V1 seed 2's save point and SOB1's two init relay duplicates are retired
RETIRED_20261128 = "logs/maintenance/storage/dmr1_storage_option_a_20261128.json"


V2_ORDER = ("depth_loop_kept", "depth_loop_split")


def v2_sequence(root: Path = REPO, order: tuple[str, ...] = V2_ORDER) -> dict:
    """Variant 2's relay steps in ``order`` against what the relay holds now, under the registered two-copy rotation:
    each session at its own arm's checkpoint sizes (V2-D 16 blocks, V2-M v1-new's 18); an earlier session's final and
    archive stay on the relay while the next one rotates. Each session's need is `session.training_relay_need` -- the
    computation its launch gate makes -- from an empty state (a first run)."""
    from stages.depth_merge import plan as PL
    from stages.depth_merge import session as S
    steps, net, sessions = [], 0, {}
    for arm in order:
        plan = json.loads(PL.out_path(arm).read_text())
        need = S.training_relay_need(arm, plan, {}, sizes(root, arm))
        for s in need["trace"]:
            steps.append({"step": f"{arm}: {s['step']}", "net_bytes": net + s["net_bytes"],
                          "net_gib": round((net + s["net_bytes"]) / GIB, 2)})
        sessions[arm] = {"held_before_bytes": net, **{k: v for k, v in need.items() if k != "trace"}}
        net += need["end_bytes"] + need["archive_bytes"]
        steps.append({"step": f"{arm} closeout: its evidence archive", "net_bytes": net, "net_gib": round(net / GIB, 2)})
    return {"order": list(order), "steps": steps, "sessions": sessions, "held_after_both_bytes": net,
            "rotation": "registered two-copy (no single-copy branch exists)",
            "rule": "each session's need = session.training_relay_need (the launch gate's computation)"}


#: the relay's objects by group (`inventory`): why each stays, or what it would take to free it
INVENTORY_RULES = (
    ("durable/stage1_depth_merge/depth_merge/depth_merge-s20260726", "RETIRED", "V1 seed 1's final (M): its weights "
     "retired 2026-11-29 on the maintainer's decision (tombstone DMR1-M_ed0ee3e1841e5982); its sealed sets and records "
     "stay; what is left here are small non-LFS files"),
    ("durable/stage1_depth_merge/depth_merge/init", "RETIRED", "V1's training-pre init: retired 2026-11-29 on the "
     "maintainer's decision (tombstone DMR1-M_99f638218762ee3d); its records and statistics stay"),
    ("durable/stage1_depth_merge/depth_merge/statistics", "KEEP", "V1's build statistics (the init's provenance)"),
    ("durable/stage1_depth_merge/depth_merge_split/init", "RETIRED", "v1-new's training-pre init (V2-M's base, kept, "
     "maintainer 2026-11-29): relocated to the dev box 2026-12-04 under option A (maintainer brief, eighth round), "
     "verified there, relay copy removed (tombstone relay_dms_option_a_v1new_init_*; "
     "logs/stages/stage-1/depth_merge/storage/init_depth_merge_split.json)"),
    ("durable/stage1_depth_merge/depth_merge_split/depth_merge_split-s20260726", "RETIRED", "v1-new's trained final "
     "(kept 2026-11-29); retired 2026-12-06 (maintainer: historical checkpoints with their results may be deleted) for "
     "depth_end_residual_selection's training peak, tombstone relay_20261206_dmr1_depth_merge_split_s20260726_final; "
     "its records and sealed sets stay"),
    ("durable/stage1_depth_merge/depth_merge_split/statistics", "KEEP", "v1-new's build statistics (the init's "
     "provenance)"),
    ("durable/stage1_single_operator_budget/depth_only/init", "RETIRED", "D's init 76c8ca19... (V2-D's base): "
     "relocated to the dev box 2026-12-05 (storage/init_depth_only.json), its relay copy removed; the dev-box weights "
     "retired 2026-12-08 (maintainer: R is the depth baseline, D a historical control; tombstone "
     "devbox_20261208_sob1_depth_only_init); its records and tensor digests stay"),
    ("durable/stage1_single_operator_budget/residual_width/init", "KEEP", "the init's mapping files (no dev-box "
     "copy); its init/ copy was retired 2026-11-28"),
    ("durable/stage1_single_operator_budget/ffn_attention/init", "KEEP", "the init's mapping file (no dev-box copy); "
     "its init/ copy was retired 2026-11-28"),
    ("durable/stage1_depth_recurrence/depth_loop_kept/depth_loop_kept-s20260726/final", "RETIRED", "V2-D's trained "
     "final (dmr1_loop_train_20261129_142639, kept, maintainer 2026-11-29): relocated to the dev box 2026-12-04 under "
     "option A (maintainer brief, eighth round), verified there, relay copy removed (tombstone "
     "relay_dms_option_a_v2d_final_*; logs/stages/stage-1/depth_recurrence/storage/finals_depth_loop_kept.json); the "
     "dev-box copy's weights retired 2026-12-06 (maintainer, dev-box disk; tombstone "
     "devbox_20261206_dmr1_depth_loop_kept_s20260726_final)"),
    ("durable/stage1_depth_margin_selection/depth_margin_real/init", "RETIRED", "R's untrained 16-layer init "
     "a16c81ad... (dms_select_20261203_183219; the depth baseline's init, protected): relocated to the dev box "
     "2026-12-14 for Phase B's relay room (maintainer brief 2026-12-15), verified there, relay copy removed (tombstone "
     "relay_phase_b_r_init_*; logs/stages/stage-1/depth_margin_selection/storage/init_depth_margin_real.json)"),
    ("durable/stage1_depth_margin_selection/depth_margin_real/depth_margin_real-s20260801/final", "RETIRED", "R's "
     "seed-20260801 final c3e85848... (the depth baseline's comparator at 20260801, protected): relocated to the dev "
     "box 2026-12-14 (maintainer brief 2026-12-15), verified there, relay copy removed (tombstone "
     "relay_phase_b_r_s20260801_final_*; storage/finals_depth_margin_real_s20260801.json)"),
    ("durable/stage1_depth_recurrence/depth_loop_real_mse/depth_loop_real_mse-s20260726/final", "RETIRED", "V3-MSE-R's "
     "final 8eef0301... (the FL recoveries' control, protected): relocated to the dev box 2026-12-14 (maintainer brief "
     "2026-12-15), verified there, relay copy removed (tombstone relay_phase_b_v3_mse_r_final_*; "
     "logs/stages/stage-1/depth_recurrence/storage/finals_depth_loop_real_mse.json)"),
    ("durable/stage1_depth_margin_selection/depth_margin_mix/init", "KEEP", "v1.1-mix's selected untrained 16-layer "
     "init (c9912f82... / 71a5930d...; R with teacher blocks 8-9 merged by Alpha at block 8; "
     "dms_mix_select_20261208_204404): the input of its single-seed recovery (dms_train_mix), kept for later analysis "
     "(maintainer 2026-12-09)"),
    ("durable/stage1_depth_margin_selection/depth_margin_mix/depth_margin_mix-s20260726/final", "KEEP", "v1.1-mix's "
     "seed-20260726 final (dms_train_mix), its only copy: kept for later analysis (maintainer 2026-12-09)"),
    ("durable/stage1_depth_margin_selection/depth_margin_grad/init", "RETIRED", "the pure-gradient arm's 16-layer init "
     "0e9f2b51... (dms_select_20261203_183219): deleted 2026-12-07 for the real-margin second seed's training peak "
     "(maintainer; tombstone relay_20261207_dms_depth_margin_grad_init); its init record stays"),
    ("durable/stage1_depth_residual_selection/depth_residual/init", "RETIRED", "the residual arm's 16-layer init "
     "52e2a262... (drs_select_20261205_122840, artifact 04f38895...): deleted 2026-12-08 on the maintainer's cleanup "
     "decision (tombstone relay_20261208_drs_depth_residual_init); its init record and results stay"),
    ("durable/stage1_depth_residual_selection/depth_residual/depth_residual-s20260726/final", "RETIRED", "the residual "
     "arm's trained final e5797762... (drs_train_20261205_131358): deleted 2026-12-08 on the maintainer's cleanup "
     "decision (tombstone relay_20261208_drs_depth_residual_s20260726_final); its sealed sets and records stay"),
    ("durable/stage1_depth_end_residual_selection/depth_end_residual/init", "RETIRED", "the end-residual arm's "
     "16-layer init 51fe0f17... (ders_select_20261206_120129): deleted 2026-12-08 on the maintainer's cleanup decision "
     "(tombstone relay_20261208_ders_depth_end_residual_init); its init record and results stay"),
    ("durable/stage1_depth_end_residual_selection/depth_end_residual/depth_end_residual-s20260726/final", "RETIRED",
     "the end-residual arm's trained final 2c207a3a... (ders_train_20261206_151957): deleted 2026-12-08 on the "
     "maintainer's cleanup decision (tombstone relay_20261208_ders_depth_end_residual_s20260726_final); its sealed "
     "sets and records stay"),
    ("durable/stage1_depth_recurrence/depth_loop_split/depth_loop_split-s20260726/final", "RETIRED", "V2-M's trained "
     "final (dmr1_loop_train_20261201_143710; kept 2026-11-30); retired 2026-12-06 (maintainer: historical checkpoints "
     "with their results may be deleted) for depth_end_residual_selection's training peak, tombstone "
     "relay_20261206_dmr1_depth_loop_split_s20260726_final; its records and sealed sets stay"),
    ("permanent_controls/", "KEEP", "permanent controls (protected)"),
    ("stage1/qwen3_0p6b_init_v0/", "KEEP", "the canonical 0.6B init and its random baseline (anchors)"),
    ("stage0_calvol/finalists/", "KEEP", "named by Stage-2 configs"),
    ("transfer/wheelhouse_", "KEEP", "the pods' environments (every session installs from them)"),
    ("transfer/stage3_sr/A-MIX-6cat-sr", "KEEP", "V2's training pack (relay input of every training session)"),
)


def inventory(root: Path = REPO) -> dict:
    """Every LFS object on the relay grouped by `INVENTORY_RULES` ($0, read-only): bytes per group and its rule; the
    rest is listed as unclassified with its bytes (not proposed: its consumers are not audited here)."""
    from huggingface_hub import HfApi
    from shared.deployment import MAIN_RELAY
    tok = Path(os.path.expanduser("~/.cache/huggingface/token")).read_text().strip()
    groups: dict[str, dict] = {}
    for f in HfApi(token=tok).list_lfs_files(MAIN_RELAY):
        name = f.filename or ""
        rule = next((r for r in INVENTORY_RULES if name.startswith(r[0])), None)
        key = rule[0] if rule else "/".join(name.split("/")[:3])
        g = groups.setdefault(key, {"bytes": 0, "objects": 0, "class": rule[1] if rule else "UNCLASSIFIED",
                                    "why": rule[2] if rule else "small or unrelated; consumers not audited here"})
        g["bytes"] += int(f.size)
        g["objects"] += 1
    for g in groups.values():
        g["gib"] = round(g["bytes"] / GIB, 3)
    total = sum(g["bytes"] for g in groups.values())
    by = {c: round(sum(g["bytes"] for g in groups.values() if g["class"] == c) / GIB, 2)
          for c in ("KEEP", "RETIRED", "UNCLASSIFIED")}
    return {"groups": dict(sorted(groups.items(), key=lambda kv: -kv[1]["bytes"])), "total_gib": round(total / GIB, 2),
            "by_class_gib": by}


def v2_plan(live_state: dict, root: Path = REPO, dev_box: dict | None = None, inv: dict | None = None) -> dict:
    """Variant 2's storage (2026-11-29): for each order of the two sessions, each session's need
    (`session.training_relay_need`) against the headroom it would find, as is and with each standing-rule-eligible
    object freed first; a takeover's need; the dev box. Nothing is deleted or bought by this plan."""
    #: V2-D (dmr1_loop_train_20261129_142639, 2026-11-30) and V2-M (dmr1_loop_train_20261201_143710, 2026-12-02) are
    #: complete: both finals are in the live usage and both rotations are gone, so no session is left to fit and no
    #: takeover to price; what remains is the live inventory and each session's registered need (the sequence)
    out, take = {}, {}
    seq = v2_sequence(root)
    return {"schema": "aadistill.dmr1.v2_storage_plan/v5", "variant": "DMR1-R",
            "recorded_utc": live_state.get("utc"),
            "v2d": "COMPLETE 2026-11-30 (dmr1_loop_train_20261129_142639): its final is held in the live usage; its "
                   "save points were removed by the rotation",
            "v2m": "COMPLETE 2026-12-02 (dmr1_loop_train_20261201_143710, resumed from attempt 2's save point 6,624): "
                   "its final is held in the live usage; its save points were removed by the rotation",
            "live": live_state, "dev_box_live": dev_box, "sequence": seq,
            "orders": out, "takeover": take, "inventory": inv,
            "freeable": {k: {"gib": round(v[0] / GIB, 2), "after": v[1], "what": v[2]} for k, v in FREEABLE.items()},
            "kept": KEPT_FOR_V2,
            "storage_option_a": RETIRED_20261128,
            "rule": "the registered two-copy rotation; need = session.training_relay_need (rotation peak or end + "
                    "archive, + the registered margin), the launch gate's computation; headroom = the live LFS "
                    "bisection; nothing is deleted or bought by this plan"}


#: the sessions of the three-unit programme (v1-new's build and training, V2-D, V2-M), as `program` sequences them
SESSIONS = {"v1new_build": ("build", "depth_merge_split"), "v1new_train": ("train", "depth_merge_split"),
            "v2d": ("train", "depth_loop_kept"), "v2m": ("train", "depth_loop_split")}


def session_need(name: str, root: Path = REPO) -> dict:
    """One session's relay need as ITS launch gate computes it (first run), and what it leaves held after it:
    a build asks for its whole chain (`sequence`: its products and the training rotation after them, + the margin)
    and leaves its init, statistics and archive; a training session asks `session.training_relay_need` and leaves its
    final and archive."""
    from stages.depth_merge import plan as PL
    from stages.depth_merge import session as S
    kind, arm = SESSIONS[name]
    st = DC.design_of(arm)["storage"]
    archive = int(st["closeout_archive_bytes_bound"])
    if kind == "build":
        seq = sequence(root, arm)["relay"]
        sz = sizes(root, arm)
        return {"session": name, "need_bytes": int(seq["need_bytes"]),
                "leaves_bytes": int(sz["init_bf16"]) + int(st["statistics_bytes_bound"]) + archive,
                "rule": "the build's whole chain (storage.sequence) + the margin"}
    plan_p = PL.out_path(arm)
    if plan_p.is_file():
        plan = json.loads(plan_p.read_text())
    else:                                   #: before the build: SOB1's depth unit of the arm's seed at the arm's sizes
        src = json.loads((root / DC.design()["baseline"]["training_plan"]["path"]).read_text())
        seeds = [int(x) for x in DC.design_of(arm)["arms"][arm].get("seeds") or DC.design_of(arm)["training"]["seeds"]]
        units = [u for u in src["units"] if int(u["seed"]) in seeds]
        plan = {**src, "units": units, "unit_order": [u["unit"] for u in units],
                "durability": DC.design_of(arm)["training"]["durability"]}
    need = S.training_relay_need(arm, plan, {}, sizes(root, arm))
    return {"session": name, "need_bytes": int(need["need_bytes"]),
            "leaves_bytes": int(need["end_bytes"]) + int(need["archive_bytes"]),
            "rule": "session.training_relay_need (the launch gate's) + what it leaves: its final and archive"}


#: objects that could be freed (none is freed by this plan): name -> (bytes, after, what). Since 2026-11-29 none:
#: V1's init and V1's final are retired, and the maintainer keeps every new V2 final and the bases
FREEABLE: dict = {}
#: what this plan never counts as freeable (maintainer 2026-11-29)
KEPT_FOR_V2 = {
    "sob1_depth_init": "SOB1's depth init (D's): V2-D's base, staged by its session from the relay",
    "v1new_init": "v1-new's untrained init: V2-M's base, its only copy",
    "v1new_final": "v1-new's trained final and its evidence: kept for the maintainer's review, not retired for V2",
    "v2_finals": "V2-D's final and the new V2-M's, once made: no new V2 final is deleted for space",
    "wheelhouses_and_pack": "every session's environment and training pack"}


def program(order: list[str], headroom_bytes: int, root: Path = REPO, frees: dict | None = None) -> dict:
    """The sessions in ``order`` one after another against ``headroom_bytes`` (the live relay headroom now): each
    session's need against the headroom it would find, then what it leaves. ``frees``: session -> [FREEABLE names]
    freed right after that session (a scenario: nothing here frees anything)."""
    room, rows, ok = int(headroom_bytes), [], True
    frees = frees or {}
    for name in order:
        s = session_need(name, root)
        fits = s["need_bytes"] <= room
        ok = ok and fits
        rows.append({"session": name, "need_gib": round(s["need_bytes"] / GIB, 2), "headroom_gib": round(room / GIB, 2),
                     "fits": fits, "margin_gib": round((room - s["need_bytes"]) / GIB, 2),
                     "leaves_gib": round(s["leaves_bytes"] / GIB, 2)})
        room -= s["leaves_bytes"]
        for f in frees.get(name, ()):
            room += int(FREEABLE[f][0])
            rows[-1].setdefault("then_freed", []).append({"object": f, "gib": round(FREEABLE[f][0] / GIB, 2)})
    return {"order": order, "fits": ok, "sessions": rows, "headroom_after_gib": round(room / GIB, 2),
            "frees": frees}


def S_variant():
    from stages.depth_merge import launch as L
    return L.VARIANT


def live(repo: str | None = None) -> dict:
    """The relay's live headroom (bisected, nothing sent) and its inventory total ($0, read-only)."""
    from huggingface_hub import HfApi
    from aadistill.runtime.hub_capacity import would_accept
    from shared.deployment import MAIN_RELAY
    from stages.single_operator_budget import launch as SL
    repo = repo or MAIN_RELAY
    tok = Path(os.path.expanduser("~/.cache/huggingface/token")).read_text().strip()
    lo, hi = 0, 128 * GIB
    while hi - lo > 16 * 2 ** 20:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if would_accept(repo, SL.chunks(mid), tok).accepted else (lo, mid)
    used = sum(int(o.size) for o in HfApi(token=tok).list_lfs_files(repo))
    return {"relay": repo, "headroom_bytes": lo, "headroom_gib": round(lo / GIB, 3), "refused_at_gib": round(hi / GIB, 3),
            "used_bytes": used, "used_gib": round(used / GIB, 3), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "rule": "LFS batch endpoint bisection with fresh oids in objects of <= 10 GiB (nothing stored); used = "
                    "the sum of list_lfs_files (the billing basis)"}


def counted(groups, root: Path = REPO, arm: str = "depth_merge") -> dict[str, int]:
    """How the chain counts each build product it starts with (the init at its bf16 size, the statistics at their
    bound): what a takeover that holds the group on the relay no longer adds."""
    count = {"init": int(sizes(root, arm)["init_bf16"]),
             "statistics": int(DC.design_of(arm)["storage"]["statistics_bytes_bound"])}
    return {g: count[g] for g in groups}


def remaining(held: dict, root: Path = REPO, arm: str = "depth_merge") -> dict:
    """What the chain still adds when a build takeover holds ``held`` (group -> its relay record, `build_driver.held`):
    every step of the chain includes the build's products, so each held group's count comes off every step -- the
    peak with them -- and the margin stays. The live headroom it is asked of already excludes the held bytes."""
    seq = sequence(root, arm)["relay"]
    credit = counted(held, root, arm)
    peak = seq["peak_bytes"] - sum(credit.values())
    return {"held": sorted(held), "credit_bytes": credit,
            "held_actual_bytes": {g: int(sum((r.get("bytes") or {}).values())) for g, r in held.items()},
            "remaining_peak_bytes": peak, "remaining_peak_gib": round(peak / GIB, 2), "peak_at": seq["peak_at"],
            "margin_bytes": seq["margin_bytes"], "need_bytes": peak + seq["margin_bytes"],
            "need_gib": round((peak + seq["margin_bytes"]) / GIB, 2), "first_run_need_bytes": seq["need_bytes"]}


def dev_box_live() -> dict:
    """The dev box's filesystem under the sessions' store (one filesystem holds the store, every --scr and the
    retained weights): its live free bytes, and what is left after the largest session evidence bound."""
    import shutil
    from stages.depth_merge import session as S
    store = DC.local_store(next(iter(DC.ARMS)))
    probe = next((q for q in (store, *store.parents) if q.exists()), Path("/"))
    free = shutil.disk_usage(probe).free
    peak = max(S.evidence_bound_gib(k, S_variant()) for k in S_variant().kinds) * GIB
    return {"path": str(probe), "free_bytes": free, "free_gib": round(free / GIB, 2),
            "peak_evidence_gib": round(peak / GIB, 2), "margin_after_peak_gib": round((free - peak) / GIB, 2),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "note": "the filesystem is shared with another project; its use moves without this project"}


def plan(live_state: dict, root: Path = REPO, dev_box: dict | None = None) -> dict:
    seq = sequence(root)
    short = seq["relay"]["need_bytes"] - int(live_state["headroom_bytes"])
    takeover = {}
    for label, groups in (("statistics_on_the_relay", ("statistics",)), ("both_products_on_the_relay", GROUPS_HELD)):
        r = remaining({g: {} for g in groups}, root)
        #: the headroom such a takeover finds: what it has now, less the held products' count (they went in since)
        found = int(live_state["headroom_bytes"]) - sum(r["credit_bytes"].values())
        takeover[label] = {"need_bytes": r["need_bytes"], "need_gib": r["need_gib"], "credit_bytes": r["credit_bytes"],
                           "headroom_then_gib": round(found / GIB, 2),
                           "shortfall_gib": round(max(r["need_bytes"] - found, 0) / GIB, 2)}
    return {"schema": "aadistill.dmr1.storage_plan/v1", "variant": "DMR1-M", "live": live_state,
            "dev_box_live": dev_box, **seq,
            "relay_shortfall_bytes": max(short, 0), "relay_shortfall_gib": round(max(short, 0) / GIB, 2),
            "fits": short <= 0, "relay_margin_after_first_run_need_gib": round(-short / GIB, 2),
            "takeover": takeover,
            "takeover_rule": "a build takeover asks only for what the chain still adds (session.build_need: the "
                             "chain less each product it holds on the relay under this identity, its files present, "
                             "at the chain's own count); its headroom is then the live headroom less those products, "
                             "so the margin is the same as the first run's"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    #: (the 2026-11-28 three-unit programme, plans/programme_storage_plan.json, is a record of that day: v1-new is done
    #: and its V2-M superseded; variant 2's own plan, --variant 2, holds both orders)
    ap.add_argument("--variant", choices=("1", "2"), default="1")
    a = ap.parse_args(argv)
    if a.variant == "2":
        doc = v2_plan(live(), dev_box=dev_box_live(), inv=inventory())
        if a.write:
            V2_RECORD.parent.mkdir(parents=True, exist_ok=True)
            V2_RECORD.write_text(json.dumps(doc, indent=1) + "\n")
        print(json.dumps({"orders": {k: (v["fits"], [(s["session"], s["need_gib"], s["margin_gib"]) for s in v["sessions"]])
                                     for k, v in doc["orders"].items()},
                          "takeover": doc["takeover"], "inventory_by_class": doc["inventory"]["by_class_gib"],
                          "live": {k: doc["live"][k] for k in ("headroom_gib", "used_gib", "utc")},
                          "dev_box": {k: doc["dev_box_live"][k] for k in ("free_gib", "margin_after_peak_gib")}},
                         indent=1))
        return 0
    doc = plan(live(), dev_box=dev_box_live())
    if a.write:
        RECORD.parent.mkdir(parents=True, exist_ok=True)
        RECORD.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: doc[k] for k in ("fits", "relay_shortfall_gib", "relay_margin_after_first_run_need_gib")}
                     | {"peak": doc["relay"]["peak_gib"], "need": doc["relay"]["need_gib"],
                        "headroom": doc["live"]["headroom_gib"],
                        "takeover": {k: (v["need_gib"], v["headroom_then_gib"]) for k, v in doc["takeover"].items()},
                        "dev_box": {k: doc["dev_box_live"][k] for k in ("free_gib", "margin_after_peak_gib")}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
