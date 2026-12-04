"""The residual arm's storage and retention plan ($0; a plan, authorizes nothing).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_residual_selection/storage_plan.py [--write]

Sizes are the arm's registered checkpoint bytes (the training design: SOB1's depth sizes, the same 16-layer
structure). The training's relay rotation is the session gate's own computation on D's unit
(`depth_merge.session.training_relay_need`): a new save point is uploaded and verified while the previous one still
exists (two overlapping copies), the final is uploaded while the last save point still exists, then the save points
are retired; the registered 1 GiB margin is required on top of the peak. The rotation is not reduced.

The walk starts where depth_margin_selection's own plan ends (its ``remaining_from_live``: the relay after both its
trainings and option A's relocations -- a PROJECTION from a live read) and from the dev box's LIVE free space less
what depth_margin_selection still brings there. It follows the ORDER in which objects exist (`relay_timeline`): the
peak is the largest set held at one time, never a sum of objects that do not coexist.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_residual_selection.common import LOGS, REPO, rel  # noqa: E402

GIB = 2 ** 30
SESSION_BUNDLE = int(0.06 * GIB)        #: measured 2026-12-02 (depth_margin_selection.storage_plan)
CONFIG = 1 << 20                        #: the init's config.json and the record (bounded)
EVIDENCE = {"drs_select": int(0.5 * GIB), "drs_train": 150 * 2 ** 20}   #: bounds; a training's measured 141-150 MB
DMS_PLAN = REPO / "logs/stages/stage-1/depth_margin_selection/plans/storage_plan.json"
#: relay objects a decision could move to make room (from the 2026-12-03 inventory and the retention rules; the live
#: read before any move re-checks them)
CANDIDATES = [
    {"object": "D's init (SOB1 depth_only, model.safetensors 76c8ca19..., relay "
               "durable/stage1_single_operator_budget/depth_only/init/36888440ef83bfd6)",
     "bytes": 4007724000 + CONFIG, "copies": "UNIQUE: the relay copy is the only one (its dev-box copy was retired "
                                              "2026-12-01, tombstone devbox_20261201_sob1_depth_only_init_copy)",
     "retention": "KEEP, maintainer 2026-11-29 (depth_merge.storage.INVENTORY_RULES)",
     "consumers": "no planned session reads the bytes (V2-D, its last reader, is complete); D's identity is bound by "
                  "sha256 in depth_margin_selection's and this design (and by tensor digests in "
                  "depth_init_tensor_digests.json, which the reuse rule reads)",
     "rebuild_inputs": "the teacher Qwen/Qwen3-4B@1cfa9a72, D's kept blocks, SOB1's build code and seed: a recipe, NOT "
                       "a verified byte-identical rebuild",
     "action": "RELOCATE to the dev box (one verified copy kept; option A's procedure: download, manifest and hashes, "
               "registration, record and tombstone, relay removal, re-check), before drs_train, with no pod running"},
    {"object": "a margin arm's init (depth_margin_real or depth_margin_grad, relay "
               "durable/stage1_depth_margin_selection/<arm>/init/<digest16>)",
     "bytes": 4007724000 + CONFIG, "copies": "UNIQUE",
     "retention": "KEEP: 'the training session stages it from here, its only copy' (INVENTORY_RULES)",
     "consumers": "depth_margin_selection's training session of that arm (none after it ends); identity by sha256 in "
                  "its init record and this experiment's reuse rule (the record, not the bytes)",
     "rebuild_inputs": "the teacher, the arm's kept blocks, keep_blocks seed 20260726, code at 8ec11a8d: deterministic "
                       "by construction, NOT verified byte-identical",
     "action": "RELOCATE to the dev box after depth_margin_selection's sessions, as above"}]


def sizes() -> dict:
    td = json.loads((REPO / "configs/stages/stage-1/depth_residual_selection/training_design.json").read_text())
    return td["arms"]["depth_residual"]["checkpoint_bytes"]


def training_need() -> dict:
    from stages.depth_merge import session as S
    src = json.loads((REPO / "logs/stages/stage-1/single_operator_budget/plans/training_plan_depth_only.json").read_text())
    units = [u for u in src["units"] if int(u["seed"]) == 20260726]
    plan = {**src, "units": units, "unit_order": [u["unit"] for u in units]}
    return S.training_relay_need("depth_residual", plan, {}, sizes())


def g(b: int) -> float:
    return round(b / GIB, 3)


def relay_timeline(start: int, freed_before_training: int = 0) -> list[dict]:
    """What the residual arm holds on the relay at each point, in the order the objects exist, with the final kept
    on the relay: the headroom, and the margin against the registered 1 GiB where a session gate asks for it."""
    sz, need = sizes(), training_need()
    init, sp, final, archive = int(sz["init_bf16"]) + CONFIG, int(sz["save_point"]), int(sz["final_fp32"]), int(need["archive_bytes"])
    margin = int(need["margin_bytes"])
    rows = []

    def row(point, held: dict, gate: bool, freed: int = 0):
        h = start + freed - sum(held.values())
        r = {"point": point, "held": {k: g(v) for k, v in held.items()}, "held_gib": g(sum(held.values())),
             "headroom_gib": g(h)}
        if gate:
            r.update(margin_gib=g(h - margin), fits_with_registered_margin=h >= margin,
                     gap_gib=g(max(0, margin - h)))
        rows.append(r)
    sel = {"init": init, "selection bundle": SESSION_BUNDLE}
    row("1. selection done, the init handed off (KEEP)", sel, False)
    f = freed_before_training
    train = {**sel, "training bundle": SESSION_BUNDLE}
    row("2. two save points overlapping while the newer is uploaded and verified (the peak)",
        {**train, "save point k": sp, "save point k+1": sp}, True, f)
    row("3. the final uploaded, verified and handed off while the last save point still exists",
        {**train, "last save point": sp, "final": final}, True, f)
    row("4. the last save point retired; the closeout archive", {**train, "final": final, "archive": archive}, False, f)
    row("5. kept long term: the init and the final (bundles retired under the bundle rule)",
        {"init": init, "final": final, "archive": archive}, False, f)
    return rows


def plan(dev_free_now: int) -> dict:
    sz = sizes()
    final = int(sz["final_fp32"])
    dms = json.loads(DMS_PLAN.read_text())["remaining_from_live"]
    relay0 = int(round(dms["stages"][-1]["relay_headroom_gib_after"] * GIB))
    dms_due = 2 * (final + EVIDENCE["drs_train"])                      #: its two finals and their evidence
    dev0 = int(dev_free_now) - dms_due
    base = relay_timeline(relay0)
    reloc = int(CANDIDATES[0]["bytes"])
    moved = relay_timeline(relay0, reloc)
    dev_r = dev0 - EVIDENCE["drs_select"] - EVIDENCE["drs_train"]
    return {"schema": "aadistill.stage1.depth_residual_selection.storage_plan/v2",
            "sizes_gib": {k: g(int(v)) for k, v in sz.items() if k != "rule"},
            "training_session_need_gib": {k: g(v) for k, v in training_need().items() if isinstance(v, int)},
            "start": {"relay_headroom_gib": g(relay0),
                      "relay_basis": f"{rel(DMS_PLAN)} :: remaining_from_live (live read {dms['read_utc']}), after "
                                     "depth_margin_selection's two trainings and option A's relocations: a PROJECTION; "
                                     "every session gate re-reads the relay live",
                      "dev_free_now_gib": g(dev_free_now), "dev_still_due_from_depth_margin_selection_gib": g(dms_due),
                      "dev_free_gib": g(dev0)},
            "final_on_the_relay": {
                "timeline": base, "fits": all(r.get("fits_with_registered_margin", True) for r in base),
                "dev_box": {"needs": "the two sessions' evidence only (selection bound 0.5 GiB, training 0.15 GiB)",
                            "free_after_gib": g(dev_r), "fits": dev_r > 0},
                "reading": "placing the final on the relay removes the dev-box need of the final (gap 2.91 GiB under "
                           "the dev-box placement) but not the relay gap at point 2, which the final does not touch"},
            "with_one_init_relocated_before_the_training": {
                "relocated": CANDIDATES[0]["object"] + " -- or a margin arm's init (same bytes)",
                "timeline": moved, "fits": all(r.get("fits_with_registered_margin", True) for r in moved),
                "dev_box": {"free_after_gib": g(dev_r - reloc), "fits": dev_r - reloc > 0,
                            "note": "tight on a dev box shared with another project: clearing the uv package cache "
                                    "(about 11.6 GiB, rebuildable by re-download, not a product) is the room-making step "
                                    "that needs no product decision"}},
            "final_on_the_dev_box": {"dev_need_gib": g(final + EVIDENCE["drs_train"]),
                                     "dev_free_before_gib": g(dev0 - EVIDENCE["drs_select"]),
                                     "gap_gib": g(max(0, final + EVIDENCE["drs_train"] - (dev0 - EVIDENCE["drs_select"])))},
            "candidates": CANDIDATES,
            "not_proposed": ["retiring (deleting) an init: a verified byte-identical rebuild comes first (AGENTS.md "
                             "2.5) and needs the 8 GB teacher on the dev box or a paid session; rebuildable is not "
                             "authorized for deletion", "reducing the two-copy rotation", "buying storage (not authorized)",
                             "the V2-M and v1-new finals (KEEP by the maintainer, 2026-11-29/30)",
                             "the pod wheelhouses (every session installs from them)"],
            "retention": {
                "init": "KEEP on the relay (durable/stage1_depth_residual_selection/depth_residual/init/<digest16>), the "
                        "only copy; the training stages it from there",
                "save_points": "rotated by the training chain; the last removed when the final is verified",
                "final": "registered placement PROPOSED: relay (design storage.finals_placement; the training "
                         "chain's retain checks its LFS sha256 there, as V2's finals); dev_box would need the dev-box "
                         "gap closed first",
                "evidence": "secured to the dev box (~/aad-artifacts/stage1_depth_residual_selection); the small records "
                            "committed under logs/stages/stage-1/depth_residual_selection",
                "takeover": "selection: the secured journal, sums and init record (MBs); training: the latest verified "
                            "save point, inside the rotation above"},
            "authorizes": "nothing"}


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    doc = plan(shutil.disk_usage(str(Path.home())).free)
    print(json.dumps({k: doc[k] for k in ("start", "final_on_the_relay", "with_one_init_relocated_before_the_training",
                                          "final_on_the_dev_box")}, indent=1))
    if "--write" in a:
        out = LOGS / "plans" / "storage_plan.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {rel(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
