#!/usr/bin/env python3
"""MOI round 2's parallel-training storage audit ($0, read-only): can W24, W16 and D24 train at once on three
independent single-L40S pods without paid storage, keeping every candidate's full recovery (maintainer brief
2026-12-31, second, section 4)?

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/round2_parallel.py [--write]

* **What is on the relay** (the live tree, every LFS object once): each prefix classified -- ``training_input`` (a
  pod of this round reads it: the three inits, the setup wheelhouses, the A-MIX pack, the session bundles),
  ``moi_kept`` (this experiment's or its start's research objects the maintainer KEPT: relocation to the dev box is
  the existing place-only procedure, never a deletion), ``other`` (another stage's object: its consumers are not
  this round's to judge). The account's other private repository shares the same quota and is listed apart.
* **What the candidates need** (admission sizes: formula + the design's object allowance; `round2_quote`): a save
  point holds the fp32 weights and the AdamW moments (4P + 8T), a final the fp32 weights (4P).
* **Each way to hold them at once, its WORST-CASE peak** (never the typical one):

  1. ``independent``: each session its own two-copy rotation (`depth_merge.session.training_relay_need`, a static
     allowance its pod-local ledger enforces: `--relay-capacity-bytes`): the sum of the three needs.
  2. ``serialized_swaps``: one global allocator lets at most ONE candidate hold its second save point at a time (the
     new copy verified before the old one goes): every candidate's save point + the largest one + one margin + the
     closeout archives. Needs a cross-pod allocator: the existing ledger lives on one pod's filesystem
     (`shared.pod.parallel_units`).
  3. ``first_save_point_only``: no rotation once all three hold a save point -- safe in bytes but each candidate's
     recovery point stays at its first save point (up to ~8,600 steps old): NOT full recovery.

* **Capacity**: the relay's live headroom, and what relocating ``moi_kept`` objects would add -- bounded by the dev
  box's live free space less the relocation tool's reserve and the three sessions' evidence bounds (the dev box is
  shared with another project's work: its free space is not ours to promise).

The verdict per way: fits / the gap in GiB. Nothing is moved, deleted, uploaded or bought here.

**The round as one byte count** (`round_accounting`; a round that registers ``round<n>.json :: storage.round_objects``):
every object the round adds to the relay is counted ONCE against the live headroom at the audit's moment -- the prep
products the live listing does not hold yet (each candidate's bf16 init, slicing record and config: `prep_products`),
a code bundle per session attempt (a bundle stays on the relay until it is retired by hand), and the allocator's
capacity (save points, finals, closeout archives, retries and uncertain uploads at their planned bytes, all admitted
by the pods' ledgers inside it). An object the listing already holds is in the relay's used bytes and is never
deducted from the headroom again: before the prep session the round's peak is its inits plus the allocator's need,
after it the allocator's need alone. The audit is a snapshot of ``computed_utc``; the allocator's capacity is measured
again when it is created (`allocator_create`, which refuses while a prep product is missing or a pod exists).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402

OUT = C.RESULTS / "moi_round2_parallel_storage.json"
SCHEMA = "aadistill.stage1.multi_operator_initialization.round2_parallel_storage/v1"
GIB = 2 ** 30
TRANSPORT = "AlphaAvatar/aadistill-transport"
#: prefixes a round-2 training pod reads (setup, its init, its pack, its code bundle)
TRAINING_INPUTS = ("durable/stage1_multi_operator_initialization_r2/", "transfer/wheelhouse_", "transfer/stage3_sr/",
                   "transfer/aad_autoinit_")
#: this experiment's and its start's objects the maintainer kept (round 1's robust final and init, FAA's untrained Q24
#: init = round 2's start): relocatable to the dev box by the existing verified procedure (place only)
MOI_KEPT = ("durable/stage1_multi_operator_initialization_rmos/", "durable/stage1_multi_operator_initialization/",
            "durable/stage1_ffn_attention_allocation/faa_ffn3200_q24/")


def _r(rnd=None):
    from stages.multi_operator_initialization import rounds as RR
    return rnd if rnd is not None else RR.ROUND2


def out_path(rnd=None) -> Path:
    return C.RESULTS / f"moi_round{_r(rnd).n}_parallel_storage.json"


def classes(rnd=None, root: Path = C.REPO) -> tuple[tuple, tuple]:
    """(training inputs, this experiment's kept objects) as relay prefixes: round 2's constants, a later round's
    ``round<n>.json :: storage.relay_classes``."""
    from stages.multi_operator_initialization import round2_structure as R2S
    rc = (R2S.round2(root, _r(rnd)).get("storage") or {}).get("relay_classes")
    if not rc:
        return TRAINING_INPUTS, MOI_KEPT
    return tuple(rc["training_input"]), tuple(rc["moi_kept"])


def classify(path: str, rnd=None, root: Path = C.REPO) -> str:
    inputs, kept = classes(rnd, root)
    if path.startswith(inputs):
        return "training_input"
    if path.startswith(kept):
        return "moi_kept"
    return "other"


def relay_holdings(tree: dict, rnd=None, root: Path = C.REPO) -> dict:
    """Bytes per class and per top prefix, every LFS object counted once: ``training_input`` if any path a pod reads
    names it, ``moi_kept`` only if EVERY path naming it is one (relocating the others' paths would free nothing),
    else ``other``."""
    paths_of: dict = {}
    for p, v in tree.items():
        paths_of.setdefault(v["oid"] or f"git:{p}", []).append(p)
    cls, top = {}, {}
    for key, ps in sorted(paths_of.items()):
        kinds = {classify(p, rnd, root) for p in ps}
        c = "training_input" if "training_input" in kinds else "moi_kept" if kinds == {"moi_kept"} else "other"
        p = sorted(ps)[0]
        v = tree[p]
        cls[c] = cls.get(c, 0) + int(v["size"])
        parts = p.split("/")
        k = "/".join(parts[:3]) if parts[0] == "durable" else "/".join(parts[:2])
        top.setdefault(c, {}).setdefault(k, 0)
        top[c][k] += int(v["size"])
    return {"bytes_by_class": cls, "prefixes_by_class": {c: dict(sorted(d.items(), key=lambda kv: -kv[1]))
                                                         for c, d in top.items()}}


def needs(root: Path = C.REPO, rnd=None) -> dict:
    """Per candidate its save point and final at their admission sizes, its session's own relay need, and the
    design's margin and closeout-archive bound."""
    from stages.multi_operator_initialization import round2 as R2
    from stages.multi_operator_initialization import round2_quote as Q
    out = {}
    for arm in R2.arm_names(root, _r(rnd)):
        d = C.read_json(Path(root) / C.rel(R2.design_path(arm)))
        allow = int(d["storage"]["object_allowance"]["bytes"])
        b = R2.arm_entry(arm, root)["final"]["checkpoint_bytes"]
        out[arm] = {"save_point": int(b["save_point"]) + allow, "final": int(b["final_fp32"]) + allow,
                    "session_need": int(Q.arm_relay_need(arm, root)["need_bytes"]),
                    "margin": int(float(d["storage"]["relay_margin_gib"]) * GIB),
                    "archive": int(d["storage"]["closeout_archive_bytes_bound"])}
    return out


def ways(n: dict, bundles: int | None = None) -> dict:
    """The worst-case peak of each way (module docstring); ``bundles`` the training sessions' code bundles the
    allocator reserves (`train_bundles`; round 2's retry bundles by default)."""
    bundles = RETRY_BUNDLES_BYTES if bundles is None else int(bundles)
    sp = [v["save_point"] for v in n.values()]
    fin = [v["final"] for v in n.values()]
    margin = max(v["margin"] for v in n.values())
    archives = sum(v["archive"] for v in n.values())
    #: the end of a candidate: its final put beside its last save point; the others still hold theirs (and, with a
    #: swap slot, one of them may be mid-swap): bounded by the swap peak below, since a final is smaller than a save point
    return {
        "independent": {"peak_bytes": sum(v["session_need"] for v in n.values()), "full_recovery": True,
                        "needs": "nothing new: each pod-local ledger enforces its own static allowance"},
        "serialized_swaps": {"peak_bytes": sum(sp) + max(sp) + margin + archives, "full_recovery": True,
                             "needs": "a NEW cross-pod allocator (the existing ledger is pod-local): at most one "
                                      "candidate's second save point at a time"},
        "allocated": {"peak_bytes": sum(sp) + max(sp) + margin + archives + bundles,
                      "full_recovery": True,
                      "needs": "the cross-pod allocator (shared.pod.relay_allocator): every pod's ledger admits every "
                               "upload (save point, final, retry) within its limit; one slot for any second object; "
                               "the peak is the allocator's capacity under any interleaving"},
        "first_save_point_only": {"peak_bytes": sum(sp) + max(max(fin), 0) + margin + archives,
                                  "full_recovery": False,
                                  "needs": "a cross-pod allocator; each candidate's recovery point stays at its first "
                                           "save point while all three hold one"}}


#: what the allocator keeps out of its capacity beside the members' limits: one margin, each candidate's closeout
#: archive bound (a resume archive the dev box stages) and its retry bundles (a code bundle per later attempt; round 2's
#: terms -- a later round counts every training session's bundle from its ``storage.round_objects``: `train_bundles`)
MARGIN_BYTES = GIB
RETRY_BUNDLES_BYTES = 3 * 100 * 10 ** 6


def round_objects(root: Path = C.REPO, rnd=None) -> dict | None:
    """The round's registered object bounds (``round<n>.json :: storage.round_objects``), None for round 2 (its
    constants: `RETRY_BUNDLES_BYTES`, `launch.r2_init_relay_bytes`)."""
    from stages.multi_operator_initialization import round2_structure as R2S
    return (R2S.round2(root, _r(rnd)).get("storage") or {}).get("round_objects")


def train_bundles(root: Path = C.REPO, rnd=None) -> int:
    """The code bundles the round's training sessions add to the relay (each attempt its own session commit and
    bundle, kept until retired by hand): per candidate its registered sessions at the bundle bound; round 2's retry
    bundles."""
    ro = round_objects(root, rnd)
    if ro is None:
        return RETRY_BUNDLES_BYTES
    from stages.multi_operator_initialization import round2 as R2
    n = len(R2.arm_names(root, _r(rnd)))
    return n * int(ro["sessions_bound"]["train_per_candidate"]) * int(ro["session_bundle_bound_bytes"])


def allocator_terms(root: Path = C.REPO, rnd=None) -> dict:
    """The allocator's members and slot from the candidates' sizes (`needs`): each base one save point at its
    admission size, the slot the largest; the static reserve the archives and the training sessions' bundles."""
    n = needs(root, rnd)
    bases = {a: v["save_point"] for a, v in n.items()}
    bundles = train_bundles(root, rnd)
    return {"bases": bases, "slot_bytes": max(bases.values()),
            "static_reserved_bytes": sum(v["archive"] for v in n.values()) + bundles,
            "margin_bytes": MARGIN_BYTES, "bundles_bytes": bundles,
            "need_bytes": sum(bases.values()) + max(bases.values()) + sum(v["archive"] for v in n.values())
            + bundles + MARGIN_BYTES}


def prep_products(root: Path = C.REPO, rnd=None, tree: dict | None = None) -> dict:
    """Per candidate, the prep session's products against the relay listing ``tree``: its bf16 weights, and its
    slicing record and config (at the registered bound), each ``listed`` (a path under the candidate's init prefix
    holds it: its bytes are in the relay's used bytes) or ``pending`` (the bytes it will add). ``unowned`` lists any
    other path under the round's prefix root: an object no candidate's init names -- a partial upload or a session's
    leftover -- in the used bytes already, reported."""
    from stages.multi_operator_initialization import round2 as R2
    from stages.multi_operator_initialization import round2_structure as R2S
    rnd = _r(rnd)
    ro = round_objects(root, rnd) or {}
    side = int(ro.get("mapping_and_config_bound_bytes", 4 * (1 << 20)))
    base = R2S.round2(root, rnd)["storage"]["relay_prefix_root"]
    tree = tree or {}
    out, owned = {}, set()
    for arm in R2.arm_names(root, rnd):
        pre = f"{base}/{arm}/init/"
        listed = {p: int(v["size"]) for p, v in tree.items() if p.startswith(pre)}
        owned |= set(listed)
        w = [p for p in listed if p.endswith("/init/model.safetensors")]
        m = [p for p in listed if p.endswith("/mapping/slicing.json")]
        c = [p for p in listed if p.endswith("/init/config.json")]
        weights = int(R2.arm_entry(arm, root)["final"]["checkpoint_bytes"]["init_bf16"])
        pending = (0 if w else weights) + (0 if (m and c) else side)
        out[arm] = {"listed": bool(w and m and c), "listed_bytes": sum(listed.values()), "pending_bytes": pending,
                    "weights_bytes": weights, "mapping_and_config_bound_bytes": side}
    unowned = {p: int(v["size"]) for p, v in tree.items() if p.startswith(base + "/") and p not in owned
               and "/init/" in p}
    return {"arms": out, "unowned_init_paths": unowned}


def prep_relay_need(root: Path = C.REPO, rnd=None) -> int:
    """What ONE prep session adds to the relay (the runner's room check): every candidate's init, slicing record and
    config at their bounds, its code bundle, and one margin. Round 2's own terms when the round registers no
    ``round_objects``."""
    from stages.multi_operator_initialization import round2 as R2
    ro = round_objects(root, rnd)
    rnd = _r(rnd)
    inits = sum(int(R2.arm_entry(a, root)["final"]["checkpoint_bytes"]["init_bf16"]) for a in R2.arm_names(root, rnd))
    if ro is None:
        return inits + 4 * (1 << 20) + GIB
    n = len(R2.arm_names(root, rnd))
    return inits + n * int(ro["mapping_and_config_bound_bytes"]) + int(ro["session_bundle_bound_bytes"]) + MARGIN_BYTES


def round_accounting(root: Path = C.REPO, rnd=None, *, tree: dict, headroom: int, finals_on_relay: int) -> dict:
    """The round's relay peak from the live state, every object counted once (module docstring): the pending prep
    products and the prep attempts' bundles (none once every product is listed: the prep session is done), the prep
    session's own margin while it runs, then the allocator's need (`allocator_terms`) while the three train; after the
    round the pending products, every bundle and archive bound, and the finals kept on the relay."""
    rnd = _r(rnd)
    ro = round_objects(root, rnd)
    pp = prep_products(root, rnd, tree)
    pending = sum(a["pending_bytes"] for a in pp["arms"].values())
    bound = int(ro["session_bundle_bound_bytes"]) if ro else 100 * 10 ** 6
    prep_bundles = int(ro["sessions_bound"]["prep"]) * bound if (ro and pending) else (bound if pending else 0)
    t = allocator_terms(root, rnd)
    prep_peak = pending + prep_bundles + (MARGIN_BYTES if pending else 0)
    train_peak = pending + prep_bundles + t["need_bytes"]
    archives = t["static_reserved_bytes"] - t["bundles_bytes"]
    after = pending + prep_bundles + t["bundles_bytes"] + archives + int(finals_on_relay)
    peak = max(prep_peak, train_peak)
    phase = "after_prep" if pending == 0 else "before_prep"
    return {"phase": phase, "headroom_bytes": int(headroom),
            "prep_products": pp,
            "bytes": {"pending_prep_products": pending, "prep_session_bundles": prep_bundles,
                      "prep_session_margin": MARGIN_BYTES if pending else 0, "prep_phase_peak": prep_peak,
                      "allocator_need": t["need_bytes"], "training_phase_peak": train_peak, "round_peak": peak,
                      "after_round": after, "finals_on_relay_after_round": int(finals_on_relay)},
            "gib": {"headroom": round(headroom / GIB, 2), "pending_prep_products": round(pending / GIB, 2),
                    "prep_session_bundles": round(prep_bundles / GIB, 3), "prep_phase_peak": round(prep_peak / GIB, 2),
                    "allocator_need": round(t["need_bytes"] / GIB, 2),
                    "training_phase_peak": round(train_peak / GIB, 2), "round_peak": round(peak / GIB, 2),
                    "spare_at_peak": round((headroom - peak) / GIB, 2),
                    "after_round": round(after / GIB, 2), "headroom_after_round": round((headroom - after) / GIB, 2)},
            "fits": peak <= headroom,
            "reading": ("the live headroom at computed_utc against every object the round has still to add, each "
                        "once: " + ("the prep products are not all listed yet -- the round's peak is their bytes "
                                    "(and the prep attempts' bundles) plus the allocator's need" if pending else
                                    "every prep product is listed (in the used bytes, never deducted again) -- the "
                                    "round's peak is the allocator's need"))}


def allocator_create(root: Path = C.REPO, *, relay_live: dict | None = None, rnd=None, tree: dict | None = None) -> dict:
    """The round's allocator (`depth_merge.concurrent_sessions.create_allocator` on the round's concurrent kind, its
    terms `allocator_terms`): its capacity the LIVE headroom read now, less one margin; refused while a pod exists or,
    for a round that registers its objects, while a candidate's prep product is not listed on the relay."""
    from shared import study_engineering as SE
    from stages.depth_merge import concurrent_sessions as CC
    from stages.depth_merge import storage as STO
    from stages.multi_operator_initialization import launch as L
    rnd = _r(rnd)
    if round_objects(root, rnd) is not None:
        #: the capacity is the headroom measured NOW: every prep product must already be in the relay's used bytes
        from stages.multi_operator_initialization import quote as Q
        pp = prep_products(root, rnd, tree if tree is not None else Q.relay_tree())
        missing = [a for a, v in pp["arms"].items() if not v["listed"]]
        if missing:
            from shared.pod import relay_allocator as RA
            raise RA.AllocatorError(f"the round's prep products are not all on the relay ({missing}): the allocator's "
                                    "capacity is measured after the inits are durable, never before")
    pos = SE.live_position(Path(root))
    t = allocator_terms(root, rnd)
    relay_live = relay_live or STO.live()
    doc = CC.create_allocator(L.VARIANT.concurrent[rnd.kinds["train"]], bases=t["bases"], slot_bytes=t["slot_bytes"],
                              static_reserved_bytes=t["static_reserved_bytes"], margin_bytes=t["margin_bytes"],
                              relay_live=relay_live, account_pods=pos.get("account_pods"),
                              basis={"need_bytes": t["need_bytes"], "bundles_bytes": t["bundles_bytes"],
                                     "headroom_read_at_creation": {k: relay_live.get(k) for k in
                                                                   ("headroom_bytes", "used_gib", "utc")}})
    allocator_record(root, rnd)
    return doc


def allocator_record(root: Path = C.REPO, rnd=None) -> Path:
    """The allocator's state and its decision log copied into the experiment's storage records (the live file is on
    the dev box beside the round's store): at its creation, and again at the round's end."""
    from shared.pod import relay_allocator as RA
    from stages.multi_operator_initialization import launch as L
    rnd = _r(rnd)
    path = L.r2_allocator_path(rnd) if rnd.n != 2 else L.r2_allocator_path()
    lg = Path(str(path) + ".log.jsonl")
    rows = [json.loads(x) for x in lg.read_text().splitlines() if x.strip()] if lg.is_file() else []
    dest = Path(root) / C.rel(C.LOGS) / "storage" / f"relay_allocator_round{rnd.n}.json"
    C.write_json(dest, {"schema": "aadistill.stage1.multi_operator_initialization.relay_allocator_record/v1",
                        "recorded_utc": C.utc(), "live_path": str(path), "state": RA.load(path),
                        "log_rows": len(rows), "log": rows,
                        "reading": f"the cross-pod relay allocator of MOI round {rnd.n}'s three concurrent trainings "
                                   "(shared.pod.relay_allocator)"})
    return dest


def coordinate_round(root: Path = C.REPO, rnd=None) -> dict:
    """One allocator round of the round's concurrent kind (`depth_merge.concurrent_sessions.coordinate_round`)."""
    from stages.depth_merge import concurrent_sessions as CC
    from stages.multi_operator_initialization import launch as L
    return CC.coordinate_round(L.VARIANT, L.Authorization, _r(rnd).kinds["train"], Path(root))


def coordinate(root: Path = C.REPO, *, every_s: float = 60.0, rounds: int | None = None, rnd=None) -> None:
    """The round's coordinator (`depth_merge.concurrent_sessions.coordinate`); its record copied into the
    experiment's storage records once the last session has left."""
    from stages.depth_merge import concurrent_sessions as CC
    from stages.multi_operator_initialization import launch as L
    CC.coordinate(L.VARIANT, L.Authorization, _r(rnd).kinds["train"], Path(root), every_s=every_s, rounds=rounds,
                  on_stop=lambda: allocator_record(root, rnd))


def finals_placement(n: dict, can_take: int, headroom: int, root: Path = C.REPO, rnd=None,
                     besides: int | None = None) -> dict:
    """Where the round's finished finals go after every pod has ended: the dev box first while it can take them (its
    live free space less the relocation tool's reserve and the sessions' evidence bounds, each relocation also
    holding one final-sized partial copy until its rename), smallest first; every other final stays on the relay,
    which must still hold the round's inits and those finals inside its live headroom (the allocator's capacity was
    measured against the same headroom; a final is smaller than the save point it replaces). ``besides``: what else
    the round leaves on the relay that the live headroom does not already hold (`round_accounting`: the pending prep
    products, the bundles, the archives); every init by default (round 2's audit, made before its prep session)."""
    from stages.multi_operator_initialization import round2 as R2
    fin = {a: int(R2.arm_entry(a, root)["final"]["checkpoint_bytes"]["final_fp32"]) for a in n}
    inits = sum(int(R2.arm_entry(a, root)["final"]["checkpoint_bytes"]["init_bf16"]) for a in n)
    temp = max(fin.values())
    dev, used = [], 0
    for a, b in sorted(fin.items(), key=lambda kv: kv[1]):
        if used + b + temp <= can_take:
            dev.append(a)
            used += b
    relay = [a for a in fin if a not in dev]
    on_relay = (inits if besides is None else int(besides)) + sum(fin[a] for a in relay)
    return {"dev_box": dev, "relay": relay, "dev_box_bytes": used, "relay_round_bytes_after": on_relay,
            "counted_besides_finals_bytes": inits if besides is None else int(besides),
            "relay_headroom_after_gib": round((headroom - on_relay) / GIB, 2),
            "fits": on_relay <= headroom,
            "finals_gib": {a: round(b / GIB, 3) for a, b in fin.items()},
            "rule": "after every pod ended: the dev box takes what its live free space allows (less the reserve, the "
                    "evidence bounds and one final-sized partial copy); the rest stays on the relay with the inits; "
                    "nothing of round 2 is retired or moved for it (maintainer 2027-01-01)"}


def audit(live: bool = True, root: Path = C.REPO, *, tree: dict | None = None, relay_live: dict | None = None,
          dev: dict | None = None, transport: dict | None = None, rnd=None) -> dict:
    from stages.multi_operator_initialization import round2_relocate as RL
    if live:
        from stages.depth_merge import storage as STO
        from stages.multi_operator_initialization import quote as Q
        tree = tree if tree is not None else Q.relay_tree()
        relay_live = relay_live or STO.live()
        dev = dev or STO.dev_box_live()
        if transport is None:
            from huggingface_hub import HfApi
            files = list(HfApi().list_lfs_files(TRANSPORT, repo_type="model"))
            transport = {"repo": TRANSPORT, "lfs_bytes": int(sum(f.size for f in files)), "objects": len(files)}
    hold = relay_holdings(tree or {}, rnd, root)
    n = needs(root, rnd)
    w = ways(n, train_bundles(root, rnd))
    head = int(relay_live["headroom_bytes"])
    reserve = int(RL.tool().reserve_bytes())
    evidence = int(1.5 * GIB) * len(n)
    dev_free = int(dev.get("free_bytes") or dev["free_gib"] * GIB)
    movable = int(hold["bytes_by_class"].get("moi_kept", 0))
    can_take = max(0, dev_free - reserve - evidence)
    moved = min(movable, can_take)
    caps = {"relay_headroom": head, "after_relocating_moi_kept": head + moved}
    #: a round that registers its objects: what its prep session still adds (the pending products and the prep
    #: attempts' bundles) comes out of the same headroom before any way's training peak
    pre = 0
    if round_objects(root, rnd) is not None:
        b = round_accounting(root, rnd, tree=tree or {}, headroom=head, finals_on_relay=0)["bytes"]
        pre = b["pending_prep_products"] + b["prep_session_bundles"]
    verdict = {}
    for k, v in w.items():
        verdict[k] = {"peak_gib": round(v["peak_bytes"] / GIB, 2), "full_recovery": v["full_recovery"],
                      "needs": v["needs"],
                      **{f"gap_gib_{c}": round(max(0, v["peak_bytes"] + pre - cap) / GIB, 2) for c, cap in caps.items()},
                      "fits_now": v["peak_bytes"] + pre <= head,
                      "fits_after_relocating_moi_kept": v["peak_bytes"] + pre <= head + moved}
        if round_objects(root, rnd) is not None:
            verdict[k].update(prep_still_to_add_gib=round(pre / GIB, 2),
                              peak_with_prep_gib=round((v["peak_bytes"] + pre) / GIB, 2))
    extra = {}
    if round_objects(root, rnd) is not None:
        from stages.multi_operator_initialization import round2 as R2
        acc0 = round_accounting(root, rnd, tree=tree or {}, headroom=head, finals_on_relay=0)
        place = finals_placement(n, can_take, head, root, rnd, besides=acc0["bytes"]["after_round"])
        fin = {a: int(R2.arm_entry(a, root)["final"]["checkpoint_bytes"]["final_fp32"]) for a in n}
        acc = round_accounting(root, rnd, tree=tree or {}, headroom=head,
                               finals_on_relay=sum(fin[a] for a in place["relay"]))
        extra = {"round": _r(rnd).n, "round_accounting": acc, "finals_placement": place,
                 "basis": {"phase": acc["phase"], "measured_utc": relay_live.get("utc"),
                           "rule": ("a snapshot of the live relay at measured_utc: the headroom then, against what the "
                                    "round has still to add; an earlier audit is history, never the capacity at a "
                                    "later moment -- the allocator's capacity is the headroom read when it is created "
                                    "(allocator_create), after every prep product is listed")}}
    elif _r(rnd).n != 2:
        extra = {"round": _r(rnd).n, "finals_placement": finals_placement(n, can_take, head, root, rnd)}
    return {"schema": SCHEMA, "computed_utc": C.utc(), "authorizes": "nothing", **extra,
            "relay_live": {k: relay_live.get(k) for k in ("relay", "headroom_gib", "used_gib", "utc")},
            "relay_holdings_gib": {c: round(b / GIB, 3) for c, b in hold["bytes_by_class"].items()},
            "relay_prefixes_gib": {c: {k: round(b / GIB, 3) for k, b in d.items()}
                                   for c, d in hold["prefixes_by_class"].items()},
            "quota_shared_with": transport,
            "dev_box_live": {k: dev.get(k) for k in ("path", "free_gib", "utc")},
            "dev_box": {"reserve_gib": round(reserve / GIB, 2), "evidence_bounds_gib": round(evidence / GIB, 2),
                        "can_take_gib": round(can_take / GIB, 2),
                        "note": "the dev box is shared with another project's work; its free space is read, never "
                                "promised"},
            "needs_gib": {a: {k: round(v / GIB, 3) for k, v in x.items()} for a, x in n.items()},
            "capacity_gib": {k: round(v / GIB, 2) for k, v in caps.items()},
            "relocatable_moi_kept_gib": round(movable / GIB, 2), "relocated_in_the_bound_gib": round(moved / GIB, 2),
            "ways": verdict,
            "reading": ("a way stands only if its WORST-CASE peak fits the capacity with full recovery; the existing "
                        "launch and ledger support only 'independent' (a static allowance per pod)")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", nargs="?", default="audit", choices=("audit", "allocator-create", "allocator-record",
                                                               "coordinate", "coordinate-once"))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--round", type=int, default=2)
    a = ap.parse_args(argv)
    from stages.multi_operator_initialization import rounds as RR
    rnd = RR.get(a.round)
    if a.cmd == "allocator-create":
        print(json.dumps({k: v for k, v in allocator_create(rnd=rnd).items() if k != "members"}, indent=1, default=str))
        return 0
    if a.cmd == "allocator-record":
        print(allocator_record(rnd=rnd))
        return 0
    if a.cmd == "coordinate-once":
        print(json.dumps(coordinate_round(rnd=rnd), indent=1, default=str))
        return 0
    if a.cmd == "coordinate":
        coordinate(rnd=rnd)
        return 0
    doc = audit(live=True, rnd=rnd)
    if a.write:
        C.write_json(out_path(rnd), doc)
    keys = ("relay_live", "relay_holdings_gib", "quota_shared_with", "dev_box_live", "dev_box", "capacity_gib",
            "relocatable_moi_kept_gib", "ways")
    print(json.dumps({k: doc[k] for k in keys}, indent=1))
    if "round_accounting" in doc:
        print(json.dumps({"round_accounting": {k: doc["round_accounting"][k] for k in ("phase", "gib", "fits")},
                          "finals_placement": {k: doc["finals_placement"][k] for k in ("dev_box", "relay", "fits")}},
                         indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
