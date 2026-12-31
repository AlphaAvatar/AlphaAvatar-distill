"""Single-arm training sessions of one kind running AT THE SAME TIME on separate pods (maintainer brief 2026-12-31,
third: MOI round 2's three candidates on three independent single-L40S pods): what the launch needs beyond a single
session, each piece a check or a hook of the existing launcher (`session`), never a second framework.

* **Relay room** (`relay_room`): not the live headroom against a whole rotation (three sessions would each see the
  same free space) but the kind's ALLOCATOR (`shared.pod.relay_allocator`): the session joins as its arm's active run,
  its pod's ledger starts at the arm's limit less what the arm already holds on the relay, and the live headroom must
  still hold every member's remaining limit (nothing outside the allocator ate the room).
* **Accounted resources** (`accounted_pods`): the pods of the OTHER arms' active sessions of the kind, read from their
  own session directories -- the only resources the account may hold beside this session's pod and the recorded
  volumes. Any other pod still refuses the create.
* **Bounded sessions** (`sessions_problems`): at most ``max_pods`` active sessions of the kind, one per arm.
* **Budget** (`budget_problems`): the project's live remainder and the balance, less every other active session's
  hard cap and teardown reserve (their spend is not in the records until their closeout), must hold this session's
  cap and reserve -- an atomic reservation by derivation from the allocator's active runs.
* **Closeout** (`end`): the run leaves the allocator with what its arm holds on the relay then.

The scope is the kind registered in ``Variant.concurrent``; every other kind keeps one billing resource at a time.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

GIB = 2 ** 30


@dataclass(frozen=True)
class ConcurrentKind:
    max_pods: int
    allocator: Callable[[], Path]                 #: the kind's allocator file (`relay_allocator.create`)
    relay_prefix: Callable[[str], str]            #: arm -> the prefix its unit's save points and final live under
    reserve_usd: float = 1.0                      #: each session's teardown reserve
    #: () -> how long a final waits for relay room (the driver's ``--final-room-wait-seconds``): as long as another
    #: unit's save-point swap may hold the allocator's one slot (its floor-rate copy); None keeps the plan's
    final_room_wait_s: Callable[[], float] | None = None


def _members(ck: ConcurrentKind) -> dict:
    from shared.pod import relay_allocator as RA
    return RA.load(ck.allocator())["members"]


def arm_held_bytes(prefix: str, *, repo: str | None = None, lister=None) -> int:
    """Every LFS byte under ``prefix`` on the relay now (save points, finals, uncertain partial uploads), once per
    object."""
    if lister is None:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import EntryNotFoundError
        from shared.deployment import MAIN_RELAY

        def lister(p):
            try:
                return list(HfApi().list_repo_tree(repo or MAIN_RELAY, path_in_repo=p, recursive=True,
                                                   repo_type="model"))
            except EntryNotFoundError:
                return []
    seen, total = set(), 0
    for f in lister(prefix):
        lfs = getattr(f, "lfs", None)
        if hasattr(f, "size") and lfs is not None and lfs.sha256 not in seen:
            seen.add(lfs.sha256)
            total += int(lfs.size)
    return total


def relay_room(ck: ConcurrentKind, arm: str, run_id: str, scr: str, hard_cap_usd: float, evidence: dict, *,
               held_bytes=None, probe=None, allowance_bytes: int = 0, dry_run: bool = False) -> tuple[bool, str]:
    """Join the allocator as ``arm``'s active run and price its pod's ledger (module docstring). A dry run only reads
    the allocator (no session to close it out would release a join)."""
    from shared.pod import relay_allocator as RA
    path = ck.allocator()
    held = arm_held_bytes(ck.relay_prefix(arm)) if held_bytes is None else int(held_bytes)
    try:
        if dry_run:
            doc = RA.load(path)
            bad = RA.invariant_problems(doc) + sessions_problems(ck, arm, run_id, scr)
            if bad:
                raise RA.AllocatorError("; ".join(bad))
        else:
            doc = RA.join(path, arm, run_id, meta={"scr": str(scr), "hard_cap_usd": float(hard_cap_usd),
                                                   "held_at_launch_bytes": held})
    except (RA.AllocatorError, OSError, ValueError) as exc:
        return False, f"the allocator refuses: {exc}"
    cap = RA.pod_capacity(doc, arm, held)
    remaining = RA.unheld_bytes(doc, held={arm: held})
    if probe is None:
        from aadistill.runtime.hub_capacity import would_accept
        from shared.deployment import MAIN_RELAY
        from stages.single_operator_budget import launch as SL
        tok = Path(os.path.expanduser("~/.cache/huggingface/token")).read_text().strip()

        def probe(n):
            return would_accept(MAIN_RELAY, SL.chunks(n), tok)
    res = probe(remaining) if remaining > 0 else None
    evidence["relay_need"] = {"peak_bytes": cap, "object_allowance_bytes": int(allowance_bytes), "allocated": True,
                              "allocator": str(path), "limit_bytes": RA.limit_of(doc, arm), "held_bytes": held,
                              "members_remaining_bytes": remaining}
    evidence["relay_room"] = str(res)
    ok = res is None or bool(res.accepted)
    return ok, (f"{arm} joins the allocator: its pod's ledger starts at {cap / GIB:.2f} GiB (limit "
                f"{RA.limit_of(doc, arm) / GIB:.2f} GiB, held {held / GIB:.2f} GiB); every member's remaining limit "
                f"({remaining / GIB:.2f} GiB) against the live relay: {res}")


def accounted_pods(ck: ConcurrentKind, arm: str) -> tuple[str, ...]:
    """The pod ids of the other arms' active sessions (their ``scr/pod_id``)."""
    out = []
    for k, m in _members(ck).items():
        act = m.get("active") or {}
        if k == arm or not act.get("scr"):
            continue
        p = Path(act["scr"]) / "pod_id"
        if p.is_file() and p.read_text().strip():
            out.append(p.read_text().strip())
    return tuple(out)


def sessions_problems(ck: ConcurrentKind, arm: str, run_id: str, scr: str | None = None) -> list[str]:
    members = _members(ck)
    if arm not in members:
        return [f"{arm} is not a member of the kind's allocator"]
    act = {k: m["active_run"] for k, m in members.items() if m.get("active_run")}
    bad = []
    if scr is not None:
        same = [k for k, m in members.items() if k != arm and m.get("active_run") and
                str((m.get("active") or {}).get("scr")) == str(scr)]
        if same:
            bad.append(f"{same}'s active session uses {scr}: each session its own --scr (its pod id, log, watchdog)")
    if act.get(arm) not in (None, run_id):
        bad.append(f"{arm} already has an active session {act[arm]}: one pod per arm")
    if len({**act, arm: run_id}) > ck.max_pods:
        bad.append(f"{len({**act, arm: run_id})} active sessions would exceed the kind's {ck.max_pods}")
    return bad


def budget_problems(ck: ConcurrentKind, arm: str, hard_cap_usd: float, pos: dict) -> list[str]:
    """The live remainder (project cap and balance) less the other active sessions' caps and reserves must hold this
    session's cap and reserve."""
    others = [float((m.get("active") or {}).get("hard_cap_usd") or 0.0) + ck.reserve_usd
              for k, m in _members(ck).items() if k != arm and m.get("active_run")]
    avail = min(float(pos.get("project_remaining_usd") or 0.0), float(pos.get("balance_usd") or 0.0))
    need = float(hard_cap_usd) + ck.reserve_usd
    if avail - sum(others) < need:
        return [f"${avail:.4f} live less the other active sessions' ${sum(others):.4f} leaves less than this "
                f"session's ${need:.4f}"]
    return []


def ended(run_dir: Path) -> tuple[bool, bool]:
    """(the session is closed out, its pod is known gone) from its own records: the closeout's ``outcome.json``
    (every launch writes one, a pod or not) and whether it created nothing or the provider confirms the pod gone. A
    closed-out session whose teardown is unconfirmed is ended but not gone: its pod may still upload."""
    import json
    p = Path(run_dir) / "closeout" / "outcome.json"
    if not p.is_file():
        return False, False
    doc = json.loads(p.read_text())
    return True, (doc.get("provider_resource_created") is False or doc.get("provider_confirms_gone") is True)


def end(ck: ConcurrentKind, arm: str, run_id: str, *, held_bytes=None, gone: bool = True) -> dict:
    """``run_id`` leaves the allocator with what its candidate holds on the relay now; the slot it holds stays unless
    its pod is ``gone`` (created nothing, or the provider confirms it deleted)."""
    from shared.pod import relay_allocator as RA
    held = arm_held_bytes(ck.relay_prefix(arm)) if held_bytes is None else int(held_bytes)
    return RA.end(ck.allocator(), arm, run_id, held_bytes=held if gone else None)


def leave(ck: ConcurrentKind, arm: str, run_id: str, run_dir: Path) -> dict:
    """The closeout's call (`session.completion`): ends the run in the allocator once its outcome is recorded; never
    raises (written into ``closeout/allocator_end.json``)."""
    import json
    try:
        _, gone = ended(run_dir)
        doc = end(ck, arm, run_id, gone=gone)
        out = {"run_id": run_id, "arm": arm, "pod_gone": gone, "slot_holder": doc.get("slot_holder"),
               "member": {k: doc["members"][arm].get(k) for k in ("active_run", "reading")}}
    except Exception as exc:                                 # noqa: BLE001 -- recorded; a closeout never stops here
        out = {"run_id": run_id, "arm": arm, "error": f"{type(exc).__name__}: {str(exc)[:500]}"}
    dest = Path(run_dir) / "closeout" / "allocator_end.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out
