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
* **Issue** (`issue_problems`, `open_artifacts`): the allocator stands and holds the arm, one open artifact per arm,
  and the live remainder less every other open artifact's cap and reserve holds this one's.
* **Allocator and coordinator** (`create_allocator`, `coordinate_round`, `coordinate`): the allocator is created once
  before any pod from the live headroom; the coordinator reads and sets every live pod's ledger each round, reclaims
  an ended session's superseded save points and lets it leave.

The scope is the kind registered in ``Variant.concurrent`` (an experiment's launcher binds its allocator path, relay
prefix, pod bound and reserve there, and its grant authorizes each arm's cap); every other kind keeps one billing
resource at a time, and `coordinate_round` refuses a kind that is not registered.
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
    """The kind's allocator members; none before the allocator exists (no session can be active without joining it:
    `sessions_problems` then refuses the arm as no member, `relay_room`'s join refuses, the issue check names the
    missing allocator)."""
    from shared.pod import relay_allocator as RA
    if not Path(ck.allocator()).is_file():
        return {}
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


# ---- issue, allocator and coordinator: the same for every concurrent kind ----------------------------------------

def open_artifacts(runs: Path, kind: str) -> dict[str, dict]:
    """Every issued artifact of ``kind`` under ``runs`` still open: run -> its arm and hard cap. Open until its
    closeout's outcome is recorded with its pod known gone (`ended`); an unconfirmed teardown keeps it open (an
    unknown resource state funds nothing)."""
    import json
    out = {}
    for d in sorted(Path(runs).glob(f"{kind}_*")) if Path(runs).is_dir() else []:
        a = d / "governance" / "authorization.json"
        if not a.is_file() or all(ended(d)):
            continue
        doc = json.loads(a.read_text())
        sc = doc.get("stage_conditions") or {}
        if sc.get("kind") == kind and sc.get("dry_run") != "true":
            out[d.name] = {"arm": sc.get("arm"), "hard_cap_usd": float(doc.get("hard_cap_usd") or 0.0)}
    return out


def issue_problems(ck: ConcurrentKind, arm: str, request: dict, runs: Path, kind: str, relay: dict | None = None, *,
                   create_hint: str = "create the kind's allocator before any pod") -> list[str]:
    """The issue's share of the concurrent sessions: the allocator stands and holds ``arm``; the live relay (when
    read) holds every member's limit not yet held and the static reserve; no other open artifact of the arm; the live
    remainder (project cap and balance) less every other open artifact's cap and reserve holds this one's."""
    from shared.pod import relay_allocator as RA
    bad = []
    p = ck.allocator()
    if not Path(p).is_file():
        bad.append(f"no relay allocator at {p}: {create_hint}")
    else:
        doc = RA.load(p)
        bad += RA.invariant_problems(doc)
        if arm not in doc["members"]:
            bad.append(f"{arm} is not a member of the allocator")
        if relay is not None:
            need = RA.unheld_bytes(doc) + int(doc["static_reserved_bytes"])
            if int(relay["headroom_bytes"]) < need:
                bad.append(f"the relay holds {relay['headroom_bytes'] / GIB:.2f} GiB free, the allocator's members "
                           f"may still add {need / GIB:.2f} GiB: something outside the allocator took room")
    opn = open_artifacts(runs, kind)
    same = [r for r, x in opn.items() if x["arm"] == arm]
    if same:
        bad.append(f"{arm} already has an open artifact {same}: one session per candidate")
    pos = request.get("position") or {}
    if pos:
        avail = min(float(pos.get("project_remaining_usd") or 0.0), float(pos.get("balance_usd") or 0.0))
        others = sum(x["hard_cap_usd"] + ck.reserve_usd for x in opn.values() if x["arm"] != arm)
        need = float(request.get("hard_cap_usd") or 0.0) + ck.reserve_usd
        if avail - others < need:
            bad.append(f"${avail:.4f} live less the other open artifacts' ${others:.4f} leaves less than this one's "
                       f"${need:.4f}")
    return bad


def create_allocator(ck: ConcurrentKind, *, bases: dict, slot_bytes: int, static_reserved_bytes: int,
                     margin_bytes: int, relay_live: dict, account_pods, basis: dict | None = None) -> dict:
    """The kind's allocator, once, before any pod: refused when the account holds a pod (its capacity is measured
    before any session adds bytes) or when the live headroom less ``margin_bytes`` does not hold every base, the
    slot and the static reserve (`relay_allocator.create`)."""
    from shared.pod import relay_allocator as RA
    if account_pods:
        raise RA.AllocatorError("pods exist: the allocator's capacity is measured before any session adds bytes")
    cap = int(relay_live["headroom_bytes"]) - int(margin_bytes)
    return RA.create(ck.allocator(), capacity_bytes=cap, slot_bytes=int(slot_bytes),
                     static_reserved_bytes=int(static_reserved_bytes), bases=dict(bases),
                     basis={"relay_live": {k: relay_live.get(k) for k in ("headroom_bytes", "headroom_gib", "used_gib",
                                                                          "utc")},
                            "margin_bytes": int(margin_bytes), **(basis or {}),
                            "rule": "capacity = the live headroom less one margin; every member's base, the slot and "
                                    "the static reserve must fit it"})


#: a wait for room longer than this is logged every coordinator round (a slot's typical hold is minutes)
STALE_WAIT_S = 1800.0


def coordinate_round(v, authorization, kind: str, root: Path) -> dict:
    """One allocator round over ``kind``'s members whose session is live (its pod's ssh endpoint in its launch log,
    no closeout yet): their pods' ledgers read and set (`relay_allocator.round_once`). A member whose session has
    closed out has its superseded save points reclaimed (`session.reclaim_arm`) and leaves the allocator (`end`: its
    slot released only once its pod is gone)."""
    import re
    import time
    from aadistill.infrastructure.remote import SSHTarget
    from shared import study_engineering as SE
    from shared.pod import relay_allocator as RA
    from stages.depth_merge import session as S
    if kind not in v.concurrent:
        raise ValueError(f"{kind} is not a concurrent kind of {v.key}: it keeps one billing resource at a time")
    ck = v.concurrent[kind]
    path = ck.allocator()
    runs = Path(root) / v.logs / "runs"
    doc = RA.load(path)
    controls, gone_runs = {}, []
    for arm, m in doc["members"].items():
        act = m.get("active") or {}
        run = m.get("active_run")
        if not run:
            if doc.get("slot_holder") == arm and m.get("runs"):
                gone_runs.append((arm, m["runs"][-1]))    #: ended still holding the slot: read again each round
            continue
        if ended(runs / run)[0]:
            gone_runs.append((arm, run))
            continue
        lg = Path(act.get("scr") or "") / "launch.log"
        #: the runner's log carries the pod's raw output (not always UTF-8): read it as bytes replaced
        hits = re.findall(r"TCP 22 at ([0-9.]+):(\d+)", lg.read_text(errors="replace")) if lg.is_file() else []
        if not hits:
            continue
        host, port = hits[-1]
        ev = Path(SE.evidence_dir(S.launch_spec(v, authorization, kind, arm=arm), run))
        ledger = str(ev.parent / f"relay_ledger_{run}.json")
        controls[arm] = RA.PodControl(SSHTarget(host, port), repo=SE.POD_REPO, python="/opt/train/bin/python",
                                      ledger=ledger, lock=ledger + ".lock")
    ended_rows = []
    for arm, run in gone_runs:
        try:
            rec = S.reclaim_arm(v, kind, arm)
        except Exception as exc:                                 # noqa: BLE001 -- recorded; the end still reads
            rec = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        got = end(ck, arm, run, gone=ended(runs / run)[1])
        ended_rows.append({"arm": arm, "run_id": run, "reclaim": {k: rec.get(k) for k in ("error",) if k in rec} or
                           "done", "slot_holder": got.get("slot_holder")})
    out = RA.round_once(path, controls) if controls else {"actions": [], "limits": {}}
    out["ended"] = ended_rows
    for arm, m in RA.load(path)["members"].items():
        since = RA._epoch(m.get("waiting_since"))
        if since is not None and time.time() - since > STALE_WAIT_S:
            RA.log(path, "waiting_long", key=arm, waiting_since=m["waiting_since"], waiting_what=m.get("waiting_what"),
                   slot_holder=RA.load(path).get("slot_holder"))
    return out


def coordinate(v, authorization, kind: str, root: Path, *, every_s: float = 60.0, rounds: int | None = None,
               on_stop=None) -> None:
    """`coordinate_round` every ``every_s`` until no member has an active session (or ``rounds``); each round's
    actions appended to the allocator's log; an exception is logged and the loop goes on (a pod's ledger never needs
    the coordinator to stay within its limit). ``on_stop`` runs once the last session has left."""
    import time
    from shared.pod import relay_allocator as RA
    path = v.concurrent[kind].allocator()
    n = 0
    while rounds is None or n < rounds:
        n += 1
        try:
            got = coordinate_round(v, authorization, kind, root)
            if got["actions"] or got["ended"]:
                RA.log(path, "round", actions=len(got["actions"]), ended=got["ended"], slot_holder=got.get("slot_holder"))
        except Exception as exc:                                    # noqa: BLE001 -- logged; the next round retries
            RA.log(path, "round_failed", error=f"{type(exc).__name__}: {str(exc)[:400]}")
        doc = RA.load(path)
        if rounds is None and n > 30 and not any(m.get("active_run") for m in doc["members"].values()):
            RA.log(path, "coordinator_stopped", why="no member has an active session")
            if on_stop is not None:
                on_stop()
            return
        time.sleep(every_s)
