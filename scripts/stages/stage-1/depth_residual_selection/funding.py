"""Every grant that could hold project-cap headroom, at ONE ledger reading, and what that leaves the residual arm
($0; reads the provider, writes nothing unless asked; authorizes nothing).

A grant holds headroom only while it may still fund a session: an OPEN kind or arm of it, with its unspent ceiling
and its closeout reserve. Closure is read the way the issuer enforces it (`shared.study_engineering`):

* a kind is closed by ``kinds.<kind>.closed`` in its own grant or in a sibling grant of the same study (SOB1's
  ``sob1_train`` is defined in its study grant and closed in its phase-2 grant), or by the grant's top-level
  ``closed`` (a study-level closure, `require_open`);
* an arm is closed by ``arms_closed.<arm>``; a grant with arms (``arms_granted``, and child grants of their own in
  ``arm_grants``) holds headroom only for its open arms; a child grant is counted once, as its own envelope
  (`study_engineering.envelope` counts the parent's runs without the child's arms).

What an open grant has spent is read from the same reading: a closed-out run's recorded cost, and for a running
session the provider's billed rows of its pod in this snapshot (what ``committed`` already counts), so nothing is
counted twice or left out.

Legacy grants (no ``status``: the per-attempt grants of the Stage-1 autoinit series and the Stage-0 / Stage-2
programmes, all finished) are listed apart with the record that ends them; they hold nothing.
"""
from __future__ import annotations

import json
from pathlib import Path

from stages.depth_residual_selection.common import REPO

#: closed or completed programmes whose legacy grants have no machine-readable closure of the current schema
LEGACY_BASIS = {
    "h1pa_training_grant.json": "H1-PA PA2v + PA2 COMPLETE 2026-10-25 (logs/state/current.md); Research A's paid "
                                "authority closed by the maintainer 2026-11-11",
    "stage0_calibration_volume_programme_grant.json": "the Stage-0 calibration-volume programme closed "
                                                      "(logs/stages/stage-0/calibration_volume/closeout/programme_closeout.json)",
}


def _grants(root: Path) -> list[Path]:
    return sorted((root / "logs/stages").glob("stage-*/*/budget/approvals/*_grant.json"))


def _kinds(g: dict) -> list[str]:
    """The grant's session kinds; a study engineering grant names none (its one session kind is the study's)."""
    return list(g.get("kinds") or {}) or ([g["kind"]] if g.get("kind") else [f"{g.get('study', '?')} (study grant)"])


def kind_closed(g: dict, kind: str, siblings: list[dict]) -> dict | None:
    if g.get("closed"):
        return g["closed"] if isinstance(g["closed"], dict) else {"closed": g["closed"]}
    for doc in [g, *siblings]:
        c = ((doc.get("kinds") or {}).get(kind) or {}).get("closed")
        if c:
            return c if isinstance(c, dict) else {"closed": c}
    return None


def _closure_spent(c: dict) -> float | None:
    for k in ("spent_usd", "actual_usd", "spent"):
        if isinstance(c.get(k), (int, float)):
            return float(c[k])
    return None


def ledger(snapshot: dict, *, running: dict[str, str], recorded: dict[str, float], root: Path = REPO,
           expect_pods: tuple[str, ...] = ()) -> dict:
    """``running``: kind -> the pod of its live session (its spend so far read from ``snapshot``); ``recorded``: kind ->
    closed-out runs' recorded cost of an open kind."""
    from shared import project_position as PP
    pos = PP.position(Path(root), snapshot=snapshot, expect_pods=expect_pods)
    billed = {}
    for r in snapshot.get("pods") or []:
        billed[r.get("podId")] = billed.get(r.get("podId"), 0.0) + float(r.get("amount") or 0.0)
    rows, legacy = [], []
    docs = {p: json.loads(p.read_text()) for p in _grants(root)}
    for p, g in docs.items():
        rel = str(p.relative_to(root))
        if g.get("status") is None:
            ceil = g.get("ceiling_usd") or g.get("programme_ceiling_usd")
            legacy.append({"grant": rel, "ceiling_usd": ceil, "closed": bool(g.get("closed")),
                           "holds_usd": 0.0,
                           "basis": ("top-level closed" if g.get("closed") else LEGACY_BASIS.get(p.name) or
                                     ("a per-attempt grant (no cumulative ceiling), consumed by its one session"
                                      if ceil is None else "UNRESOLVED"))})
            continue
        siblings = [d for q, d in docs.items() if q.parent == p.parent and q != p]
        reserve = float(g.get("teardown_reserve_usd") or 0.0)
        arms = list(g.get("arms_granted") or [])
        children = g.get("arm_grants") or {}
        closed_arms = g.get("arms_closed") or {}
        for kind in _kinds(g):
            kc = kind_closed(g, kind, siblings)
            envelopes = []
            if arms or children:
                envelopes.append(("parent", arms, float(g.get("ceiling_usd") or 0.0), reserve))
                for arm, child in children.items():
                    envelopes.append((f"child grant ({arm})", [arm], float(child.get("ceiling_usd") or 0.0),
                                      float(child.get("teardown_reserve_usd") or 0.0)))
            else:
                envelopes.append(("grant", [], float(g.get("ceiling_usd") or 0.0), reserve))
            for role, env_arms, ceiling, res in envelopes:
                if kc:
                    state, spent, why = "closed (kind)", _closure_spent(kc), kc.get("utc") or ""
                elif env_arms and all(a in closed_arms for a in env_arms):
                    state = "closed (every arm: arms_closed)"
                    spent = sum(float(closed_arms[a].get("spent_usd") or 0.0) for a in env_arms)
                    why = ", ".join(f"{a} {closed_arms[a].get('utc')}" for a in env_arms)
                else:
                    state, why = "OPEN", ""
                    spent = float(recorded.get(kind, 0.0))
                    if kind in running:
                        spent += round(billed.get(running[kind], 0.0), 4)
                held = 0.0 if state != "OPEN" else round(ceiling - spent + res, 4)
                rows.append({"grant": rel, "kind": kind, "envelope": role, "arms": env_arms, "ceiling_usd": ceiling,
                             "spent_usd": None if spent is None else round(spent, 4),
                             "unspent_ceiling_usd": 0.0 if state != "OPEN" else round(ceiling - spent, 4),
                             "reserve_usd": res, "reserve_held_usd": res if state == "OPEN" else 0.0,
                             "state": state, "closed_at": why, "holds_usd": held})
    held = round(sum(r["holds_usd"] for r in rows), 4)
    unresolved = [x for x in legacy if x["basis"] == "UNRESOLVED"]
    return {"read_utc": pos.get("fetched_utc"),
            "position": {k: pos.get(k) for k in ("provider_billed_usd", "committed_usd", "project_cap_usd",
                                                 "project_remaining_usd", "balance_usd", "spend_per_hour")},
            "running_pods_billed_usd": {k: round(billed.get(v, 0.0), 4) for k, v in running.items()},
            "grants": rows, "legacy": legacy, "legacy_unresolved": unresolved,
            "held_by_open_grants_usd": held,
            "free_for_new_grants_usd": round(float(pos["project_remaining_usd"]) - held, 4)}


def residual_view(led: dict, need_total: float, dms_to_go: float, *, b_e_before: float = 3.0) -> dict:
    """The residual arm's funding from one ledger: now, as it would have read before B-E's closure was written, and
    after depth_margin_selection (its remaining sessions billing ``dms_to_go`` and its grants closing)."""
    rem = float(led["position"]["project_remaining_usd"])
    held = float(led["held_by_open_grants_usd"])
    dms = round(sum(r["holds_usd"] for r in led["grants"] if r["kind"] in ("dms_select", "dms_train")), 4)
    other = round(held - dms, 4)
    after_rem = round(rem - dms_to_go, 4)
    view = lambda free: {"free_usd": round(free, 2), "need_usd": need_total,  # noqa: E731
                         "gap_usd": round(max(0.0, need_total - free), 2), "fits": need_total <= free}
    return {"project_remaining_usd": rem, "held_by_depth_margin_selection_usd": dms,
            "held_by_other_open_grants_usd": other,
            "now": view(rem - held),
            "now_before_the_b_e_closure_was_recorded": view(rem - held - b_e_before),
            "after_depth_margin_selection": {**view(after_rem - other), "project_remaining_usd": after_rem,
                                             "assumes": f"its remaining sessions bill ${dms_to_go:.2f} and both its "
                                                        "grants close (their remainders void, nothing carried over)"},
            "rule": "free = project remaining - every open grant's unspent ceiling and reserve; a closed grant's "
                    "remainder is void: closing it frees headroom that was never spent, it is not income, and "
                    "nothing of it is transferred"}
