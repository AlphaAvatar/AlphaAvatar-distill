#!/usr/bin/env python3
"""The four balances, computed from the records that own them.

    PYTHONPATH=src python scripts/maintenance/consolidation/derive_budget.py
    PYTHONPATH=src python scripts/maintenance/consolidation/derive_budget.py --json

Four limits bind SEPARATELY and do not transfer into one another:

    formal       the formal-session allowance, spent only by formal launcher
                 sessions
    engineering  the GPU engineering allowance, spent only by engineering
                 validation
    package      formal + engineering, the approved package
    project      the cumulative project cap

Dividing the wrong one by the per-session ceiling is how the repository came to
state that three full-ceiling sessions were fundable when two were. `$51.0465`
of package balance buys three ceilings only if the engineering allowance can pay
for a formal probe, and it cannot: the formal allowance had `$45.0465` left,
which is `$0.3960` short of a third ceiling. The arithmetic was never wrong —
the wrong quantity was divided.

So this computes each balance from its own source and reports how many complete
sessions the FORMAL allowance funds. Nothing here decides policy, raises a cap
or authorizes a launch; it replaces a number that was being maintained by hand
in several documents at once.

Sources, all already owned elsewhere:

* the allowances and the ceiling — `configs/stages/stage-1/phase_c1/authorization.json`
  → `execution_package`, the maintainer decision;
* what each formal session actually cost — that session's own
  `closeout/outcome.json`, discovered through the run index so a session cannot
  be missed by being in the layout this script did not think of;
* engineering spend — the campaign record, which is cumulative by construction.

A session whose closeout records no cost is reported, not assumed to be free: a
missing cost is an unknown, and an unknown silently read as zero understates
what has been spent.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

PACKAGE = "configs/stages/stage-1/phase_c1/authorization.json"
RUN_INDEX = "logs/index.json"
CAMPAIGN = "logs/stages/stage-1/phase_c1/validations/cuda-stage-f/v1/campaign.json"

#: What makes a `campaign.json` an engineering campaign. Discovery keys on this
#: rather than on where the file sits — see `_campaign_records`.
ENGINEERING_CAMPAIGN_SCHEMA = "aadistill.engineering_campaign/v1"

def funded_experiment_ids(pkg: Mapping[str, Any]) -> tuple[str, ...]:
    """Whose formal sessions spend THIS package's formal allowance.

    Read from the package's own configuration, never hardcoded here. It WAS
    hardcoded -- `FORMAL_EXPERIMENT = "phase_c1"` -- and the consequence was
    not cosmetic: the 2026-09-28 amendment funds formal C3 from this same
    $55.00 allowance and makes `remaining formal allowance >= derived session
    ceiling` one of the three conditions a C3 authorization must satisfy, so
    two C3 sessions costing $30.3807 reached the project cumulative while the
    formal book reported them as never having happened. A session that must
    pass a formal-allowance gate is a session that spends it.

    A run whose own records state a `package_id` is attributed by that, in
    `formal_sessions`; this list covers runs that predate the field, because
    historical authorizations are preserved rather than rewritten.
    """
    block = pkg.get("funds_formal_sessions_of") or {}
    ids = tuple(block.get("experiment_ids") or ())
    if not ids:
        raise SystemExit(
            "the execution package declares no `funds_formal_sessions_of."
            "experiment_ids`, so which sessions spend the formal allowance is "
            "unknown. Refusing to guess -- a formal balance computed over an "
            "unestablished set is not a balance a launch may rest on.")
    return ids


def load(rel: str, root: Path) -> dict:
    return json.loads((root / rel).read_text())


#: Where the maintainer's project-cap decisions are recorded since 2026-10-22:
#: every study grant states the project cap it was issued under. Since
#: 2026-12-02 the grants live in each experiment's ``budget/approvals/``
#: (`shared.budget_records.approvals` finds every one; before, they were all in
#: ``logs/budget/approvals/``).


def latest_project_cap(root: Path, package_cap: float | None) -> dict:
    """The project cap the most recent maintainer grant states, beside the package's.

    `accepted_pricing.cumulative_cap_usd` was the cap's only owner, and it was
    caught up by hand when grants raised it (2026-10-24). The H1-PA ($731) and
    mixed-calibration ($740) grants were never caught up, so this script went on
    deriving the remainder against $712.17 while every issuer used $740 (the
    2026-10-27 accounting audit). Reading the newest grant that states the cap
    removes the hand step; nothing is edited. Grants sharing the newest date
    must agree, or this refuses rather than choose.
    """
    from shared import budget_records as BR
    rows = []
    for p in BR.approvals(root):
        try:
            doc = json.loads(p.read_text())
        except ValueError as exc:
            raise SystemExit(f"{p.relative_to(root)}: a grant that does not parse cannot state the cap: {exc}")
        #: a grant file may hold a later decision's grant of one arm (``arm_grants.<arm>``, study_engineering.
        #: write_arm_grant): its own date and project cap, read like a grant of its own
        blocks = [(str(p.relative_to(root)), doc)] + [(f"{p.relative_to(root)} :: arm_grants.{a}", b)
                                                       for a, b in (doc.get("arm_grants") or {}).items()]
        for owner, d in blocks:
            if d.get("project_cumulative_cap_usd") is not None and d.get("granted_utc"):
                before = d.get("project_cap_before_usd")
                rows.append((str(d["granted_utc"])[:10], float(d["project_cumulative_cap_usd"]), owner,
                             None if before is None else float(before)))
    if not rows:
        return {"cap_usd": package_cap, "owner": f"{PACKAGE} :: accepted_pricing.cumulative_cap_usd",
                "package_cap_usd": package_cap}
    day = max(r[0] for r in rows)
    newest = [r for r in rows if r[0] == day]
    caps = {r[1] for r in newest}
    if len(caps) != 1:
        #: grants of one day that state different caps are ordered only by what a raising grant names as the cap it
        #: replaces (``project_cap_before_usd``, written by the decision that sets a new cap): the newest is the one
        #: cap no grant of the day replaced, and every other cap of the day lies on its chain of replaced caps
        replaced = {r[3] for r in newest if r[3] is not None and r[3] != r[1]}
        heads = caps - replaced
        chain, cur = set(), next(iter(heads)) if len(heads) == 1 else None
        while cur is not None and cur not in chain:
            chain.add(cur)
            nxt = {r[3] for r in newest if r[1] == cur and r[3] is not None and r[3] != cur}
            cur = next(iter(nxt)) if len(nxt) == 1 else None
        if len(heads) != 1 or not caps <= chain:
            raise SystemExit(f"grants dated {day} state different project caps: {[r[:3] for r in newest]}")
        newest = [r for r in newest if r[1] == next(iter(heads))]
    cap = newest[0][1]
    if package_cap is not None and cap < float(package_cap):
        raise SystemExit(f"the newest grant's project cap {cap} is below the package's "
                         f"{package_cap}: a cap is never lowered by inference; reconcile the records")
    return {"cap_usd": cap, "owner": newest[0][2], "granted_utc": day,
            "package_cap_usd": package_cap}


def formal_sessions(root: Path, funded: Sequence[str],
                    package_id: str | None = None) -> list[dict]:
    """Every formal session, with what it cost, discovered through the index.

    Through the index rather than by globbing a directory, because sessions
    exist in two layouts and a glob written for one silently omits the other —
    the same defect that made `by_experiment` count only legacy runs.

    `funded` is the package's declared set. A run that states its own
    `package_id` is attributed by that instead, so the declared set only ever
    has to cover records written before that field existed.
    """
    index = load(RUN_INDEX, root)
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for entry in [*index.get("runs", []), *index.get("unrecorded", [])]:
        stated = entry.get("package_id")
        if stated is not None:
            if package_id is not None and stated != package_id:
                continue
        elif entry.get("experiment_id") not in funded:
            continue
        key = (entry["experiment_id"], entry["run_id"])
        if key in seen:
            continue
        seen.add(key)
        rec = {"run_id": entry["run_id"], "cost_usd": None,
               "source": None, "root": entry.get("root")}
        for cand in _outcome_paths(root, entry):
            if not cand.is_file():
                continue
            try:
                doc = json.loads(cand.read_text())
            except json.JSONDecodeError:
                continue
            #: Three shapes exist in the record set. All are read rather than
            #: one being normalised away, because rewriting a closed session's
            #: evidence to suit a reader is not a repair.
            #:
            #: `money.all_in_usd` IS PREFERRED WHEN PRESENT, and the order
            #: matters: `cost.actual_usd` is the GPU price times elapsed time,
            #: which is what the runner can read from the provider, while every
            #: cap in this project is denominated ALL-IN -- D1's ceiling
            #: decomposes into `gpu_hard_usd` plus `disk_hard_usd` because
            #: RunPod bills container disk separately. Booking the GPU-only
            #: figure against an all-in ceiling understated D1's four
            #: behavioural subruns by $0.1125 and made the remaining allowance
            #: look larger than it was. No closeout in the set states both
            #: shapes, so this ordering changes no historical total; it decides
            #: which figure wins for documents that state both from now on.
            cost = (doc.get("budget") or {}).get("this_attempt")
            if cost is None:
                cost = (doc.get("money") or {}).get("all_in_usd")
            if cost is None:
                cost = (doc.get("cost") or {}).get("actual_usd")
            if cost is not None:
                rec["cost_usd"] = float(cost)
                rec["source"] = cand.relative_to(root).as_posix()
            break
        out.append(rec)
    return sorted(out, key=lambda r: r["run_id"])


def _outcome_paths(root: Path, entry: dict) -> list[Path]:
    """Where a session's closeout could be, across every entry shape.

    Three shapes exist and all three are read. A modern entry carries `root`. A
    legacy entry carries `components`, which is a MAPPING of role to path in the
    committed index — iterating it as a list of strings yields its keys, finds
    nothing, and reports every session as costless. That is how this first ran:
    it printed `$0.0000 spent` against a package that had booked `$0.3960`.
    """
    out: list[Path] = []
    if entry.get("root"):
        out.append(root / entry["root"] / "closeout/outcome.json")
    comps = entry.get("components")
    if isinstance(comps, dict):
        if comps.get("root"):
            out.append(root / comps["root"] / "closeout/outcome.json")
        for v in comps.values():
            if isinstance(v, str) and v.endswith("outcome.json"):
                out.append(root / v)
    elif isinstance(comps, list):
        for c in comps:
            if isinstance(c, str) and c.endswith("outcome.json"):
                out.append(root / c)
            elif isinstance(c, dict) and str(c.get("path", "")).endswith(
                    "outcome.json"):
                out.append(root / c["path"])
    return out


def project_sessions(root: Path) -> list[dict]:
    """EVERY recorded run with a stated cost, whatever experiment it belongs to.

    `formal_sessions` above is scoped to the experiment whose package is being
    booked, and that scope is correct for a package balance: an allowance is
    spent only by the sessions it funds. It is wrong for the PROJECT balance,
    and the omission was not theoretical — Phase-C2 attempt 2 spent `$0.0552`
    and the project cumulative could not see it, because this module's only
    session discovery filtered on `FORMAL_EXPERIMENT`.

    Generic, and deliberately not a second experiment list: a new experiment
    contributes to the project total the day it records a closeout cost, with no
    edit here. That is the property the fix has to have — a phase name in a
    conditional would have to be added again for Stage 2, Stage 3 and every
    model family after them.
    """
    index = load(RUN_INDEX, root)
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    read: set[Path] = set()
    for entry in [*index.get("runs", []), *index.get("unrecorded", [])]:
        key = (entry.get("experiment_id"), entry.get("run_id"))
        if None in key or key in seen:
            continue
        seen.add(key)
        rec = {"experiment_id": key[0], "run_id": key[1],
               "cost_usd": None, "source": None, "shape": None}
        for cand in _outcome_paths(root, entry):
            if not cand.is_file():
                continue
            read.add(cand.resolve())
            doc = json.loads(cand.read_text())
            cost, shape = _closeout_cost(doc)
            if cost is not None:
                rec["cost_usd"] = cost
                rec["source"] = str(cand.relative_to(root))
                rec["shape"] = shape
                break
        out.append(rec)
    return out + _sessions_the_index_misses(root, seen, read)


def _closeout_cost(doc: Mapping[str, Any]) -> tuple[float | None, str | None]:
    """A closeout's cost and the shape it was read from, or `(None, None)`.

    THE CLOSEOUT'S OWN AUTHORITATIVE FIGURE FIRST, then the older shapes, which
    remain supported because the closeouts that use them are frozen evidence and
    are not being rewritten.

    `money.all_in_usd` is the behavioural closeout's shape and it is the only one
    of the three that is ALL-IN: `cost.actual_usd` carries GPU alone, because the
    runner reads GPU alone from the provider. Container disk is billed separately
    at $0.10/GB/month and a GPU-only figure silently understates a 120 GB
    session. ORDERED BEFORE `cost.actual_usd`, which it previously was NOT.
    Preferring a GPU-only figure over an all-in one, for a cap that is
    denominated all-in, is the defect the 2026-10-11 maintainer decision named:
    it understated D1's four behavioural subruns by $0.1125. No closeout states
    both shapes, so no historical total moves; this decides the winner for
    documents that state both.
    """
    for shape, cost in (
            ("budget.this_attempt", (doc.get("budget") or {}).get("this_attempt")),
            ("money.all_in_usd", (doc.get("money") or {}).get("all_in_usd")),
            ("cost.actual_usd", (doc.get("cost") or {}).get("actual_usd")),
            #: AFFIRMATIVELY $0, which is not the same as unknown. A closeout
            #: that states no provider resource was ever created has said what
            #: it cost: nothing was billed because nothing existed to bill.
            #: Without this, a post-anchor attempt that was retired before
            #: reaching a provider lands in `sessions_without_recorded_cost`
            #: beside the pre-anchor runs, and a reader can no longer tell
            #: "excluded because it predates the anchor" from "post-anchor and
            #: nobody knows". It is the same rule the launcher's
            #: `prior_attempt_actual` applies, and it is guarded the same way:
            #: the document must SAY `false`. Missing, null or true all fall
            #: through to UNKNOWN.
            ("no_provider_resource",
             0.0 if doc.get("provider_resource_created") is False else None)):
        if cost is not None:
            return float(cost), shape
    return None, None


def _sessions_the_index_misses(root: Path, seen: set[tuple[str, str]],
                               read: set[Path]) -> list[dict]:
    """Runs that exist on disk and that `logs/index.json` does not reach.

    THE INDEX IS NAVIGATION, AND THE PROJECT TOTAL WAS READING ONLY IT. The
    index is rebuilt by hand (`record_run_index.py`); nothing that writes a
    closeout updates it. On 2026-10-21 the 28 Stage-0 calibration-volume runs
    after 2026-10-19 -- `$107.9227` of closed, provider-billed spend -- were
    missing from it, so this deriver reported the project at `$517.6571` with
    `$126` left while the runs' own closeouts summed to `$625.5798` and `$18.08`.
    The experiment's own envelope gate read its closeouts directly and was never
    wrong; the project figure every document quoted was.

    So the tree is searched as well, and a run is counted ONCE: a closeout
    already read through an index entry, or a run whose (experiment, run) the
    index names, is skipped. Two cases are found:

    * a closeout the index does not reach -- counted at its own figure and named
      `indexed: False`, so the gap is visible rather than silently repaired;
    * a run that CREATED a provider resource and has no closeout yet -- an open
      session. It is booked at its authorized hard cap when its authorization
      states one, which is what it can still cost, and is otherwise an unknown
      that `project_balance` refuses to net against the cap.
    """
    logs = root / "logs"
    if not logs.is_dir():
        return []
    out: list[dict] = []

    def key_of(run_dir: Path, doc: Mapping[str, Any]) -> tuple[str, str]:
        exp = doc.get("experiment_id") or (
            run_dir.parent.parent.name if run_dir.parent.name == "runs"
            else run_dir.parent.name)
        return exp, doc.get("run_id") or run_dir.name

    for path in sorted(logs.rglob("closeout/outcome.json")):
        if path.resolve() in read:
            continue
        try:
            doc = json.loads(path.read_text())
        except (OSError, ValueError):
            doc = {}
        key = key_of(path.parent.parent, doc)
        if key in seen:
            continue
        seen.add(key)
        cost, shape = _closeout_cost(doc)
        out.append({"experiment_id": key[0], "run_id": key[1], "cost_usd": cost,
                    "source": path.relative_to(root).as_posix(), "shape": shape,
                    "indexed": False})

    for path in sorted(logs.rglob("runtime/session.json")):
        run_dir = path.parent.parent
        if (run_dir / "closeout/outcome.json").is_file():
            continue
        try:
            doc = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not doc.get("provider_resource_created"):
            continue
        key = key_of(run_dir, doc)
        if key in seen:
            continue
        seen.add(key)
        cap = None
        auth = run_dir / "governance/authorization.json"
        if auth.is_file():
            try:
                cap = json.loads(auth.read_text()).get("hard_cap_usd")
            except (OSError, ValueError):
                cap = None
        out.append({"experiment_id": key[0], "run_id": key[1],
                    "cost_usd": None if cap is None else float(cap),
                    "source": path.relative_to(root).as_posix(),
                    "shape": None if cap is None else "open.hard_cap_usd",
                    "indexed": False, "open": True})
    return out


def project_balance(root: Path, pkg: dict, cap: float | None,
                    campaigns: list[dict] | None = None) -> dict:
    """The PROJECT cumulative, across every experiment, from one stated anchor.

    `anchor + every recorded closeout cost + every engineering campaign
    booked since the anchor`. The anchor is the maintainer's stated project
    total at the moment the current package opened, and every run that predates
    it records no cost — so the sum is exactly the spend since, with nothing
    double counted. That is an invariant rather than a coincidence, so it is
    stated here and the runs that carry no cost are NAMED: adding a cost to a
    pre-anchor closeout would break it, and this is where a reader would look.

    **The campaign term was missing, and it hid real money.** This read run
    closeouts alone. An engineering campaign is not a run — it has no
    `closeout/outcome.json` — so four CUDA validations and the C2 durable
    staging, `$1.9699` between them, were charged to their packages' books and
    to nothing else. The project cumulative is the whole project's cap, and a
    dollar spent on a provider counts against it whichever book authorized it.
    Campaigns authorized BEFORE the anchor are already inside it and are
    excluded, by the same rule that excludes pre-anchor runs.

    It is still kept apart from the formal/engineering/package balances above.
    Those are one experiment's execution package; this is the whole project's
    cap, and an unused package allowance does not become another experiment's
    headroom.
    """
    #: From the MAINTAINER's own package decision, which states the project
    #: total at the moment it opened. The renderer used to read this anchor off
    #: the state snapshot, which is derived navigation: a figure computed from a
    #: document that is itself rendered from the figure is self-consistent
    #: whatever it says.
    anchor = pkg.get("cumulative_spend_at_approval_usd")
    if anchor is None or cap is None:
        return {"unavailable": ("the package states no project anchor or cap, "
                                "so a project cumulative cannot be derived")}
    sessions = project_sessions(root)
    priced = [s for s in sessions if s["cost_usd"] is not None]
    unpriced = [f"{s['experiment_id']}/{s['run_id']}" for s in sessions
                if s["cost_usd"] is None]
    since = round(sum(s["cost_usd"] for s in priced), 4)
    #: Found on disk, not through the index: counted above, and NAMED here so a
    #: stale index is visible instead of silently compensated for.
    unindexed = [f"{s['experiment_id']}/{s['run_id']}" for s in sessions
                 if s.get("indexed") is False]
    #: An open session with no hard cap to book has no bound at all, so the
    #: remainder is not a number anything may be planned against.
    open_unbounded = [f"{s['experiment_id']}/{s['run_id']}" for s in sessions
                      if s.get("open") and s["cost_usd"] is None]
    by_experiment: dict[str, float] = {}
    for s in priced:
        by_experiment[s["experiment_id"]] = round(
            by_experiment.get(s["experiment_id"], 0.0) + s["cost_usd"], 4)
    #: EVERY ENGINEERING CAMPAIGN THAT IS NOT ALREADY INSIDE THE ANCHOR. A
    #: campaign attributed `before_this_package` predates the anchor and is
    #: counted in it; one attributed to any package that opened at or after it
    #: is not. An `unknown` is NAMED and excluded rather than folded in as
    #: zero, because a project total over unestablished attribution is not a
    #: figure a launch may rest on.
    camps = list(campaigns or [])
    counted = [c for c in camps
               if c.get("cost_usd") is not None
               and c.get("attribution") in ("this_package", "other_package")]
    campaign_since = round(sum(c["cost_usd"] for c in counted), 4)
    campaign_unknown = [c.get("campaign") for c in camps
                        if c.get("attribution") == "unknown"]
    cumulative = round(float(anchor) + since + campaign_since, 4)
    return {
        "cap_usd": float(cap),
        "anchor_usd": float(anchor),
        "engineering_campaign_spend_since_anchor_usd": campaign_since,
        "engineering_campaigns_counted": [
            {"campaign": c.get("campaign"), "cost_usd": c["cost_usd"],
             "attribution": c["attribution"]} for c in counted],
        "engineering_campaigns_unattributed": campaign_unknown,
        "_campaigns_are_counted_here": (
            "an engineering campaign is not a run and has no closeout, so it "
            "reached its package's book and nothing else. A dollar spent on a "
            "provider counts against the project cap whichever book "
            "authorized it."),
        "_anchor_is": ("the project total when the current package opened, "
                       "stated by the maintainer and never back-computed"),
        "spent_since_anchor_usd": since,
        "_spent_since_anchor_is_runs_only": (
            "closeout costs from run records; the engineering campaign term is "
            "reported separately above and both are in cumulative_spend_usd"),
        "cumulative_spend_usd": cumulative,
        "remaining_usd": (None if open_unbounded
                          else round(float(cap) - cumulative, 4)),
        "contributions_by_experiment": dict(sorted(by_experiment.items())),
        "priced_sessions": len(priced),
        "sessions_without_recorded_cost": unpriced,
        "sessions_not_in_the_run_index": unindexed,
        "open_sessions_without_a_bound": open_unbounded,
        "_found_on_disk": ("runs the run index does not reach are counted from "
                           "their own records and named above; an open session "
                           "is booked at its authorized hard cap, and one with "
                           "no cap leaves `remaining_usd` null"),
        "_invariant": ("every run predating the anchor records no closeout "
                       "cost, so `anchor + all recorded costs` double counts "
                       "nothing. Adding a cost to a pre-anchor closeout would "
                       "break that, which is why the costless runs are named."),
        "_not_a_permission": ("remaining project headroom is not authorization "
                              "to spend it, and an unused package allowance "
                              "does not transfer between experiments"),
    }


def derive(root: Path = REPO_ROOT) -> dict:
    config = load(PACKAGE, root)
    pkg = config["execution_package"]
    #: The PROJECT cap lives with the accepted pricing, not in the package: the
    #: package is one experiment's allowance and the cap bounds everything ever
    #: spent. Reading it from the wrong block is what returned "no project cap".
    package_cap = (config.get("accepted_pricing") or {}).get("cumulative_cap_usd")
    cap_source = latest_project_cap(root, package_cap)
    project_cap = cap_source["cap_usd"]
    formal_allow = float(pkg["formal_allowance_usd"])
    eng_allow = float(pkg["gpu_engineering_allowance_usd"])
    total = float(pkg["package_total_usd"])
    ceiling = float(pkg["per_attempt_hard_ceiling_usd"])
    cap = float(pkg["cumulative_cap_usd"]) if "cumulative_cap_usd" in pkg else None

    funded = funded_experiment_ids(pkg)
    sessions = formal_sessions(root, funded, pkg.get("package_id"))
    #: Only sessions run UNDER this package spend its formal allowance. Earlier
    #: attempts were funded by earlier decisions and are in the project
    #: cumulative, not in this package's book.
    booked = float(pkg.get("booked_before_amendment_usd", 0.0))
    priced = [s for s in sessions if s["cost_usd"] is not None]
    unknown = [s["run_id"] for s in sessions if s["cost_usd"] is None]

    #: THE SESSIONS ARE THE AUTHORITY, and the booking ledger is the check.
    #: It was the other way round, which was sound only while every funded
    #: session wrote a `package_booked_after` -- and C3's sessions do not.
    #: With the ledger authoritative, widening the funded set would have
    #: added C3's costs to `priced` and left `formal_spent` describing C1
    #: alone: a package book that silently omits two sessions it funded.
    formal_spent = round(sum(s["cost_usd"] for s in sessions
                             if s["cost_usd"] is not None), 4)
    approved = str(pkg.get("approved_utc") or "")
    campaigns = [_attribute(c, pkg.get("package_id"), approved)
                 for c in engineering_campaigns(root)]
    eng_spent = round(sum(c["cost_usd"] for c in campaigns
                          if c["attribution"] == "this_package"), 4)
    #: Unknowns are NAMED, never folded into a total as zero. A balance computed
    #: over unestablished attribution is not a balance a launch may rest on.
    unattributed = [c for c in campaigns if c["attribution"] == "unknown"]

    #: A zero here is a claim, and it was wrong once: the package's own book is
    #: cross-checked against the sessions, and a disagreement is raised rather
    #: than reported. A deriver that silently under-reports spend is worse than
    #: no deriver.
    #: A zero here is a claim, and it was wrong once. The booking ledger is
    #: still cross-checked -- but against the sessions that actually STATE a
    #: booking, which is the only set it describes. Checking it against every
    #: funded session would fail for a session that simply never wrote one.
    booking_stating = [s for s in priced if _states_booking(root, s)]
    ledger = _package_booked(root, booking_stating)
    ledger_sum = round(sum(s["cost_usd"] for s in booking_stating), 4)
    if booking_stating and abs(ledger_sum - ledger) > 0.0001:
        raise SystemExit(
            f"the package book says {ledger:.4f} booked but the sessions that "
            f"state a booking sum to {ledger_sum:.4f}: "
            f"{[(s['run_id'], s['cost_usd']) for s in booking_stating]}")
    if formal_spent == 0.0 and booked == 0.0 and not priced:
        raise SystemExit(
            "no session cost could be read at all, so spend would be reported "
            "as zero. Check the run index entry shapes before trusting this.")

    formal_left = round(formal_allow - formal_spent, 4)
    eng_left = round(eng_allow - eng_spent, 4)
    return {
        "schema": "aadistill.derived_budget/v1",
        "_what_this_is": (
            "the four balances, each computed from its own source. Derived, not "
            "maintained: a document that states one of these numbers should "
            "name this deriver rather than carry a hand-updated copy."),
        "package_id": pkg.get("package_id"),
        "per_session_ceiling_usd": ceiling,
        "formal": {"allowance_usd": formal_allow, "spent_usd": formal_spent,
                   "remaining_usd": formal_left},
        "engineering": {"allowance_usd": eng_allow, "spent_usd": eng_spent,
                        "remaining_usd": eng_left},
        "package": {"allowance_usd": total,
                    "spent_usd": round(formal_spent + eng_spent, 4),
                    "remaining_usd": round(total - formal_spent - eng_spent, 4)},
        #: The PROJECT balance, generic across experiments. It was `{cap_usd}`
        #: and nothing else, so the one number every document quotes as
        #: "cumulative project spend" was maintained by hand in several places
        #: and could not include a non-C1 session at all.
        "project": {**project_balance(root, pkg, project_cap, campaigns),
                    "cap_source": cap_source,
                    "_remaining_is_records_based": (
                        "cap minus the RECORDS' cumulative. The binding position is the provider's "
                        "billing plus unposted sessions and committed storage (mixed_governance.position; "
                        "<experiment>/budget/audits/), which is higher: the provider has billed more than the "
                        "records' anchor accounts for")},
        "engineering_campaigns": campaigns,
        "pending_reconciliation": [c["campaign"] for c in unattributed],
        #: `None` when anything is unreconciled: an arithmetic summary computed
        #: over an unknown is not a number a launch may be planned against. It
        #: is also NOT a permission when it is a number -- see below.
        #: CLAMPED AT ZERO. `floor(-0.9492 / 30)` is -1, and a negative count
        #: of fundable sessions is not a smaller number of sessions -- it is a
        #: category error that reads like one. The overspend is not hidden by
        #: the clamp: `formal.remaining_usd` stays negative and
        #: `formal_allowance_exceeded_by_usd` names it outright.
        "full_ceiling_sessions_fundable": (
            None if unattributed else max(0, int(formal_left // ceiling))),
        "formal_allowance_exceeded_by_usd": (
            round(-formal_left, 4) if formal_left < 0 else 0.0),
        "_formal_overspend_rule": (
            "a NEGATIVE formal remaining means the allowance is already "
            "exceeded, and no further formal session may be issued from it at "
            "any ceiling. It is reported rather than clamped, because the "
            "number a maintainer needs is how far over it is."),
        "_fundable_is_arithmetic_not_permission": (
            "how many complete sessions the remaining FORMAL allowance would "
            "cover. It restores no cap and grants nothing: a session still needs "
            "a grant, a launch-bound readiness record, an authorization and a "
            "bundle. `null` means an engineering cost is unattributed and the "
            "balance is provisional until reconciled."),
        "_fundable_rule": (
            "floor(FORMAL remaining / per-session ceiling). The formal allowance "
            "is the divisor's numerator because the engineering allowance cannot "
            "pay for a formal probe -- the limits do not transfer. Dividing the "
            "PACKAGE balance instead is what produced a count one too high."),
        "sessions": sessions,
        "sessions_without_recorded_cost": unknown,
        "_unknown_rule": (
            "a session whose closeout records no cost is listed, not treated as "
            "free. Reading an unknown as zero understates spend."),
        "authorizes": "nothing",
    }


def _states_booking(root: Path, session: Mapping[str, Any]) -> bool:
    """Does this session's closeout state a package booking at all?

    Sessions that do not are not evidence against the ledger; they are simply
    outside what it describes.
    """
    if not session.get("source"):
        return False
    doc = json.loads((root / session["source"]).read_text())
    return ((doc.get("budget") or {}).get("package_booked_after") is not None
            or (doc.get("cost") or {}).get("package_booked_unchanged_usd")
            is not None)


def _package_booked(root: Path, sessions: list[dict]) -> float:
    """What this package has booked, from the latest session that states it."""
    best = 0.0
    for s in sessions:
        if not s.get("source"):
            continue
        doc = json.loads((root / s["source"]).read_text())
        b = doc.get("budget") or {}
        c = doc.get("cost") or {}
        stated = b.get("package_booked_after")
        if stated is None:
            stated = c.get("package_booked_unchanged_usd")
        if stated is not None:
            best = max(best, float(stated))
    return round(best, 4)


def _historical(rel: str, root: Path) -> str:
    """Where a path recorded before the log reorganization lives now.

    Delegates to the migration's own table rather than hardcoding a prefix
    rewrite here: the mapping has one owner, and a second copy of it would be a
    second thing to update at the next move. Returns `rel` unchanged when the
    table has nothing for it, so a caller can simply try both.
    """
    try:
        sys.path.insert(0, str(root / "scripts"))
        from shared.run_layout import resolve_historical
    except ImportError:
        return rel
    try:
        return resolve_historical(rel, root)
    except Exception:                                          # noqa: BLE001
        return rel


def _campaign_records(root: Path) -> list[Path]:
    """Every engineering campaign ledger in the tree, wherever `logs/` puts it.

    This was `root.glob("logs/validations/*/*/campaign.json")`, a shape that
    stopped existing when the logs were reorganized under
    `logs/stages/stage-<n>/phase_<x>/validations/…`. The glob then matched
    NOTHING while two campaigns holding real spend sat in the tree, and the
    deriver reported `engineering … spent 0.0000` — the under-report its own
    docstring calls worse than no deriver. Found when the C2 full-search CUDA
    validation booked `$0.1453` and the project cumulative could not see a cent
    of it.

    So it searches by NAME rather than by a path shape. A campaign contributes
    the day it exists, at whatever depth the log layout happens to use, and the
    next reorganization does not silently zero the engineering book again.

    The name was only HALF of that, though: it still required a `validations`
    path component, which is a path shape wearing a different hat. The C3
    batch-invariance root-cause campaign sits under `investigations/` — it is a
    diagnostic, not a validation — and its `$3.00` ceiling would have been
    invisible to the project book for exactly the reason above.

    So the path component is gone and the only filter is EXCLUSIONARY: a
    `campaign.json` is a campaign unless it declares a schema saying it is
    something else. Requiring the right schema was the obvious version and it is
    wrong in the same direction as the glob — a record that simply forgot its
    `schema` line would vanish from the book, which is the under-report this
    function exists to prevent. Under-counting must be hard to cause; a false
    positive is loud, because `engineering_campaigns` will report it as
    `unknown` rather than as zero.
    """
    found = {}
    for path in root.rglob("campaign.json"):
        if ".git" in path.parts:
            continue
        try:
            schema = json.loads(path.read_text()).get("schema")
        except (OSError, ValueError):
            #: Kept, deliberately. `engineering_campaigns` classifies an
            #: unreadable record `unknown`, and "I could not read it" and "it
            #: cost nothing" are different facts.
            found[path.resolve()] = path
            continue
        if schema in (None, ENGINEERING_CAMPAIGN_SCHEMA):
            found[path.resolve()] = path
    return sorted(found.values())


def engineering_campaigns(root: Path) -> list[dict]:
    """Every engineering campaign, with what it cost and which package it is on.

    DISCOVERED, not named. This read one hardcoded path and returned `0.0` for
    anything whose status began with `CLOSED`, so a second campaign was invisible
    and a campaign that spent inside this package stopped counting the moment it
    was closed. Closure is a statement about whether more may be spent, not about
    whether anything was.

    Attribution is explicit where a record states it and DERIVED from dates where
    it does not: a campaign authorized before the package was approved was paid
    for by an earlier decision and is already inside
    `cumulative_spend_at_approval_usd`. Counting it again would charge one
    resource twice.

    A campaign whose cost or package cannot be established is returned with
    `attribution: "unknown"`. It is never silently read as zero.
    """
    out: list[dict] = []
    for p in _campaign_records(root):
        try:
            doc = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            out.append({"campaign": p.relative_to(root).as_posix(),
                        "cost_usd": None, "attribution": "unknown",
                        "why": "the campaign record cannot be read"})
            continue
        cost = doc.get("booked_usd")
        if cost is None:
            cost = doc.get("campaign_cost_usd")
        if cost is None and isinstance(doc.get("subruns"), list):
            parts = [s.get("cost_usd", s.get("subrun_cost_usd"))
                     for s in doc["subruns"]]
            cost = sum(x for x in parts if x is not None) if all(
                x is not None for x in parts) else None
        rec = {"campaign": p.relative_to(root).as_posix(),
               "campaign_id": doc.get("campaign_id"),
               "cost_usd": None if cost is None else round(float(cost), 4),
               "package_id": doc.get("package_id"),
               "granted_utc": None, "attribution": None}
        auth_rel = doc.get("authorization")
        if isinstance(auth_rel, str):
            #: Through the HISTORICAL-PATH table, because a campaign record
            #: written before the logs were reorganized names its authorization
            #: at the old `logs/validations/…` path. Stage F's does, and with the
            #: discovery glob fixed the deriver could suddenly find that record,
            #: fail to resolve its date, call the attribution "unknown" and
            #: correctly refuse to state how many sessions remain fundable.
            #:
            #: The record is NOT repointed to fix that. Its bytes are bound by
            #: sha256 in the stage-F interpretation amendment, which is
            #: hash-anchored evidence about a closed validation -- editing it to
            #: satisfy an accounting deriver is backwards, and a test caught the
            #: attempt. `resolve_historical` is the table that already exists
            #: for exactly this, and it is what the amendment's own test uses.
            for cand in (root / auth_rel, root / _historical(auth_rel, root)):
                try:
                    rec["granted_utc"] = json.loads(
                        cand.read_text()).get("granted_utc")
                except (json.JSONDecodeError, OSError):
                    continue
                break
        out.append(rec)
    return out


def _attribute(camp: dict, package_id: str, approved_utc: str) -> dict:
    """Decide whether a campaign's cost is charged to THIS package."""
    if camp["cost_usd"] is None:
        camp["attribution"] = "unknown"
        camp["why"] = "no cost could be read from the campaign record"
        return camp
    if camp.get("package_id"):
        camp["attribution"] = ("this_package" if camp["package_id"] == package_id
                               else "other_package")
        camp["why"] = f"the record states package_id {camp['package_id']!r}"
        return camp
    if not camp.get("granted_utc"):
        camp["attribution"] = "unknown"
        camp["why"] = ("the record states no package_id and its authorization "
                       "no date, so which decision paid for it is unestablished")
        return camp
    #: Date comparison on the ISO prefix: both are UTC and only the day matters.
    if camp["granted_utc"][:10] < approved_utc[:10]:
        camp["attribution"] = "before_this_package"
        camp["why"] = (f"authorized {camp['granted_utc'][:10]}, before this "
                       f"package was approved {approved_utc[:10]}; already "
                       "inside cumulative_spend_at_approval_usd")
    else:
        camp["attribution"] = "this_package"
        camp["why"] = (f"authorized {camp['granted_utc'][:10]}, on or after "
                       f"{approved_utc[:10]}")
    return camp


# ---- the provider's position: the newest committed snapshot and the newest recorded live read ------------------
#
# `project.remaining_usd` above is the RECORDS' remainder: the maintainer's anchor plus every recorded run and
# campaign cost. It misses what the provider billed that no run record owns, so it is higher than any provider
# position (2026-12-13: records $63.7209, the 12-03 snapshot $11.8425, the 12-13 live read $12.2850 -- and the
# state snapshot printed the first as `remaining_usd`, the number a new session reads first). The two below are
# the provider's, each with its time; none of the three authorizes or bounds a launch, which reads the provider
# live at issue (`shared.study_engineering.live_position`).

_NUM = r"\$([0-9][0-9,]*(?:\.[0-9]+)?)"
_LIVE_TEXT = (r"^live read (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d))(?:\s|:|$)",
              rf"committed {_NUM}", rf"{_NUM} under the {_NUM} cap", rf"balance {_NUM}")


def _utc(text: Any):
    from datetime import datetime, timezone
    if not isinstance(text, str):
        return None
    try:
        t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _money(text: str) -> float:
    return float(text.replace(",", ""))


def parse_live_text(text: Any) -> dict | None:
    """A grant closure's `provider_settlement` when it states a live read in the form the closures since 2026-12-07
    use ("live read <ISO time>: ... committed $X, $Y under the $Z cap, balance $B ..."): its time and figures. A text
    without a full timestamp, the committed figure or the remainder under the cap is not read (None)."""
    import re
    if not isinstance(text, str):
        return None
    t, c, u, b = (re.search(rx, text) for rx in _LIVE_TEXT)
    if not (t and c and u and _utc(t.group(1))):
        return None
    return {"utc": t.group(1), "committed_usd": _money(c.group(1)), "remaining_under_cap_usd": _money(u.group(1)),
            "cap_usd": _money(u.group(2)), "balance_usd": _money(b.group(1)) if b else None}


def _structured(d: Any) -> dict | None:
    """A live position written by code (`runtime/session.json :: live_position`, a grant's `position_at_proposal`)."""
    if not isinstance(d, dict) or _utc(d.get("fetched_utc")) is None:
        return None
    if not isinstance(d.get("committed_usd"), (int, float)) or \
            not isinstance(d.get("project_remaining_usd"), (int, float)):
        return None
    return {"utc": d["fetched_utc"], "committed_usd": d["committed_usd"],
            "remaining_under_cap_usd": d["project_remaining_usd"], "cap_usd": d.get("project_cap_usd"),
            "balance_usd": d.get("balance_usd")}


def live_reads(root: Path = REPO_ROOT) -> list[dict]:
    """Every recorded live provider read: each run's `runtime/session.json :: live_position` (at issue), each
    grant's `position_at_proposal`, and each grant closure's `provider_settlement` that states one
    (`parse_live_text`); each with the record and key it came from."""
    from shared import budget_records as BR
    root = Path(root)
    out = []
    for f in sorted((root / "logs").rglob("runtime/session.json")):
        try:
            doc = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        got = _structured(doc.get("live_position")) if isinstance(doc, dict) else None
        if got:
            out.append({**got, "record": f"{f.relative_to(root).as_posix()} :: live_position", "form": "structured"})

    def walk(o: Any, path: str):
        if isinstance(o, dict):
            for k, v in o.items():
                yield path + "/" + k, k, v
                yield from walk(v, path + "/" + k)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                yield from walk(v, f"{path}[{i}]")
    for f in BR.approvals(root):
        doc = json.loads(f.read_text())
        for path, key, v in walk(doc, ""):
            got = (_structured(v) if key == "position_at_proposal" else
                   parse_live_text(v) if key == "provider_settlement" else None)
            if got:
                out.append({**got, "record": f"{f.relative_to(root).as_posix()} :: {path.lstrip('/')}",
                            "form": "structured" if key == "position_at_proposal" else "text"})
    return out


def latest_live_read(root: Path = REPO_ROOT) -> dict | None:
    """The newest recorded live provider read (`live_reads`), by its own time; None when none is recorded."""
    reads = live_reads(root)
    return max(reads, key=lambda r: _utc(r["utc"])) if reads else None


def snapshot_position(root: Path = REPO_ROOT) -> dict | None:
    """`shared.project_position` on the newest committed provider snapshot, as of that snapshot's fetch time (the
    figure `logs/budget.md` renders); None when no snapshot states a fetch time."""
    from shared import budget_records as BR
    from shared import project_position as PP
    root = Path(root)
    snaps = [(json.loads(p.read_text()), p) for p in BR.provider_snapshots(root)]
    snaps = [(d, p) for d, p in snaps if isinstance(d, dict) and _utc(d.get("fetched_utc"))]
    if not snaps:
        return None
    snap, path = max(snaps, key=lambda x: _utc(x[0]["fetched_utc"]))
    pos = PP.position(root, snapshot=snap, now=_utc(snap["fetched_utc"]))
    return {"file": path.relative_to(root).as_posix(), "fetched_utc": snap["fetched_utc"],
            "provider_billed_usd": pos["provider_billed_usd"], "committed_usd": pos["committed_usd"],
            "remaining_under_cap_usd": pos["project_remaining_usd"], "cap_usd": pos["project_cap_usd"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    d = derive()
    if a.json:
        print(json.dumps(d, indent=1))
        return 0
    c = d["per_session_ceiling_usd"]
    for name in ("formal", "engineering", "package"):
        b = d[name]
        print(f"{name:12s} {b['remaining_usd']:>10.4f} remaining "
              f"of {b['allowance_usd']:.4f}  (spent {b['spent_usd']:.4f})")
    print(f"\nper-session ceiling {c:.4f}")
    print(f"full-ceiling sessions fundable from the FORMAL allowance: "
          f"{d['full_ceiling_sessions_fundable']}")
    if d["sessions_without_recorded_cost"]:
        print(f"\nsessions with no recorded cost: "
              f"{d['sessions_without_recorded_cost']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
