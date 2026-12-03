"""The data contract of the formal selection: the original calibration task, its frozen weights, and the refusal of
any pair set that does not meet the approved definition (CPU, $0).

**Weights are the original set's, frozen.** Every one of the 558 turns keeps the weight the KL's own aggregation
gives it on the FULL set: 1/5 per domain, equal over that domain's sub-types (mode included), equal over each
sub-type's turns. Nothing is renormalised over the turns that happen to carry a pair: a turn without a ready pair
leaves its weight unfilled, and the formal entry refuses (`problems`).

**Ready.** A turn is ready when its positive and its negative are both accepted under the contract:

* positive -- the original ``correct`` response, or a DERIVED response (a fresh sample of the same teacher) whose
  class is ``correct``; an original tool turn whose content no gold decides (``unverified_content``) only if the
  contract's ``accept.unverified_tool_positives`` is true (a maintainer decision; pending);
* negative -- a response whose class is ``wrong``, by a mechanism and with a contrast the contract accepts.

**Approval.** The contract file names the frozen pair set (path and sha256) and the maintainer's approval; the
formal entry (`require`) refuses a contract that is not approved, a frozen set that is not that file, a turn that is
not ready, or weights that are not the full set's. The preparation round writes the contract as PROPOSED, with no
frozen set: the entry refuses it, which is the intended state.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

from stages.depth_margin_selection.common import REPO, DMSError, canonical, sha256_bytes, sha256_file

CONTRACT = REPO / "data/stages/stage-1/depth_margin_selection/data_contract.json"
SCHEMA = "aadistill.stage1.depth_margin_selection.data_contract/v1"
MECHANISMS = ("original_wrong", "answer_span", "tool_argument", "request_value", "evidence_value", "evidence_entity",
              "injection_continuation", "forced_call", "after_derived_positive", "terminal_edit")
CONTRASTS = ("process", "answer_after_reasoning", "terminal_answer", "answer_substitution", "tool_decision",
             "evidence_report", "unneeded_call", "independent_responses")


def full_set_weights(items: list[dict]) -> dict[str, float]:
    """item_id -> w_i on the full original set (the KL's domain-balanced aggregation)."""
    sub = collections.defaultdict(list)
    dom = collections.defaultdict(set)
    for it in items:
        sub[it["subtype"]].append(it["item_id"])
        dom[it["domain"]].add(it["subtype"])
    w = {}
    for d, subs in dom.items():
        for s in subs:
            for iid in sub[s]:
                w[iid] = 1.0 / len(dom) / len(subs) / len(sub[s])
    return w


def weights_sha256(w: dict[str, float]) -> str:
    return sha256_bytes(canonical({k: repr(v) for k, v in sorted(w.items())}).encode())


def positive_ready(row: dict, accept: dict) -> tuple[bool, str]:
    p = row["positive"]
    if p["status"] == "verified" and (p.get("verdict") or {}).get("class") == "correct":
        return True, p["source"]
    if p["status"] == "unverified_content":
        ok = accept.get("unverified_tool_positives") is True
        return ok, "unverified tool content accepted" if ok else "unverified tool content (contract decision pending)"
    return False, f"positive {p['source']} {p['status']}"


def negative_ready(row: dict, accept: dict) -> tuple[bool, str]:
    n = row["negative"]
    if n["status"] != "built":
        return False, f"negative {n['status']}"
    if (n.get("verdict") or {}).get("class") != "wrong":
        return False, "negative not shown wrong"
    if n.get("mechanism") not in (accept.get("mechanisms") or ()):
        return False, f"mechanism {n.get('mechanism')} not accepted"
    if n.get("contrast") not in (accept.get("contrasts") or ()):
        return False, f"contrast {n.get('contrast')} not accepted"
    return True, n["mechanism"]


def coverage(rows: dict[str, dict], items: list[dict], accept: dict) -> dict:
    """Per domain and mode: turns, ready turns, the weight they carry and the weight left unfilled; why not ready."""
    w = full_set_weights(items)
    by = collections.defaultdict(lambda: {"turns": 0, "ready": 0, "weight": 0.0, "ready_weight": 0.0})
    why = collections.Counter()
    for it in items:
        r = rows.get(it["item_id"])
        k = f"{it['domain']}|{it['mode']}"
        by[k]["turns"] += 1
        by[k]["weight"] += w[it["item_id"]]
        if r is None:
            why["no row"] += 1
            continue
        pok, pw = positive_ready(r, accept)
        nok, nw = negative_ready(r, accept)
        if pok and nok:
            by[k]["ready"] += 1
            by[k]["ready_weight"] += w[it["item_id"]]
        else:
            why[(pw if not pok else "") + (" / " if not pok and not nok else "") + (nw if not nok else "")] += 1
    tot = {"turns": sum(v["turns"] for v in by.values()), "ready": sum(v["ready"] for v in by.values()),
           "ready_weight": round(sum(v["ready_weight"] for v in by.values()), 6)}
    return {"by_domain_mode": {k: {**v, "weight": round(v["weight"], 6), "ready_weight": round(v["ready_weight"], 6)}
                               for k, v in sorted(by.items())},
            "total": {**tot, "unfilled_weight": round(1.0 - tot["ready_weight"], 6)}, "not_ready": dict(why)}


def load(path: Path = CONTRACT) -> dict:
    return json.loads(Path(path).read_text())


def problems(contract: dict, items: list[dict], frozen_path: Path | None) -> list[str]:
    """Why the formal selection may not read this pair set (empty only for an approved contract over its own frozen
    set in which every turn of the original task is ready, under the full set's weights)."""
    bad = []
    if contract.get("schema") != SCHEMA:
        bad.append("not a depth_margin_selection data contract")
    if contract.get("status") != "APPROVED" or not contract.get("approved_by"):
        bad.append(f"the data contract is {contract.get('status')!r}, not APPROVED by the maintainer")
    fz = contract.get("frozen") or {}
    if not fz.get("path") or not fz.get("sha256"):
        bad.append("the contract names no frozen pair set")
    elif frozen_path is None or not Path(frozen_path).is_file():
        bad.append(f"the frozen pair set {fz.get('path')} is not here")
    elif sha256_file(Path(frozen_path)) != fz["sha256"]:
        bad.append(f"{frozen_path} is not the frozen pair set the contract names ({fz['sha256'][:12]})")
    w = full_set_weights(items)
    if contract.get("weights_sha256") != weights_sha256(w):
        bad.append("the contract's weights are not the original full set's")
    if len(items) != int(contract.get("turns", -1)):
        bad.append(f"the original task has {len(items)} turns, the contract {contract.get('turns')}")
    if not bad:
        rows = {r["item_id"]: r for r in (json.loads(x) for x in Path(frozen_path).open())}
        cov = coverage(rows, items, contract.get("accept") or {})
        if cov["total"]["ready"] != len(items):
            bad.append(f"{len(items) - cov['total']['ready']} of {len(items)} turns are not ready "
                       f"(unfilled weight {cov['total']['unfilled_weight']}): {cov['not_ready']}")
        extra = set(rows) - {it["item_id"] for it in items}
        if extra:
            bad.append(f"the frozen set holds turns outside the original task: {sorted(extra)[:3]}")
    return bad


def require(items: list[dict], frozen_path: Path | None, path: Path = CONTRACT) -> dict:
    """The formal entry's gate (before any teacher is loaded)."""
    c = load(path)
    bad = problems(c, items, frozen_path)
    if bad:
        raise DMSError("the data contract refuses the formal selection: " + "; ".join(bad))
    return c


def proposed(items: list[dict]) -> dict:
    """The contract this round proposes (not approved; no frozen set yet)."""
    w = full_set_weights(items)
    return {"schema": SCHEMA, "status": "PROPOSED", "approved_by": None, "approved_utc": None,
            "turns": len(items), "weights_sha256": weights_sha256(w),
            "weights_rule": "the KL's aggregation on the FULL original set: 1/5 per domain, equal over its sub-types "
                            "(mode included), equal over each sub-type's turns; frozen, never renormalised",
            "frozen": None,
            "accept": {"unverified_tool_positives": None, "mechanisms": list(MECHANISMS), "contrasts": list(CONTRASTS),
                       "pending": "unverified_tool_positives (tool turns whose content neither a gold nor the recorded "
                                  "tool reading decides) and whether every mechanism and contrast stays accepted are "
                                  "the maintainer's decisions"},
            "rule": "every one of the original turns ready (positive and negative accepted); the formal entry refuses "
                    "anything else before loading the teacher",
            "authorizes": "nothing"}
