"""The candidate pair set (v5), assembled from what already exists (CPU, $0; no generation).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_margin_selection/assemble.py

Inputs, all existing and verified by sha256: ``pairs_v6`` (every original response re-classified by dms_verify@v6,
the deterministic negatives rebuilt -- the QA answer spans with same-type counterfactual values), ``pairs_v3``
(the injection plans round 1's continuations were generated from), the round-1 and round-2 request files and their
sealed shards (the repository copies under ``generated_v3``), and the reading of derived QA answers
(``generated_v5/derived_readings.json``, each bound to its item and response). For each of the 558 turns, in order:

1. **positive** -- the original when dms_verify calls it correct; else the first round-1 resample (seed order)
   it calls correct (a derived QA answer may be decided by its own recorded reading, bound to item and sha256);
2. **negative** -- the deterministic negative when it is built (an original wrong response only against a derived
   positive); else, when the positive is the one a generated plan was built on, the first generated continuation
   (plan order, then seed) it calls wrong; else the deterministic TERMINAL EDIT of the verified positive
   (`pairs.terminal_edit`: an edited derived response, contrast ``terminal_answer``; a thinking tool call turn's is
   its final call's argument, built by `pairs` as the plan's ``terminal_fallback``);
3. where every automatic route leaves a verified positive without a negative, the per-item reading
   (`pairs.NEGATIVE_READING`), applied to the response it names and refused if the verifier reads it correct;
4. what remains is recorded with its reason. Nothing is regenerated, dropped or re-weighted, and no output is chosen
   by a later score.

Written: ``generated_v5/candidate/{pairs.jsonl, manifest.json, changes.json}`` -- ``changes.json`` lists every turn
whose original class, positive or negative differs from the previous candidate (``generated_v4/candidate``), with why.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_margin_selection.common import REPO, DMSError, canonical, rel, sha256_bytes, sha256_file  # noqa: E402

DATA = REPO / "data/stages/stage-1/depth_margin_selection"
V3_PAIRS = DATA / "pairs_v3/pairs.jsonl"
V3_MANIFEST = DATA / "pairs_v3/requests_manifest.json"
R1_SHARDS = DATA / "generated_v3/round1/shards"
R2_SHARDS = DATA / "generated_v3/round2/shards"
R2_PLANS = DATA / "generated_v3/round1/round2_plans.jsonl"
OUT = DATA / "generated_v7/candidate"
READINGS = DATA / "generated_v6/derived_readings.json"
#: the previous round's candidate, the baseline of `changes.json`
PREV_CANDIDATE = DATA / "generated_v6/candidate/pairs.jsonl"
#: round 3 (dms_resample): the repository copy of its sealed shards; requests and identity in `generation.MANIFEST_V5`
R3_SHARDS = DATA / "generated_v6/round3/shards"
#: a QA or tool derived positive is accepted only by its reading: no gold decides a tool answer, and whole words are
#: not answering (an answer may conclude another value, or decline)
READ_POSITIVES = ("qa", "tool")


def _requests(man: dict, rnd: str) -> list[dict]:
    from stages.depth_margin_selection import generation as G
    r = man["rounds"][rnd]
    return G.read(REPO / r["path"], r["sha256"])


def _outs(shards: Path, sha: str) -> dict[str, list[int]]:
    from stages.depth_margin_selection.gen_driver import sealed
    return {k: v["output_ids"] for k, v in sealed(shards, sha).items()}


def where(p: Path) -> str:
    """A path as the records write it: repository-relative, or absolute when outside the repository (a test's)."""
    p = Path(p)
    return rel(p) if p.resolve().is_relative_to(REPO) else str(p)


class Readings:
    """Recorded readings of derived (generated) QA answers, keyed by (item_id, response sha256): a reading decides only
    a response of the item it was read for -- the same text under another item is never covered, and an identical
    repeat output of the same item shares it. At load, when ``requests`` and ``outputs`` are given, every record is
    checked against the generation it reads: its request exists, belongs to its item, and that request's sealed output
    has its sha256; two readings of one (item, response) must agree."""

    def __init__(self, path: Path | None = None, *, requests: dict | None = None, outputs: dict | None = None):
        path = Path(path or READINGS)
        from stages.depth_margin_selection.verdicts import response_sha256
        doc = json.loads(Path(path).read_text()) if Path(path).is_file() else {"records": []}
        self.by: dict[tuple[str, str], dict] = {}
        for r in doc["records"]:
            if requests is not None:
                q = requests.get(r["request_id"])
                if q is None or q["item_id"] != r["item_id"]:
                    raise DMSError(f"reading of {r['item_id']}: request {r['request_id']} is not that item's")
                if r["request_id"] not in outputs:
                    continue                     #: its output is not sealed here: the reading applies to nothing
                if response_sha256(outputs[r["request_id"]]) != r["response_sha256"]:
                    raise DMSError(f"reading of {r['item_id']}: the sealed output of {r['request_id']} is not the "
                                   "response it read")
            key = (r["item_id"], r["response_sha256"])
            if key in self.by and self.by[key]["verdict"] != r["verdict"]:
                raise DMSError(f"two readings of one response of {r['item_id']} disagree")
            self.by[key] = r

    def get(self, item_id: str, ids) -> dict | None:
        from stages.depth_margin_selection.verdicts import response_sha256
        return self.by.get((item_id, response_sha256(ids)))


def round3() -> tuple[list[dict], dict[str, list[int]], str | None]:
    """Round 3's frozen requests and whatever of them is sealed in the repository copy (`R3_SHARDS`); an unsealed
    request is recorded as missing by `generation.choose`, never generated here."""
    from stages.depth_margin_selection import generation as G
    if not G.MANIFEST_V5.is_file():
        return [], {}, None
    man = json.loads(G.MANIFEST_V5.read_text())
    rnd = man["rounds"][str(man["current_round"])]
    reqs = G.read(REPO / rnd["path"], rnd["sha256"])
    outs = _outs(R3_SHARDS, rnd["sha256"]) if R3_SHARDS.is_dir() else {}
    if set(outs) - {q["request_id"] for q in reqs}:
        raise DMSError("round 3's shards hold outputs of requests it does not have")
    return reqs, outs, rnd["sha256"]


def assemble() -> tuple[dict[str, dict], dict]:
    from stages.depth_margin_selection import freeze as F
    from stages.depth_margin_selection import generation as G
    from stages.depth_margin_selection import pairs as P
    from stages.depth_margin_selection import preference as PR
    from stages.depth_margin_selection import verdicts as V
    from stages.depth_margin_selection.verdicts import response_sha256
    v4 = P.load()
    v3 = P.load(V3_PAIRS)
    man = json.loads(V3_MANIFEST.read_text())
    req1, req2 = _requests(man, "1"), _requests(man, "2")
    out1 = _outs(R1_SHARDS, man["rounds"]["1"]["sha256"])
    out2 = _outs(R2_SHARDS, man["rounds"]["2"]["sha256"])
    if len(out1) != len(req1) or len(out2) != len(req2):
        raise DMSError("a round's sealed outputs do not cover its requests")
    plans2 = P.load(R2_PLANS)
    req3, out3, sha3 = round3()
    ctx3 = F.Context(v3)                      #: the generated continuations are read against the plans that made them
    readings = Readings(READINGS, requests={r["request_id"]: r for r in req1 + req3}, outputs={**out1, **out3})
    negreads = P.negative_readings()
    prefs = PR.readings()
    outs_all = {**out1, **out3}

    def source_ids(it, r, spec):
        return list(it["ids"][r["response"]["start"]:]) if spec == "original" else list(outs_all[spec])

    def absolute(iid, it, r, ids):
        """(absolute class, decisive) of one response of the turn: its verifier (fluid, math, code), a recorded
        reading (the original's, or a derived response's by item and sha256), else the automatic rule, which for QA
        and tool cannot decide (only a reading can)."""
        cat = r["category"]
        if list(ids) == list(it["ids"][r["response"]["start"]:]):
            return r["original"]["class"], True
        rd = readings.get(iid, ids)
        if rd is not None:
            return rd["verdict"], True
        if cat == "tool":
            return None, False
        text = tok.decode(ids, skip_special_tokens=False)
        v = V.classify_static(cat, it, ctx3.recs[iid], text, ids, ctx3.gold)
        return v["class"], cat in ("fluid", "math", "code")
    tok, items = ctx3.tok, ctx3.items

    def classify_positive(iid, kind, r, ids):
        rd = readings.get(iid, ids)
        if rd is not None:
            return V.out(rd["verdict"], f"recorded reading: {rd['rationale']}", f"recorded reading ({READINGS.name})")
        auto = ctx3.classify(iid, kind, r, ids)
        if v4[iid]["category"] in READ_POSITIVES and auto["class"] in ("correct", "unverifiable"):
            return V.out("unverifiable", f"awaits its reading (a {v4[iid]['category']} derived positive is accepted "
                                         f"only by a recorded reading); automatic: {auto['class']}: {auto['evidence']}",
                         auto["verifier"], {"automatic": auto})
        return auto

    evidence: dict[str, str] = {}             #: request_id -> why v4 classifies that output as it does

    def remember(fn):
        def f(iid, kind, r, ids):
            v = fn(iid, kind, r, ids)
            evidence[r["request_id"]] = v.get("evidence")
            return v
        return f
    #: rounds 1 and 3 together, in sample order (round 1's indices 0-15, round 3's tier-A 0-15 or tier-B 16-47)
    pos_choice = G.choose(v4, [r for r in req1 if r["kind"] == "positive_resample"] + req3, {**out1, **out3},
                          remember(classify_positive))
    neg_choice = G.choose(v3, [r for r in req1 if r["kind"] == "continuation"], out1, remember(ctx3.classify))
    ctx2 = F.Context(plans2)
    neg2_choice = G.choose(plans2, req2, out2, remember(ctx2.classify))
    rows: dict[str, dict] = {}
    for iid in sorted(v4):
        r = copy.deepcopy(v4[iid])
        it = items[iid]
        # 1. the positive
        if r["original"]["class"] != "correct" and r["positive"]["source"] == "derived":
            g = (pos_choice.get(iid) or {}).get("positive")
            r["positive"] = ({"source": "derived", "status": "verified", **{k: g[k] for k in
                              ("tokens", "verdict", "request_id", "seed")}, "attempts": g["attempts"]}
                             if g and g["status"] == "built" else
                             {"source": "derived", "status": "unresolved",
                              "reason": (g or {}).get("reason", "no resample of this turn was generated"),
                              "attempts": (g or {}).get("attempts", [])})
        pos_ok = r["positive"]["status"] == "verified"
        # 2. the negative
        n = r["negative"]
        if n["status"] == "built" and n.get("mechanism") == "original_wrong" and not pos_ok:
            pass                                       #: kept: built, but no positive to pair with
        elif n["status"] != "built":
            plan3 = v3[iid]["negative"]
            same_positive = r["positive"]["source"] == "original" and v3[iid]["positive"]["source"] == "original"
            got = (neg_choice.get(iid) or {}).get("negative") if (plan3["status"] == "needs_generation"
                                                                   and same_positive) else None
            mech = plan3.get("mechanism") or "injection_continuation"   #: the plan's own (forced_call stays so)
            if iid in neg2_choice and r["positive"].get("request_id") == \
                    (plans2[iid]["negative"].get("built_on") or {}).get("positive_request_id"):
                got = neg2_choice[iid].get("negative")
                mech = plans2[iid]["negative"].get("mechanism") or "injection_continuation"
            if got and got["status"] == "built":
                r["negative"] = {"mechanism": mech, "status": "built", "contrast": got["contrast"],
                                 "tokens": got["tokens"], "divergence": None, "verdict": got["verdict"],
                                 "request_id": got["request_id"], "candidate_kind": got["candidate_kind"],
                                 "attempts": got["attempts"],
                                 **({"built_on": plans2[iid]["negative"]["built_on"]} if iid in neg2_choice else {})}
            elif pos_ok and r["category"] in ("fluid", "math", "code", "qa"):
                ids = (list(r["positive"]["tokens"]) if r["positive"]["source"] == "derived"
                       else list(it["ids"][r["response"]["start"]:]))
                raw = tok.decode(ids, skip_special_tokens=False)
                src_ = ctx3.gold["support"].get(it["unit_id"].split("|")[0]) if r["category"] in ("qa", "math") else None
                ref = src_["messages"][-1]["content"].strip() if src_ else None
                reading = json.loads(P.READING.read_text())["records"].get(iid) or {}
                span = reading.get("response_span") if reading.get("verdict") == "correct" else None
                rec = ctx3.recs[iid]

                def cls(text, i, injected=None, sp=None, _it=it, _rec=rec, _cat=r["category"]):
                    return V.classify_static(_cat, _it, _rec, text, i, ctx3.gold, injected=injected,
                                             reference_span=sp)
                te = P.terminal_edit(tok, r["category"], it, raw, ids, span or ref, cls,
                                     source="derived positive" if r["positive"]["source"] == "derived"
                                     else "original response")
                prior = got or (n if n["status"] != "needs_generation" else None)
                r["negative"] = te if te["status"] == "built" else {
                    **te, "status": "unresolved",
                    "reason": (f"{(prior or {}).get('reason')}; " if prior and prior.get("reason") else "")
                    + te["reason"], **({"attempts": got["attempts"]} if got else {})}
            elif pos_ok and n.get("terminal_fallback"):
                #: a thinking call turn: its final call's argument edited (`pairs` built it); the continuation route
                #: is kept in the record as tried or never generated
                r["negative"] = {**n["terminal_fallback"], "continuation": {
                    "status": (got or {}).get("status", "not generated"), "reason": (got or {}).get("reason"),
                    **({"attempts": got["attempts"]} if got else {})}}
            elif got:
                r["negative"] = {**n, "status": "unresolved", "reason": got.get("reason"), "attempts": got["attempts"]}
        # 3. a per-item reading, where every automatic route left a verified positive without a negative
        if pos_ok and r["negative"]["status"] != "built" and iid in negreads:
            ids = (list(r["positive"]["tokens"]) if r["positive"]["source"] == "derived"
                   else list(it["ids"][r["response"]["start"]:]))
            raw = tok.decode(ids, skip_special_tokens=False)
            nr = negreads[iid]
            if r["category"] == "qa":
                reading = json.loads(P.READING.read_text())["records"].get(iid) or {}
                span = reading.get("response_span") if reading.get("verdict") == "correct" else None

                def auto(text, i, injected, _it=it, _rec=ctx3.recs[iid], _sp=span):
                    return V.classify_static("qa", _it, _rec, text, i, ctx3.gold, injected=injected,
                                             reference_span=_sp)
                built = P.reading_negative(tok, it, raw, ids, nr, auto=auto)
            else:
                n_calls = len(P._calls(raw, ctx3.TE, ctx3.parse))

                def calls(new_raw, _n=n_calls):
                    return len(P._calls(new_raw, ctx3.TE, ctx3.parse)) == _n
                built = P.reading_negative(tok, it, raw, ids, nr, calls=calls if nr.get("where") == "call" else None)
            r["negative"] = {**built, "automatic_route": {"status": r["negative"]["status"],
                                                          "reason": r["negative"].get("reason")}}
        # 4. the pair block (dms_pref@v1): a correct pair by its absolute verdicts; else a preference reading
        correct_pair = (r["positive"]["status"] == "verified" and (r["positive"].get("verdict") or {}).get("class")
                        == "correct" and r["negative"]["status"] == "built"
                        and (r["negative"].get("verdict") or {}).get("class") == "wrong")
        if correct_pair:
            if iid in prefs:
                raise DMSError(f"{iid}: a preference reading for a turn that has a correct pair")
            r["pair"] = PR.descriptor(r)
        elif iid in prefs and prefs[iid]["relation"] == "strict":
            r.update(PR.build(tok, it, r, prefs[iid], lambda spec, _it=it, _r=r: source_ids(_it, _r, spec),
                              lambda ids, _iid=iid, _it=it, _r=r: absolute(_iid, _it, _r, ids)))
        elif iid in prefs:
            r["pair"] = {"rule_version": PR.PREF_VERSION, "relation": prefs[iid]["relation"],
                         "reason": prefs[iid]["evidence"], "type": None}
        rows[iid] = r
    return rows, {"identity": identity(rows, items), "inputs": {
        "pairs": {"path": rel(P.OUT / "pairs.jsonl"), "sha256": sha256_file(P.OUT / "pairs.jsonl")},
        "pairs_v3_plans": {"path": rel(V3_PAIRS), "sha256": sha256_file(V3_PAIRS)},
        "round1": {"requests_sha256": man["rounds"]["1"]["sha256"], "shards": rel(R1_SHARDS), "outputs": len(out1)},
        "round2": {"requests_sha256": man["rounds"]["2"]["sha256"], "shards": rel(R2_SHARDS), "outputs": len(out2),
                   "plans": {"path": rel(R2_PLANS), "sha256": sha256_file(R2_PLANS)}},
        "round3": {"requests_sha256": sha3, "manifest": rel(G.MANIFEST_V5), "shards": where(R3_SHARDS),
                   "outputs": len(out3), "requests": len(req3)} if sha3 else None,
        "derived_readings": {"path": where(READINGS), "sha256": sha256_file(READINGS)} if READINGS.is_file() else None,
        "negative_readings": ({"path": rel(P.NEGATIVE_READING), "sha256": sha256_file(P.NEGATIVE_READING)}
                              if P.NEGATIVE_READING.is_file() else None),
        "preference_readings": ({"path": where(PR.READING), "sha256": sha256_file(PR.READING), "rule": PR.PREF_VERSION}
                                if PR.READING.is_file() else None)},
        "generated_anything": False, "_evidence": evidence}


def identity(rows: dict[str, dict], items: dict[str, dict]) -> dict:
    """What this round may not change, re-checked on the assembled rows: the original task (its file, all 558 turns,
    none added), the full set's frozen weights, every original response as its item's own ids, the original seed."""
    from stages.depth_margin_selection import contract as C
    from stages.depth_margin_selection import pairs as P
    from stages.depth_margin_selection.verdicts import response_sha256
    if set(rows) != set(items):
        raise DMSError("the assembled rows are not the original turns")
    bad = [iid for iid, r in rows.items() if r["response"]["start"] != items[iid]["tags"]["assistant"][0] + 1
           or r["response"]["n_tokens"] != len(items[iid]["ids"]) - r["response"]["start"]
           or r["response"]["sha256"] != response_sha256(items[iid]["ids"][r["response"]["start"]:])]
    if bad:
        raise DMSError(f"original responses differ from their items: {bad[:3]}")
    w = C.full_set_weights(list(items.values()))
    if C.weights_sha256(w) != C.load()["weights_sha256"]:
        raise DMSError("the full set's weights are not the contract's")
    return {"items": {"path": rel(P.ITEMS), "sha256": sha256_file(P.ITEMS)}, "turns": len(rows),
            "weights_sha256": C.weights_sha256(w), "weights_are_the_contracts": True,
            "original_responses": "each row's response is its item's own ids from the assistant start (start, length "
                                  "and sha256 checked for all 558): no original response is changed",
            "domains": sorted({it["domain"] for it in items.values()})}


def _sig(r: dict) -> dict:
    p, n = r["positive"], r["negative"]
    return {"original": r["original"]["class"], "positive": f"{p['source']}:{p['status']}",
            "negative": f"{n.get('mechanism')}:{n['status']}" if n["status"] == "built" else n["status"],
            "negative_tokens_sha256": sha256_bytes(json.dumps(n.get("tokens") or []).encode())}


def changes(rows: dict[str, dict], old: dict[str, dict]) -> list[dict]:
    out = []
    for iid in sorted(rows):
        a, b = _sig(old[iid]), _sig(rows[iid])
        if a != b:
            diff = {k: [a[k], b[k]] for k in a if a[k] != b[k]}
            why = []
            if "original" in diff:
                why.append(rows[iid]["original"]["evidence"])
            if "negative" in diff or "negative_tokens_sha256" in diff:
                n = rows[iid]["negative"]
                why.append(n.get("reason") or (n.get("verdict") or {}).get("evidence") or n.get("mechanism"))
            if "positive" in diff:
                why.append(rows[iid]["positive"].get("reason") or (rows[iid]["positive"].get("verdict") or {})
                           .get("evidence"))
            out.append({"item_id": iid, "changed": diff, "why": [w for w in why if w]})
    return out


def _attempts(rows: dict[str, dict]) -> dict[tuple[str, str], tuple[str, str]]:
    """(side, request_id) -> (item_id, outcome) of every generated output a row records."""
    out = {}
    for iid, r in rows.items():
        for side in ("positive", "negative"):
            for a in (r[side].get("attempts") or []) + ((r[side].get("continuation") or {}).get("attempts") or []):
                out[(side, a["request_id"])] = (iid, a["outcome"])
    return out


def output_changes(rows: dict[str, dict], old: dict[str, dict], evidence: dict[str, str]) -> list[dict]:
    """Every existing generated output whose v4 class differs from v3's, with v4's evidence (nothing regenerated)."""
    a, b = _attempts(old), _attempts(rows)
    return [{"side": side, "request_id": rid, "item_id": b[(side, rid)][0], "v3": a[(side, rid)][1],
             "v4": b[(side, rid)][1], "why": evidence.get(rid)}
            for side, rid in sorted(set(a) & set(b)) if a[(side, rid)][1] != b[(side, rid)][1]]


def main(argv=None) -> int:
    from stages.depth_margin_selection import freeze as F
    from stages.depth_margin_selection import pairs as P
    from stages.depth_margin_selection import verdicts as V
    rows, meta = assemble()
    evidence = meta.pop("_evidence")
    old = P.load(PREV_CANDIDATE)
    ch = changes(rows, old)
    oc = output_changes(rows, old, evidence)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "changes.json").write_text(json.dumps({"schema": "aadistill.stage1.depth_margin_selection.changes/v2",
                                                  "from": {"path": rel(PREV_CANDIDATE),
                                                           "sha256": sha256_file(PREV_CANDIDATE)},
                                                  "n_changed": len(ch), "changes": ch,
                                                  "n_outputs_reclassified": len(oc), "outputs_reclassified": oc},
                                                 indent=1, ensure_ascii=False) + "\n")
    man = F.write(rows, OUT, {**meta, "assembled_by": rel(Path(__file__)), "changes": where(OUT / "changes.json"),
                              "verification": V.VERSION, "pairs": rel(P.OUT / "pairs.jsonl")})
    print(json.dumps(man["coverage_under_proposed_contract"]["total"], indent=1), len(ch), "changed turns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
