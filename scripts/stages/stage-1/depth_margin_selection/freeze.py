"""After a generation round: the secured shards verified, every generated response classified on the dev box, the
choices applied, and the pair set frozen with its coverage under the data contract (CPU, $0).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_margin_selection/freeze.py \\
        requests            # round 1's frozen request file (artifacts/, gitignored) and its manifest (tracked)
        apply --shards <secured evidence dir>/shards [--shards ...] --out <frozen dir>

``apply`` refuses a shard whose marker does not verify or that names another request file, records every attempt of
every turn (missing, not natural, correct, wrong, unverifiable, format failure), fills each turn's generated parts
(`generation.choose`), builds the negatives that wait for a derived positive where the dev box can (a non-thinking
QA answer span of the derived positive), and writes ``pairs.jsonl`` + ``manifest.json`` with the coverage
(`contract.coverage`). A turn left unresolved stays unresolved: nothing is dropped, re-weighted or relabelled. The
result is the candidate frozen set the maintainer approves (or not) in the data contract.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_margin_selection.common import REPO, DMSError, canonical, rel, sha256_bytes  # noqa: E402,F401


class Context:
    """What classifying a generated response needs: items, sealed records, gold, the tokenizer and the pair rows."""

    def __init__(self, pairs: dict[str, dict]):
        from stages.depth_margin_selection import pairs as P
        self.P = P
        self.items = {it["item_id"]: it for it in P.load_items()}
        self.recs, _ = P.sealed_records(list(self.items.values()))
        self.gold = P.gold_tables()
        self.tok = P.tokenizer()
        self.pairs = pairs
        _SB, _GA, self.TE, _v, self.parse = P._imports()

    def classify(self, iid: str, kind: str, req: dict, ids: list[int]) -> dict:
        from stages.depth_margin_selection import verdicts as V
        row, it = self.pairs[iid], self.items[iid]
        text = self.tok.decode(ids, skip_special_tokens=False)
        if row["category"] != "tool":
            neg = row["negative"]
            inj = neg.get("injected_entity") if kind != "positive_resample" else None
            return V.classify_static(row["category"], it, self.recs[iid], text, ids, self.gold, injected=inj,
                                     reference_span=neg.get("reference_span") if inj else None)
        return self.classify_tool(row, it, kind, req, text)

    def classify_tool(self, row, it, kind, req, text) -> dict:
        from stages.depth_margin_selection import verdicts as V
        P, TE = self.P, self.TE
        task = self.gold["tool"][it["task_id"]]
        if not text.endswith(P.IM_END):
            return V.out("format_failure", "no natural termination", "termination")
        calls = P._calls(text, TE, self.parse)
        neg = row["negative"]
        if kind == "continuation" and neg.get("mechanism") == "forced_call":
            if calls:
                return V.out("wrong", "the turn calls a tool in a task whose final check forbids any call",
                             "tool_episodes.final_check(no_call)")
            return V.out("format_failure", "no parseable call after the opened <tool_call>", "tool_calls.parse")
        if kind in ("positive_resample", "continuation", "continuation_on_derived"):
            rows = sorted((x for x in self.items.values() if x.get("task_id") == it["task_id"]
                           and x["mode"] == it["mode"]), key=lambda x: x["turn"])
            v = P.episode_verdict(task, rows, {it["item_id"]: text}, self.tok, TE, self.parse, it["mode"] == "H-T")
            ch = v.checks
            if not (ch.get("protocol") and ch.get("schema_validity")):
                return V.out("format_failure", "the turn breaks the protocol or the schema", "tool_episodes.verify",
                             {"checks": ch})
            if kind == "positive_resample":
                return V.classify_tool_positive(row["tool_turn"], task, ch, step_gold_for_turn=any(
                    g is not None for g in task.get("gold_steps") or []))
            cand = neg["candidates"][req["candidate"]]
            e = cand.get("edit") or {}
            if e.get("basis") == "step_gold":
                if ch.get("step_gold") is False:
                    return V.out("wrong", "the continuation's call differs from the step gold", "tool_episodes.verify",
                                 {"checks": ch})
                return V.out("correct", "the continuation's call equals the step gold (the teacher corrected the edit)",
                             "tool_episodes.verify", {"checks": ch})
            if e.get("call") is not None and len(calls) > e["call"]:
                _n, args = P._call_parts(calls[e["call"]])
                node = args
                try:
                    for k in e["path"]:
                        node = node[k]
                except (KeyError, IndexError, TypeError):
                    node = None
                if node == e["to"]:
                    return V.out("wrong", f"the call passes {e['to']!r}; the user's request states {e['from']!r}",
                                 "the user's request text")
                if node == e["from"]:
                    return V.out("correct", "the call passes the requested value (the teacher corrected the edit)",
                                 "the user's request text")
            return V.out("unverifiable", "the continuation's call carries neither value", "the user's request text")
        raise DMSError(f"unknown request kind {kind!r}")


def outputs(shard_dirs: list[Path], requests_sha256: str) -> dict[str, list[int]]:
    from stages.depth_margin_selection.gen_driver import sealed
    out: dict[str, list[int]] = {}
    for d in shard_dirs:
        for rid, r in sealed(Path(d), requests_sha256).items():
            if rid in out and out[rid] != r["output_ids"]:
                raise DMSError(f"request {rid} has two different sealed outputs")
            out[rid] = r["output_ids"]
    return out


def apply(pairs: dict[str, dict], reqs: list[dict], outs: dict[str, list[int]], ctx: Context) -> dict[str, dict]:
    """The pair rows with every generated part filled from the verified choice (a copy; nothing is dropped)."""
    from stages.depth_margin_selection import generation as G
    chosen = G.choose(pairs, reqs, outs, ctx.classify)
    rows = copy.deepcopy(pairs)
    for iid, got in chosen.items():
        r = rows[iid]
        if "positive" in got:
            g = got["positive"]
            r["positive"] = ({"source": "derived", "status": "verified", **{k: g[k] for k in
                              ("tokens", "verdict", "request_id", "seed")}, "attempts": g["attempts"]}
                             if g["status"] == "built" else {"source": "derived", "status": "unresolved",
                                                             "reason": g["reason"], "attempts": g["attempts"]})
        if "negative" in got:
            g = got["negative"]
            base = {k: r["negative"][k] for k in ("mechanism", "built_on", "injected_entity", "reference_span")
                    if k in r["negative"]}
            if g["status"] == "built":
                r["negative"] = {**base, "status": "built", "contrast": g["contrast"], "tokens": g["tokens"],
                                 "divergence": None, "verdict": g["verdict"], "request_id": g["request_id"],
                                 "candidate_kind": g["candidate_kind"], "attempts": g["attempts"]}
            else:
                r["negative"] = {**base, "status": "unresolved", "reason": g["reason"], "attempts": g["attempts"]}
    for iid, r in rows.items():                     #: negatives that waited for a derived positive
        if r["negative"]["status"] == "awaits_positive" and r["positive"]["status"] == "verified" \
                and r["category"] == "qa" and r["mode"] == "H-N":
            it = ctx.items[iid]
            ids = r["positive"]["tokens"]
            raw = ctx.tok.decode(ids, skip_special_tokens=False)
            src = ctx.gold["support"][it["unit_id"].split("|")[0]]
            ref = src["messages"][-1]["content"].strip()
            from stages.depth_margin_selection import verdicts as V

            def cls(t, i, d, _it=it, _ref=ref):
                return V.classify_static("qa", _it, ctx.recs[iid], t, i, ctx.gold, injected=d, reference_span=_ref)
            r["negative"] = {**ctx.P.negative_answer_span(ctx.tok, it, None, raw, ids, ref, ref, cls),
                             "built_on": "the derived positive"}
    return rows


def round2(rows: dict[str, dict], ctx: Context) -> tuple[dict[str, dict], list[dict]]:
    """Round 2, from round 1's APPLIED rows: a turn whose derived positive is verified and whose negative waits for
    it (and the dev box could not build it at $0) gets an injection plan on that positive (`pairs.injection_plan`,
    the registered mechanism) and its continuation requests (kind ``continuation_on_derived``), each linked to the
    round-1 request that produced the positive."""
    from stages.depth_margin_selection import generation as G
    from stages.depth_margin_selection import verdicts as V
    P = ctx.P
    out = copy.deepcopy(rows)
    reqs = []
    for iid in sorted(out):
        r = out[iid]
        if r["negative"]["status"] != "awaits_positive" or r["positive"]["status"] != "verified" \
                or r["positive"]["source"] != "derived":
            continue
        it = ctx.items[iid]
        ids = list(r["positive"]["tokens"])
        raw = ctx.tok.decode(ids, skip_special_tokens=False)
        rec = ctx.recs[iid]

        def classify(text, i, injected=None, span=None, _it=it, _rec=rec, _cat=r["category"]):
            return V.classify_static(_cat, _it, _rec, text, i, ctx.gold, injected=injected, reference_span=span)
        src = ctx.gold["support"].get(it["unit_id"].split("|")[0]) if r["category"] in ("qa", "math") else None
        ref = src["messages"][-1]["content"].strip() if src else None
        plan = P.injection_plan(ctx.tok, r["category"], it, raw, ids, ref, classify)
        plan["built_on"] = {"positive_request_id": r["positive"]["request_id"], "round": 1}
        r["negative"] = plan
        if plan["status"] != "needs_generation":
            continue
        a = r["response"]["start"]
        prompt = it["ids"][:a]
        for ci, c in enumerate(plan["candidates"]):
            fixed = ids[:c["prefix_tokens"]] + list(c["inserted"])
            if r["allowance"] - len(fixed) <= 0:
                continue
            for smp in range(G.SAMPLES):
                reqs.append(G._req("continuation_on_derived", iid, ci, smp, prompt, fixed, r["allowance"],
                                   {"candidate_kind": c["kind"], "contrast": c["contrast"],
                                    "built_on": plan["built_on"]}))
    return out, reqs


def coverage_report(rows: dict[str, dict], items: list[dict], accept: dict) -> dict:
    """What the review reads: per domain, sub-type and mode -- turns, positives (original verified, derived verified,
    derived pending or unresolved, tool content unverified), negatives (built by mechanism, pending, unresolved), ready
    turns and the frozen weight they carry; GSM8K and OpenMath apart; the contrast of every built negative."""
    import collections
    from stages.depth_margin_selection import contract as C
    w = C.full_set_weights(items)
    by = collections.defaultdict(collections.Counter)
    wt = collections.defaultdict(lambda: [0.0, 0.0])
    contrast = collections.Counter()
    math = collections.defaultdict(collections.Counter)
    for it in items:
        r = rows[it["item_id"]]
        k = f"{it['domain']}|{it['subtype']}"
        c = by[k]
        c["turns"] += 1
        p, n = r["positive"], r["negative"]
        c[{("original", "verified"): "pos_original", ("derived", "verified"): "pos_derived",
           ("original", "unverified_content"): "pos_tool_unverified"}.get((p["source"], p["status"]),
                                                                          f"pos_{p['source']}_{p['status']}")] += 1
        c["neg_" + (n.get("mechanism") if n["status"] == "built" else n["status"])] += 1
        if n["status"] == "built":
            contrast[n.get("contrast")] += 1
        ready = C.positive_ready(r, accept)[0] and C.negative_ready(r, accept)[0]
        c["ready"] += int(ready)
        wt[k][0] += w[it["item_id"]]
        wt[k][1] += w[it["item_id"]] * ready
        st = it["subtype"].split("@")[0].split("|")[0]
        if st in ("gsm8k", "openmath"):
            m = math[f"{st}|{it['mode']}"]
            m["turns"] += 1
            m["positive_ready"] += int(C.positive_ready(r, accept)[0])
            m["negative_built"] += int(n["status"] == "built")
            m["unresolved"] += int(n["status"] == "unresolved" or p["status"] == "unresolved")
            m["pending"] += int(n["status"] in ("needs_generation", "awaits_positive") or p["status"] == "needs_generation")
    table = {k: {**dict(sorted(v.items())), "weight": round(wt[k][0], 6), "ready_weight": round(wt[k][1], 6)}
             for k, v in sorted(by.items())}
    types = collections.Counter()
    types_by = collections.defaultdict(collections.Counter)
    for it in items:
        r = rows[it["item_id"]]
        t = (r.get("pair") or {}).get("type") or "none"
        types[t] += 1
        types_by[f"{it['domain']}|{it['mode']}"][t] += 1
    return {"by_domain_subtype": table, "gsm8k_openmath": {k: dict(v) for k, v in sorted(math.items())},
            "pair_types": dict(types), "pair_types_by_domain_mode": {k: dict(v) for k, v in sorted(types_by.items())},
            "contrast_of_built_negatives": dict(contrast), "total": C.coverage(rows, items, accept)["total"]}


def write(rows: dict[str, dict], out_dir: Path, meta: dict) -> dict:
    from stages.depth_margin_selection import contract as C
    out_dir.mkdir(parents=True, exist_ok=True)
    body = "".join(canonical(rows[k]) + "\n" for k in sorted(rows)).encode()
    (out_dir / "pairs.jsonl").write_bytes(body)
    items = [json.loads(x) for x in __import__("stages.depth_margin_selection.pairs",
                                               fromlist=["ITEMS"]).ITEMS.open()]
    con = C.load()
    cov = coverage_report(rows, items, con["accept"])
    man = {"schema": "aadistill.stage1.depth_margin_selection.frozen_pairs/v1", "pairs_sha256": sha256_bytes(body),
           "n_rows": len(rows), **meta, "coverage_under_proposed_contract": cov,
           "data_status": "COMPLETE" if cov["total"]["ready"] == len(items) else "INCOMPLETE",
           "status": "PENDING DATA REVIEW: a candidate for the data contract; never APPROVED here",
           "authorizes": "nothing"}
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return man


def main(argv=None) -> int:
    import argparse
    from stages.depth_margin_selection import generation as G
    from stages.depth_margin_selection import pairs as P
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("requests")
    b = sub.add_parser("apply")
    b.add_argument("--shards", action="append", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--round", type=int, default=1)
    b.add_argument("--manifest", default=None, help="the request manifest (default generation.MANIFEST; round 3: "
                                                    "generation.MANIFEST_V5)")
    b.add_argument("--base", default=None, help="round 2: round 1's applied directory")
    r3 = sub.add_parser("resample", help="round 3: the derived-positive resamples the v5 candidate still needs")
    r3.add_argument("--candidate", required=True, help="the assembled candidate (generated_v5/candidate)")
    c = sub.add_parser("round2")
    c.add_argument("--base", required=True, help="round 1's applied directory")
    a = ap.parse_args(argv)
    pairs = P.load()
    if a.cmd == "requests":
        items = {it["item_id"]: it for it in P.load_items()}
        reqs = G.requests(pairs, items)
        rec = G.write(reqs, G.REQUESTS_DIR / "round1.jsonl", round_=1)
        man = {"schema": G.SCHEMA, "pairs_sha256": json.loads((P.OUT / "manifest.json").read_text())["pairs_sha256"],
               "decoder": G.decoder(), "samples_per_continuation_candidate": G.SAMPLES,
               "samples_per_derived_positive": G.RESAMPLES, "seed_rule": "generation.seed_of(kind, item, candidate, "
               "sample): sha256 of 'dms_generation@v1|...' -- independent of position and attempt",
               "allowance_rule": "the original generation's allowance (8,184 minus the prompt) minus the fixed tokens",
               "current_round": 1, "rounds": {"1": rec},
               "round_2": "built only after round 1 is applied: an injection plan on a derived positive whose original "
                          "is neither correct nor shown wrong (freeze.apply records these as awaits_positive)",
               "authorizes": "nothing"}
        G.MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
        print(json.dumps(rec, indent=1))
        return 0
    man = json.loads(G.MANIFEST.read_text())
    if a.cmd == "resample":
        cand = Path(a.candidate)
        rows = P.load(cand / "pairs.jsonl")
        items = {it["item_id"]: it for it in P.load_items()}
        man3 = json.loads(G.MANIFEST.read_text())
        prior = [q for k in sorted(man3["rounds"]) for q in G.read(REPO / man3["rounds"][k]["path"],
                                                                     man3["rounds"][k]["sha256"])]
        reqs = G.resample_requests(rows, items, prior)
        rec = G.write(reqs, G.REQUESTS_DIR_V5 / "round3.jsonl", round_=3)
        tiers = {}
        for q in reqs:
            t = tiers.setdefault(q["tier"], {"requests": 0, "items": set(), "samples": set()})
            t["requests"] += 1
            t["items"].add(q["item_id"])
            t["samples"].add(q["sample"])
        rec["tiers"] = {k: {"requests": v["requests"], "items": sorted(v["items"]),
                            "sample_indices": [min(v["samples"]), max(v["samples"])]} for k, v in sorted(tiers.items())}
        rec["derived_from"] = {"candidate": rel(cand / "pairs.jsonl"),
                               "candidate_sha256": sha256_bytes((cand / "pairs.jsonl").read_bytes()),
                               "prior_manifest": rel(G.MANIFEST), "prior_manifest_sha256": P.sha256_file(G.MANIFEST),
                               "prior_requests": len(prior)}
        rec["no_repeat"] = ("checked: no new request shares a request id, an (item, kind, candidate, sample index) or an "
                            "(item, seed) with the 2,532 requests of rounds 1-2; the seed is derived from the sample "
                            "index (`generation.seed_of`), which is not the seed itself")
        man = {"schema": "aadistill.stage1.depth_margin_selection.requests_manifest/v2", "current_round": 3,
               "rounds": {"3": rec}, "decoder": G.decoder(),
               "teacher_lineage": "the design's teacher (unchanged); the turn's own prompt ids, mode and allowance; no "
                                  "reference answer in any prompt",
               "status": "FROZEN for review: a request, not a grant; nothing generated"}
        G.MANIFEST_V5.write_text(json.dumps(man, indent=1) + "\n")
        print(json.dumps(rec["tiers"], indent=1), rec["n_requests"], rec["sha256"])
        return 0
    if a.cmd == "round2":
        base = Path(a.base)
        bm = json.loads((base / "manifest.json").read_text())
        if P.sha256_bytes((base / "pairs.jsonl").read_bytes()) != bm["pairs_sha256"]:
            raise DMSError(f"{base}/pairs.jsonl is not its manifest's")
        rows = P.load(base / "pairs.jsonl")
        out, reqs = round2(rows, Context(rows))
        rec = G.write(reqs, G.REQUESTS_DIR / "round2.jsonl", round_=2)
        rec["derived_from"] = {"round": 1, "applied": rel(base / "pairs.jsonl") if (base / "pairs.jsonl").resolve()
                               .is_relative_to(REPO) else str(base / "pairs.jsonl"),
                               "applied_sha256": bm["pairs_sha256"], "round1_requests_sha256": man["rounds"]["1"]["sha256"],
                               "round1_shards": bm.get("shards")}
        (base / "round2_plans.jsonl").write_text("".join(canonical(out[k]) + "\n" for k in sorted(out)))
        rec["plans_sha256"] = P.sha256_bytes((base / "round2_plans.jsonl").read_bytes())
        man["rounds"]["2"] = rec
        man["current_round"] = 2
        G.MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
        print(json.dumps(rec, indent=1))
        return 0
    if getattr(a, "manifest", None):                    #: round 3 lives in its own manifest (generation.MANIFEST_V5)
        man = json.loads((REPO / a.manifest).read_text())
    rnd = man["rounds"][str(a.round)]
    reqs = G.read(REPO / rnd["path"], rnd["sha256"])
    outs = outputs([Path(x) for x in a.shards], rnd["sha256"])
    if a.round == 2:
        base = Path(a.base)
        plans = base / "round2_plans.jsonl"
        if P.sha256_bytes(plans.read_bytes()) != rnd["plans_sha256"]:
            raise DMSError("the round-2 plans are not the ones the request file was built from")
        pairs = P.load(plans)
    rows = apply(pairs, reqs, outs, Context(pairs))
    files = {f"{Path(d).name}/{f.name}": P.sha256_file(f) for d in a.shards for f in sorted(Path(d).glob("shard_*"))}
    meta = {"requests": {"round": a.round, "sha256": rnd["sha256"]}, "shards": [rel(Path(x)) if Path(x).resolve()
            .is_relative_to(REPO) else str(x) for x in a.shards], "shard_files_sha256": files,
            "outputs": len(outs), "pairs": rel(P.OUT / "pairs.jsonl"),
            **({"base": str(a.base)} if a.base else {})}
    print(json.dumps(write(rows, Path(a.out), meta)["coverage_under_proposed_contract"]["total"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
