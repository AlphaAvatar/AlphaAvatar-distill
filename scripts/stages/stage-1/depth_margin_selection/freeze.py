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
from stages.depth_margin_selection.common import REPO, DMSError, canonical, rel, sha256_bytes  # noqa: E402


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
            inj = neg.get("injected_entity") if kind == "continuation" else None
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
        if kind == "positive_resample" or kind == "continuation":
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
            base = {k: r["negative"][k] for k in ("mechanism",) if k in r["negative"]}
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


def write(rows: dict[str, dict], out_dir: Path, meta: dict) -> dict:
    from stages.depth_margin_selection import contract as C
    out_dir.mkdir(parents=True, exist_ok=True)
    body = "".join(canonical(rows[k]) + "\n" for k in sorted(rows)).encode()
    (out_dir / "pairs.jsonl").write_bytes(body)
    items = [json.loads(x) for x in __import__("stages.depth_margin_selection.pairs",
                                               fromlist=["ITEMS"]).ITEMS.open()]
    con = C.load()
    man = {"schema": "aadistill.stage1.depth_margin_selection.frozen_pairs/v1", "pairs_sha256": sha256_bytes(body),
           "n_rows": len(rows), **meta, "coverage_under_proposed_contract": C.coverage(rows, items, con["accept"]),
           "status": "CANDIDATE for the data contract (frozen when the maintainer approves it)",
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
    rnd = man["rounds"][str(man["current_round"])]
    reqs = G.read(REPO / rnd["path"], rnd["sha256"])
    outs = outputs([Path(x) for x in a.shards], rnd["sha256"])
    rows = apply(pairs, reqs, outs, Context(pairs))
    meta = {"requests": {"round": man["current_round"], "sha256": rnd["sha256"]}, "shards": [str(x) for x in a.shards],
            "outputs": len(outs), "pairs_v2": rel(P.OUT / "pairs.jsonl")}
    print(json.dumps(write(rows, Path(a.out), meta)["coverage_under_proposed_contract"]["total"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
