"""The end-residual greedy search 36 -> 16, its round journal and its resume.

The search starts from the full teacher, removes one block per round and re-scores every surviving block on the
CURRENT student until ``keep`` blocks remain: candidate eligibility (every surviving block, none protected, no Keep
candidate), the tie rule (lowest score, then the lower index) and the round loop are the KL search's
(`contribution.greedy_removal`); the score is `metric.EndResidualScorer`'s ``E``. Every round re-reads the current
student's end of stack and every candidate's from fresh forwards of the student that round holds; nothing of an
earlier round's ranking, hidden states or keys/values is reused.

Each committed round is appended to the journal (`write_journal`, atomically) with the search's identity, the
round's full record (`metric`) and the sha256 of its per-turn sums (``sums/round_XX.pt``, beside the journal). A
restart replays the journal's rounds after checking them against the greedy rule and the identity, re-scores the last
replayed choice -- which must reproduce its recorded ``E`` exactly (the forwards are bitwise repeatable) -- and
continues from the same search state.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from aadistill.initialization.statistics.end_residual import SUMS
from stages.depth_end_residual_selection.common import DERSError, canonical, sha256_bytes, sha256_file

JOURNAL_SCHEMA = "aadistill.stage1.depth_end_residual_selection.journal/v1"
OBJECTIVE = "end_residual_abs"


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def identity(terms: dict) -> dict:
    """What the journal's rounds are bound to: the metric and its numerical rules, the data, the teacher, the code
    and the execution conditions."""
    body = {"objective": OBJECTIVE, **terms}
    return {**body, "identity_sha256": sha256_bytes(canonical(body).encode())}


def read_journal(path: Path, ident: dict) -> list[dict]:
    if not Path(path).is_file():
        return []
    doc = json.loads(Path(path).read_text())
    if doc.get("schema") != JOURNAL_SCHEMA or doc.get("identity", {}).get("identity_sha256") != ident["identity_sha256"]:
        raise DERSError(f"{path} belongs to another search identity; refusing to resume from it")
    for r in doc["rounds"]:
        p = Path(path).parent / r["sums"]["path"]
        if not p.is_file() or sha256_file(p) != r["sums"]["sha256"]:
            raise DERSError(f"{path}: round {r['record']['round']}'s sums file {p.name} is missing or not the "
                            "recorded one")
    return doc["rounds"]


def write_journal(path: Path, ident: dict, rounds: list[dict], extra: dict | None = None) -> None:
    doc = {"schema": JOURNAL_SCHEMA, "identity": ident, "rounds": rounds, **(extra or {})}
    tmp = Path(path).with_name("." + Path(path).name + ".partial")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.replace(path)


def _save_sums(journal: Path, rnd: int, sums: torch.Tensor, candidates: list[int]) -> dict:
    d = Path(journal).parent / "sums"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"round_{rnd:02d}.pt"
    tmp = p.with_name("." + p.name + ".partial")
    torch.save({"candidates": [int(c) for c in candidates], "sums": sums.cpu(),
                "layout": f"candidate, turn, ({', '.join(SUMS)})"}, tmp)
    tmp.replace(p)
    return {"path": f"sums/{p.name}", "sha256": sha256_file(p), "bytes": p.stat().st_size}


def run(scorer, journal: Path, ident: dict, *, keep: int, on_round=None) -> dict:
    """The greedy search to ``keep`` blocks, resumed from ``journal`` when it holds rounds of this identity."""
    from aadistill.initialization.statistics.contribution import greedy_removal, resumed_round_problems
    n = scorer.n_layers
    done = read_journal(journal, ident)
    bad = resumed_round_problems([x["record"] for x in done], n)
    if bad:
        raise DERSError(f"{journal}: the journal's rounds are not greedy rounds: {bad[:3]}")
    anchor = None
    if done:                                            #: re-score the last replayed choice; it must reproduce
        rec = done[-1]["record"]
        again = scorer.round_scores(frozenset(rec["removed_before"]), [rec["chosen"]])[0]
        anchor = {"round": rec["round"], "recorded": rec["chosen_score"], "rescored": again,
                  "abs_diff": abs(again - rec["chosen_score"]), "gate": "exact"}
        if again != rec["chosen_score"]:
            raise DERSError(f"{journal}: round {rec['round']}'s choice re-scores to {again!r}, recorded "
                            f"{rec['chosen_score']!r}; the scorer is not the one that wrote the journal")
    rounds = list(done)
    t0 = [time.time()]

    def persist(record):
        cands = [t["candidate"] for t in record["table"]]
        sums = _save_sums(journal, int(record["round"]), scorer.last_sums, cands)
        kept_after = [i for i in range(n) if i not in set(record["removed_before"]) | {int(record["chosen"])}]
        rounds.append({"utc": _utc(), "seconds": round(time.time() - t0[0], 1), "record": record,
                       "extra": {**scorer.last, "removed": int(record["chosen"]), "kept_after": kept_after},
                       "sums": sums})
        t0[0] = time.time()
        write_journal(journal, ident, rounds, {"resume_anchor": anchor})
        if on_round is not None:
            on_round(record)

    def _one_at_a_time(_skip):
        raise DERSError("score_round scores every round; a single-subset score is never asked for")

    greedy_removal(_one_at_a_time, n, n - int(keep), completed_rounds=[x["record"] for x in done],
                   on_round=persist, score_round=scorer.round_scores)
    order = [int(x["record"]["chosen"]) for x in rounds]
    return {"objective": OBJECTIVE, "removal_order": order, "kept": [i for i in range(n) if i not in set(order)],
            "rounds_resumed": len(done), "resume_anchor": anchor}
