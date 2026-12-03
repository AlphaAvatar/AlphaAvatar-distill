"""D's calibration rows with each valid pair's negative attached as a branch, and the margin objective's weights.

The packed rows are rebuilt with the operator's own functions exactly as D's DEPTH search built them
(``prepare_calibration_items`` -> ``ForwardContext(8192, 20261105)`` -> ``packed_batches(original_order_v1)``;
scored positions ``positions.supervised_target_v1``) and checked against the recorded packing identity and counts
before anything is read. The positive stream is not changed: every negative is a branch read after its own
positive's context (`response_margin.branched_row`), never inserted into the packed stream.

**Pooling over placements.** The KL search averaged an item over all its placements (a fragment cut at a row's end
and its restart in the next row) before averaging items within a sub-type. The margin does the same:

    s_i(y) = Σ_{placements} Σ_{scored tokens of y} log p  /  (number of those tokens)

A fragment holds the same number of response tokens of the negative as of the positive (same room, same cut), so a
fragment cut before the negative diverges adds identical terms to both. ``J`` is then linear in per-row log-prob
sums with fixed coefficients ``+w_i / n_i(y+)`` and ``-w_i / n_i(y-)``, so it splits exactly across rows.

**Weights.** ``w_i`` mirror the KL's domain-balanced aggregation over the items that carry a valid pair: each of the
five domains 1/5, split equally over its sub-types (mode included) that have such an item, split equally over those
items. Which items carry a valid pair is the review's data-definition decision (`eligible`).
"""
from __future__ import annotations

import collections
import json
from dataclasses import dataclass, field
from pathlib import Path

from stages.depth_margin_selection.common import REPO, DMSError

PROFILE_ID = "calib.hybrid_d4_base@v2"
PROFILES_DOC = REPO / "configs/stages/stage-2/teacher_modes/hybrid_profiles_v2.json"
#: D's recorded packing (logs/stages/stage-2/teacher_modes/runs/a_packed_search_20261105_195011/evidence/
#: search_record.json :: session.packing; SOB1 build.json :: depth.packing)
PACKING_IDENTITY = "f134fa8ce401bfba529c1f5aaf2d1de48a17447229160ad457951a11fd837093"
PACKING_COUNTS = {"sequences": 79, "segments": 636, "fragments": 78, "non_padding_tokens": 644493,
                  "scored_positions": 231217, "repeated_scored_positions": 20014}
SEQUENCE_LENGTH, SHUFFLE_SEED = 8192, 20261105
PAIRS = REPO / "data/stages/stage-1/depth_margin_selection/pairs_v1/pairs.jsonl"


def calibration_items(raw: list[dict] | None = None):
    from aadistill.initialization.calibration.items import prepare_calibration_items
    if raw is None:
        from stages.depth_margin_selection.pairs import load_items
        raw = load_items()
    return prepare_calibration_items(raw, profile_id=PROFILE_ID)


@dataclass
class Placement:
    item: int                  # index into the items list
    row_start: int             # row index of the item's first token
    length: int                # tokens of the item in this row
    final: bool


@dataclass
class PackedRow:
    ids: list[int]
    placements: list[Placement]
    scored: dict[int, list[int]] = field(default_factory=dict)  # item -> scored target positions in the row


def packed_rows(items, *, check: bool = True) -> tuple[list[PackedRow], dict]:
    """The rows D's DEPTH search forwarded, with each placement's scored target positions (target = prediction
    position + 1), and the packing summary; refused unless identity and counts equal D's record."""
    from aadistill.initialization.calibration.packing import ForwardContext, packed_batches
    from aadistill.initialization.scoring.batches import active_positions
    from aadistill.initialization.scoring.positions import SUPERVISED_TARGET_V1
    fc = ForwardContext(sequence_length=SEQUENCE_LENGTH, shuffle_seed=SHUFFLE_SEED)
    ident = fc.packing_identity(items)
    active = active_positions(items, SUPERVISED_TARGET_V1)
    rows, counts = [], collections.Counter()
    for pb in packed_batches(items, 1, packing="original_order_v1", pad_id=0, device="cpu", forward_context=fc):
        g, idx = pb.batch, pb.original_indices
        w = active.prediction_weights_for(g, idx)
        L = int(g.lengths[0])
        row = PackedRow(ids=[int(t) for t in g.input_ids[0, :L].tolist()], placements=[])
        for s in g.segments:
            item = int(s.index)
            if row.ids[s.start:s.start + s.length] != list(items[item]["ids"][:s.length]):
                raise DMSError(f"segment of item {item} is not that item's leading tokens")
            row.placements.append(Placement(item=item, row_start=int(s.start), length=int(s.length),
                                            final=bool(s.final)))
            pred = [p for p in range(s.prediction_slice.start, s.prediction_slice.stop) if float(w[s.row, p]) > 0]
            row.scored.setdefault(item, []).extend(p + 1 for p in pred)
            counts["segments"] += 1
            counts["scored_positions"] += len(pred)
            if not s.final:
                counts["fragments"] += 1
                counts["repeated_scored_positions"] += len(pred)
        counts["sequences"] += 1
        counts["non_padding_tokens"] += L
        rows.append(row)
    summary = {"packing_identity": ident, **dict(counts)}
    if check:
        bad = [k for k, v in PACKING_COUNTS.items() if summary.get(k) != v]
        if ident != PACKING_IDENTITY or bad:
            raise DMSError(f"the packing is not D's: identity {ident[:12]} vs {PACKING_IDENTITY[:12]}, "
                           f"counts differ in {bad}")
    return rows, summary


# ---- which items carry a pair, and their weights -----------------------------------------------------------------

def load_pairs(path: Path = PAIRS) -> dict[str, dict]:
    return {r["item_id"]: r for r in (json.loads(x) for x in Path(path).open())}


def eligible(pair: dict, *, accept_adjudication: bool, generated: dict | None = None) -> tuple[bool, str]:
    """Whether a turn carries a valid pair: a verified positive (the verifier's verdict; an adjudicated equivalent
    only if the review accepts the adjudication) and a built negative (a generated one only once its continuation
    exists and the verifier refused it)."""
    pos = pair["positive"]
    ok = bool(pos.get("ok")) or (accept_adjudication and (pos.get("adjudication") or {}).get("verdict") == "equivalent")
    if not ok:
        return False, "positive not verified"
    neg = pair["negative"]
    if neg["status"] == "built":
        return True, "built"
    if neg["status"] == "needs_generation":
        g = (generated or {}).get(pair["item_id"])
        return (True, "generated") if g and g.get("status") == "built" else (False, "negative not generated")
    return False, f"negative {neg['status']}"


def negative_tokens(pair: dict, generated: dict | None = None) -> tuple[list[int], int]:
    neg = pair["negative"] if pair["negative"]["status"] == "built" else (generated or {})[pair["item_id"]]
    return list(neg["tokens"]), int(neg["divergence"])


def weights(items, pairs: dict[str, dict], *, accept_adjudication: bool, generated: dict | None = None) -> dict[int, float]:
    """item index -> w_i over the eligible items (module docstring)."""
    sub = collections.defaultdict(list)
    dom = collections.defaultdict(set)
    for i, it in enumerate(items):
        ok, _why = eligible(pairs[it["item_id"]], accept_adjudication=accept_adjudication, generated=generated)
        if ok:
            sub[it["subtype"]].append(i)
            dom[it["domain"]].add(it["subtype"])
    if not dom:
        raise DMSError("no item carries a valid pair")
    w = {}
    for d, subs in dom.items():
        for s in subs:
            for i in sub[s]:
                w[i] = 1.0 / len(dom) / len(subs) / len(sub[s])
    return w


# ---- branches and coefficients -----------------------------------------------------------------------------------

@dataclass
class RowSpec:
    """One packed row ready for `response_margin`: its branches, the responses scored in it, and each response's
    (item, sign) so the caller can apply the coefficients."""
    ids: list[int]
    branches: list
    responses: list
    owners: list[tuple[int, int]]          # (item index, +1 positive / -1 negative) per response


def row_specs(items, rows: list[PackedRow], pairs: dict[str, dict], w: dict[int, float],
              generated: dict | None = None) -> tuple[list[RowSpec], dict[tuple[int, int], float]]:
    """Every row's branches and scored responses, and the coefficient of each (item, sign) response sum."""
    from aadistill.initialization.statistics.response_margin import Branch, ScoredResponse
    count = collections.Counter()
    specs = []
    for row in rows:
        br, resp, own = [], [], []
        for pl in row.placements:
            i = pl.item
            if i not in w:
                continue
            it = items[i]
            pair = pairs[it["item_id"]]
            a = pair["response"]["start"]                     #: the item position of the first response token
            targets = sorted(row.scored.get(i, []))
            mine = [t for t in targets if pl.row_start <= t < pl.row_start + pl.length]
            if not mine:
                continue
            pos_t = tuple(mine)
            neg, d = negative_tokens(pair, generated)
            contained = pl.length - a                          #: response tokens this placement holds
            if contained <= 0:
                continue
            q = a + d                                          #: the item position where the negative diverges
            shared = tuple(t for t in mine if t - pl.row_start < q)
            if q >= pl.length:                                 #: cut before the negative diverges: identical
                neg_r = ScoredResponse(row_targets=shared)
            else:
                n_branch = (len(neg) - d) if pl.final else (contained - d)
                if n_branch <= 0:
                    neg_r = ScoredResponse(row_targets=shared)
                else:
                    br.append(Branch(start=pl.row_start + q, tokens=tuple(neg[d:d + n_branch])))
                    neg_r = ScoredResponse(row_targets=shared, branch=len(br) - 1,
                                           branch_targets=tuple(range(n_branch)))
            resp += [ScoredResponse(row_targets=pos_t), neg_r]
            own += [(i, +1), (i, -1)]
            count[(i, +1)] += len(pos_t)
            count[(i, -1)] += neg_r.n
        specs.append(RowSpec(ids=row.ids, branches=br, responses=resp, owners=own))
    coef = {(i, s): s * w[i] / n for (i, s), n in count.items()}
    return specs, coef


def materialize(*, accept_adjudication: bool, generated: dict | None = None):
    """Items, rows, weights, specs and coefficients, every identity checked; and a summary for the records."""
    from stages.depth_margin_selection.pairs import load_items
    raw = load_items()
    items = calibration_items(raw)
    rows, pack = packed_rows(items)
    pairs = load_pairs()
    if set(pairs) != {it["item_id"] for it in items}:
        raise DMSError("the pairs file does not cover exactly the calibration items")
    w = weights(items, pairs, accept_adjudication=accept_adjudication, generated=generated)
    specs, coef = row_specs(items, rows, pairs, w, generated)
    branch_tokens = sum(len(b.tokens) for s in specs for b in s.branches)
    ext = [len(s.ids) + sum(len(b.tokens) for b in s.branches) for s in specs]
    summary = {"packing": pack, "eligible_items": len(w), "branch_tokens": branch_tokens,
               "extended_tokens": sum(ext), "max_extended_row": max(ext),
               "weights_by_domain": {d: round(sum(v for i, v in w.items() if items[i]["domain"] == d), 6)
                                     for d in sorted({items[i]["domain"] for i in w})}}
    return items, specs, coef, w, summary
