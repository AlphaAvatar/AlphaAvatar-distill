"""D's calibration rows with each turn's positive and negative read as ordinary causal branches, and the margin
objective's coefficients under the frozen full-set weights.

The packed rows are rebuilt with the operator's own functions exactly as D's DEPTH search built them
(``prepare_calibration_items`` -> ``ForwardContext(8192, 20261105)`` -> ``packed_batches(original_order_v1)``;
scored positions ``positions.supervised_target_v1``) and checked against the recorded packing identity and counts
before anything is read. The packed stream is never changed: it holds every turn's ORIGINAL response, which is what
later turns of the row see as context.

**A response is the row's own continuation or a branch.** For a placement of turn ``i`` (its first ``a`` tokens the
prompt) and a response ``y`` (its positive or its negative): if ``y`` is the original response, its scored tokens are
the placement's own scored row positions. Otherwise ``d`` = the tokens ``y`` shares with the original from its start;
those are read from the row (same tokens, same context), and the rest is the causal sequence
``row[:start] + y[d:]`` with ``start = row_start + a + d`` (`response_margin.Branch`). A DERIVED positive (the
original was not correct) is therefore scored from the same original context as its negative, and the original's
own row positions are not scored for it.

**Lengths, truncation and EOS (one rule).** Each response is scored only on the positions its placement holds:
a fragment (cut at the row's end, restarted in the next row) holds response positions up to its cut, the final
placement up to the registered sequence length 8,192. A branch is cut at the same logical position (``start + n <=
cut``), so a short response scores only its own tokens (never the positive's count) and a long one never runs past
the limit; a cut before the divergence leaves only shared tokens, identical in both. The response's ``<|im_end|>`` is
an ordinary scored token when its placement holds it. The normaliser is the number of positions actually scored,
summed over the turn's placements: ``s_i(y) = Σ log p / n_i(y)``, with ``n_i(y)`` counted from the same positions the
sums run over (`row_specs` asserts the two counts agree).

**Weights** are the full original set's, frozen (`contract.full_set_weights`): a turn without a ready pair is never
silently dropped. The formal entry admits only a set in which every turn is ready (`contract.require`); a
preparation-time materialization of a partial set reports the weight it leaves unfilled and is never searched.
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


# ---- responses, branches and coefficients ------------------------------------------------------------------------

def common_prefix(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def responses_of(item: dict, pair: dict) -> tuple[list[int], list[int], list[int]]:
    """(original, positive, negative) token ids of a turn's response."""
    a = pair["response"]["start"]
    orig = list(item["ids"][a:])
    pos = orig if pair["positive"]["source"] == "original" else list(pair["positive"]["tokens"])
    return orig, pos, list(pair["negative"]["tokens"])


@dataclass
class RowSpec:
    """One packed row ready for `response_margin`: its branches, the responses scored in it, and each response's
    (item, sign) so the caller can apply the coefficients."""
    ids: list[int]
    branches: list
    responses: list
    owners: list[tuple[int, int]]          # (item index, +1 positive / -1 negative) per response


def placement_response(row: PackedRow, pl: Placement, a: int, orig: list[int], y: list[int], branches: list):
    """``y``'s scored positions in this placement (`ScoredResponse`), appending its branch to ``branches``;
    ``None`` when the placement holds none of the response."""
    from aadistill.initialization.statistics.response_margin import Branch, ScoredResponse
    held = pl.length - a                                    #: response tokens this placement holds
    if held <= 0:
        return None
    r0 = pl.row_start + a                                   #: row position of the response's first token
    own = sorted(t for t in row.scored.get(pl.item, []) if pl.row_start <= t < pl.row_start + pl.length)
    if own != list(range(r0, r0 + held)):
        raise DMSError(f"item {pl.item}: the scored positions are not exactly its response's tokens")
    if y == orig:
        return ScoredResponse(row_targets=tuple(own))
    d = common_prefix(orig, y)
    shared = tuple(range(r0, r0 + min(d, held)))
    cut = pl.row_start + pl.length if not pl.final else SEQUENCE_LENGTH
    start = r0 + d
    n = min(len(y) - d, cut - start) if d < held or pl.final else 0
    if n <= 0:
        return ScoredResponse(row_targets=shared) if shared else None
    branches.append(Branch(start=start, tokens=tuple(y[d:d + n])))
    return ScoredResponse(row_targets=shared, branch=len(branches) - 1, branch_targets=tuple(range(n)))


def row_specs(items, rows: list[PackedRow], pairs: dict[str, dict], w: dict[int, float]):
    """Every row's branches and scored responses, the coefficient of each (item, sign) response sum, and the counts
    the coefficients were built from."""
    count = collections.Counter()
    specs = []
    for row in rows:
        br, resp, own = [], [], []
        for pl in row.placements:
            i = pl.item
            if i not in w:
                continue
            pair = pairs[items[i]["item_id"]]
            orig, pos, neg = responses_of(items[i], pair)
            a = pair["response"]["start"]
            rp = placement_response(row, pl, a, orig, pos, br)
            rn = placement_response(row, pl, a, orig, neg, br)
            for r, sign in ((rp, +1), (rn, -1)):
                if r is not None:
                    resp.append(r)
                    own.append((i, sign))
                    count[(i, sign)] += r.n
        specs.append(RowSpec(ids=row.ids, branches=br, responses=resp, owners=own))
    for i in w:
        if count[(i, +1)] == 0 or count[(i, -1)] == 0:
            raise DMSError(f"item {i}: a response with no scored position in any placement")
    coef = {(i, s): s * w[i] / n for (i, s), n in count.items()}
    #: the normaliser is the count of the very positions the sums run over
    recount = collections.Counter()
    for sp in specs:
        for (i, s), r in zip(sp.owners, sp.responses):
            recount[(i, s)] += r.n
    if recount != count:
        raise DMSError("the scored counts and the normalisers disagree")
    return specs, coef, count


def layout_stats(specs: list[RowSpec]) -> dict:
    """What the forward passes read: row tokens, branch tokens, each branch's causal length (``start + n``), and the
    attention work of the branches' queries over their prefixes (query x key pairs)."""
    br = [b for s in specs for b in s.branches]
    return {"rows": len(specs), "row_tokens": sum(len(s.ids) for s in specs), "branches": len(br),
            "branch_tokens": sum(len(b.tokens) for b in br),
            "max_branch_sequence": max((b.start + len(b.tokens) for b in br), default=0),
            "max_branches_in_a_row": max((len(s.branches) for s in specs), default=0),
            "max_branch_tokens_in_a_row": max((sum(len(b.tokens) for b in s.branches) for s in specs), default=0),
            "branch_attention_pairs": sum(len(b.tokens) * b.start + len(b.tokens) * (len(b.tokens) + 1) // 2
                                          for b in br),
            "row_attention_pairs": sum(len(s.ids) * (len(s.ids) + 1) // 2 for s in specs)}


def materialize(frozen: Path | None = None, *, accept: dict | None = None, formal: bool = False):
    """Items, rows, weights, specs and coefficients, every identity checked; and a summary for the records.

    ``formal``: the data contract is required first (`contract.require`: approved, its own frozen set, every turn
    ready) and every turn is materialized. Otherwise (preparation): only the turns ready under ``accept`` (the
    proposed contract's) are materialized, under their FULL-set weights, and the unfilled weight is reported; such a
    materialization is for checks and pricing and is never searched."""
    from stages.depth_margin_selection import contract as C
    from stages.depth_margin_selection.pairs import load as load_pairs
    from stages.depth_margin_selection.pairs import load_items
    raw = load_items()
    if formal:
        con = C.require(raw, frozen)
        accept = con["accept"]
    items = calibration_items(raw)
    rows, pack = packed_rows(items)
    pairs = load_pairs(frozen)
    if set(pairs) != {it["item_id"] for it in items}:
        raise DMSError("the pair set does not cover exactly the original calibration turns")
    accept = accept if accept is not None else C.load()["accept"]
    full = C.full_set_weights(raw)
    w = {}
    for i, it in enumerate(items):
        pr = pairs[it["item_id"]]
        if C.positive_ready(pr, accept)[0] and C.negative_ready(pr, accept)[0]:
            w[i] = full[it["item_id"]]
    if formal and len(w) != len(items):
        raise DMSError("a formal materialization with turns not ready")
    specs, coef, count = row_specs(items, rows, pairs, w)
    summary = {"packing": pack, "ready_turns": len(w), "turns": len(items),
               "weight_materialized": round(sum(w.values()), 6), "weight_unfilled": round(1 - sum(w.values()), 6),
               "weights_sha256": C.weights_sha256(full), "formal": bool(formal), **layout_stats(specs)}
    return items, specs, coef, w, summary
