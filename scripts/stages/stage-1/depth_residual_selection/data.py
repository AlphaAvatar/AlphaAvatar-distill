"""The calibration stream the residual search reads: D's packed rows, the scored positions per turn, the frozen
full-set weights -- the data D's KL search and depth_margin_selection read, unchanged, every identity checked.

* **Items.** ``calib.hybrid_d4_base@v2`` (532 examples, 558 turns), the file D's DEPTH search read, by sha256
  (`depth_margin_selection.pairs.load_items`). No turn is added, dropped or re-weighted; nothing is generated.
* **Rows.** D's packing rebuilt by the operator's own functions (`depth_margin_selection.rows.packed_rows`: shuffle
  ``sha256_keyed_v1`` seed 20261105, ``sequential_truncate_v1`` with ``prefix_restart_v1`` fragments, 8,192-token
  sequences, standard causal attention, continuous positions) and refused unless its identity and counts are D's
  record (79 sequences, 636 segments, 78 fragments, 231,217 scored positions of which 20,014 repeat).
* **Scored positions** (`positions.supervised_target_v1`, the assistant-tagged response tokens, reasoning included):
  the residual statistics are read at the PREDICTION positions -- the hidden state at position ``p`` whose next token
  ``p + 1`` is a scored target, the positions D's KL search reads its logits at. The forward always runs over the
  whole row; the mask only selects which positions' statistics are summed.
* **Placements.** A turn cut at a row's end (a fragment) is re-read from its first token in the next row; each
  placement's scored positions are summed with its OWN context, so a repeated position counts once per placement it
  is scored in (D's KL token mean and depth_margin_selection's margin pool placements the same way).
* **Weights** are the full original set's, frozen (`depth_margin_selection.contract.full_set_weights`: 1/5 per
  domain, equal over its sub-types, mode included, equal over each sub-type's turns; sha256 ``6850895a...``).
"""
from __future__ import annotations

from dataclasses import dataclass

from stages.depth_residual_selection.common import DRSError

WEIGHTS_SHA256 = "6850895aa136a485bf9c3581813be426996248e7feb813459f33806cd2f23028"


@dataclass
class Row:
    ids: list[int]
    positions: dict[int, list[int]]        #: item index -> prediction positions scored in this row (sorted)


def load(*, check: bool = True):
    """(items, rows, weights by item index, summary) with every identity checked."""
    from stages.depth_margin_selection import contract as C
    from stages.depth_margin_selection.pairs import load_items
    from stages.depth_margin_selection.rows import calibration_items, packed_rows
    raw = load_items()
    items = calibration_items(raw)
    packed, pack = packed_rows(items, check=check)
    full = C.full_set_weights(raw)
    wsha = C.weights_sha256(full)
    if check and wsha != WEIGHTS_SHA256:
        raise DRSError(f"the full-set weights hash to {wsha[:12]}, not the frozen {WEIGHTS_SHA256[:12]}")
    w = {i: float(full[it["item_id"]]) for i, it in enumerate(items)}
    rows, m = [], {i: 0 for i in range(len(items))}
    for r in packed:
        pos = {}
        for item, targets in r.scored.items():
            p = sorted(int(t) - 1 for t in targets)
            if any(x < 0 or x >= len(r.ids) for x in p) or len(set(p)) != len(p):
                raise DRSError(f"item {item}: prediction positions outside the row or repeated within it")
            pos[int(item)] = p
            m[int(item)] += len(p)
        rows.append(Row(ids=list(r.ids), positions=pos))
    empty = [items[i]["item_id"] for i, n in m.items() if n == 0]
    if empty:
        raise DRSError(f"{len(empty)} turns hold no scored position: {empty[:4]}")
    summary = {"packing": pack, "turns": len(items), "weights_sha256": wsha, "weight_total": round(sum(w.values()), 12),
               "scored_positions": sum(m.values()), "positions_rule": "prediction positions of supervised_target_v1, "
               "each placement with its own context (a repeated position counts once per placement)"}
    return items, rows, w, m, summary


def domains(items) -> dict[int, str]:
    return {i: it.get("domain") or "?" for i, it in enumerate(items)}
