"""The calibration stream the end-residual search reads: D's ORIGINAL packed stream, unchanged and every identity
checked -- depth_residual_selection's loader (`depth_residual_selection.data.load`), which rebuilds D's packing with the
operator's own functions and refuses it unless its identity and counts are D's record.

* **Items.** ``calib.hybrid_d4_base@v2`` (532 examples, 558 turns), the file D's DEPTH search read, by sha256. No
  turn is added, dropped or re-weighted; nothing is generated; no depth_margin_selection response is read.
* **Rows.** D's packing (shuffle ``sha256_keyed_v1`` seed 20261105, ``sequential_truncate_v1`` with
  ``prefix_restart_v1`` fragments, 8,192-token sequences, standard causal attention, continuous positions): 79
  sequences, 636 segments, 78 fragments, 231,217 scored placement positions of which 20,014 repeat. Each turn is read
  in its ACTUAL packed context: never re-rendered as an isolated conversation for scoring.
* **Scored positions** (`positions.supervised_target_v1`): the prediction positions -- the hidden state at ``p`` whose
  next token ``p + 1`` is a scored target. The forward runs over the whole row; the mask selects which positions'
  statistics are summed.
* **Placements.** A turn cut at a row's end (a fragment) is re-read from its first token in the next row; each
  placement's scored positions are summed with its OWN context, so a repeated position counts once per placement
  (D's KL token mean and depth_margin_selection's margin pool placements the same way).
* **Weights** are the full original set's, frozen (`depth_margin_selection.contract.full_set_weights`, sha256
  ``6850895a...``), reused item by item.

`load` additionally checks the summary against THIS design's registered calibration identities.
"""
from __future__ import annotations

from stages.depth_end_residual_selection.common import DERSError, design


def load(*, check: bool = True):
    """(items, rows, weights by item index, scored placement positions by item index, summary), every identity
    checked (depth_residual_selection's loader) and the summary checked against this design."""
    from stages.depth_residual_selection import data as DD
    items, rows, w, m, summary = DD.load(check=check)
    if check:
        c = design()["calibration"]
        got = {"packing_identity": summary["packing"]["packing_identity"], "turns": summary["turns"],
               "weights_sha256": summary["weights_sha256"], "scored_positions": summary["scored_positions"],
               "sequences": len(rows)}
        want = {"packing_identity": c["packing_identity"], "turns": c["turns"], "weights_sha256": c["weights_sha256"],
                "scored_positions": c["packing_counts"]["scored_positions"],
                "sequences": c["packing_counts"]["sequences"]}
        if got != want:
            raise DERSError(f"the calibration stream is not this design's: {got} != {want}")
    return items, rows, w, m, summary


def domains(items) -> dict[int, str]:
    return {i: it.get("domain") or "?" for i, it in enumerate(items)}
