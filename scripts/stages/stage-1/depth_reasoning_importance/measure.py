"""P1's measurements of ONE packed row (pure functions over the core `layer_importance` and the DEPTH operator's
bypass). The driver orchestrates; everything a unit's numbers depend on is here or in the core, and this file's
sha256 is part of every unit's identity (`driver.identity`), so a harness repair elsewhere never invalidates a
measured unit and a change here always does."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from aadistill.initialization.statistics import layer_importance as LI
from aadistill.initialization.statistics.contribution import bypassed_blocks


@dataclass
class Row:
    """One packed sequence of one (set, pass): its token ids and the items whose decision it holds."""
    key: str                     #: "<set>|<pass>|<row>"
    input_ids: torch.Tensor      #: [1, T] on the device
    item_ids: list[str]          #: the items whose FINAL placement is in this row, in position order
    cols: list[int]              #: their decision positions in the row
    positive: list[int]          #: the correct label's token id
    negative: list[int]          #: the other label's token id


def build_rows(key: str, manifest_pass: dict, items: dict[str, dict], device) -> list[Row]:
    """The rows of one (set, pass) from the frozen materialization: each placement's first ``tokens`` ids laid end to
    end (the core packer's layout, `build_packed_batch`: no separator, positions 0..T-1)."""
    out = []
    for r, seq in enumerate(manifest_pass["rows"]):
        ids = []
        for item_id, tokens, _final in seq:
            ids += items[item_id]["input_ids"][: int(tokens)]
        dec = sorted(((c, i) for i, (rr, c) in manifest_pass["decisions"].items() if rr == r))
        item_ids = [i for _, i in dec]
        out.append(Row(key=f"{key}|{r}", input_ids=torch.tensor([ids], dtype=torch.long, device=device),
                       item_ids=item_ids, cols=[c for c, _ in dec],
                       positive=[items[i]["positive_token_id"] for i in item_ids],
                       negative=[items[i]["negative_token_id"] for i in item_ids]))
    return out


def _decisions(logits: torch.Tensor, row: Row, label_ids: tuple[int, int],
               teacher_logprobs: torch.Tensor | None = None) -> dict[str, list]:
    """Per decision: the margin, the two labels' logits and log-probabilities, P(A) + P(B), the top-1 token and
    (with the teacher's log-probabilities) KL(teacher || this model) of the full next-token distribution."""
    lp = torch.log_softmax(logits.float(), dim=-1)
    idx = torch.arange(len(row.item_ids), device=logits.device)
    pos = torch.tensor(row.positive, device=logits.device)
    neg = torch.tensor(row.negative, device=logits.device)
    a, b = label_ids
    out = {"item_ids": row.item_ids,
           "margin": (logits[idx, pos] - logits[idx, neg]).float().tolist(),
           "logit_pos": logits[idx, pos].float().tolist(), "logit_neg": logits[idx, neg].float().tolist(),
           "logprob_pos": lp[idx, pos].tolist(), "logprob_neg": lp[idx, neg].tolist(),
           "p_ab": (lp[:, a].exp() + lp[:, b].exp()).tolist(),
           "top1": logits.argmax(dim=-1).tolist()}
    if teacher_logprobs is not None:
        t = teacher_logprobs.to(logits.device)
        out["kl_teacher"] = (t.exp() * (t - lp)).sum(dim=-1).tolist()
    return out


@torch.no_grad()
def teacher_row(adapter, model, row: Row, label_ids: tuple[int, int]):
    """The intact teacher: the decisions, the decision log-probabilities (for the deletions' KL) and the residual
    geometry over every position and over the decision positions."""
    with LI.traced_residual_stream(adapter, model) as tr:
        logits = LI.decision_logits(adapter, model, row.input_ids, [0] * len(row.cols), row.cols)
        allpos = torch.ones_like(row.input_ids, dtype=torch.bool)
        dec = torch.zeros_like(allpos)
        dec[0, row.cols] = True
        geo = {"all": LI.block_geometry(tr, allpos), "decision": LI.block_geometry(tr, dec)}
    return _decisions(logits, row, label_ids), torch.log_softmax(logits.float(), dim=-1).cpu(), geo


def model_logits(model, row: Row) -> torch.Tensor:
    """The model's OWN logits at the decision positions (its forward, not the adapter's factorization)."""
    with torch.no_grad():
        return model(input_ids=row.input_ids, use_cache=False).logits[0, row.cols].float()


@torch.no_grad()
def adapter_logits(adapter, model, row: Row) -> torch.Tensor:
    return LI.decision_logits(adapter, model, row.input_ids, [0] * len(row.cols), row.cols)


def grad_row(adapter, model, row: Row) -> dict:
    """Every decision's first-order importance for every block (the memory-bounded reverse sweep)."""
    gi = LI.gradient_importance_sweep(adapter, model, row.input_ids, [0] * len(row.cols), row.cols, row.positive,
                                      row.negative)
    return {"item_ids": row.item_ids, "importance": gi.importance.tolist(), "margin": gi.margins.float().tolist(),
            "recompute_equal": {str(k): v for k, v in gi.recompute_equal.items()}}


@torch.no_grad()
def deleted_row(adapter, model, layer: int, row: Row, label_ids: tuple[int, int],
                teacher_logprobs: torch.Tensor) -> dict:
    """Block ``layer`` bypassed (the DEPTH operator's own bypass), the other blocks run on the bypassed stream."""
    with bypassed_blocks(model, {int(layer)}):
        logits = LI.decision_logits(adapter, model, row.input_ids, [0] * len(row.cols), row.cols)
    return _decisions(logits, row, label_ids, teacher_logprobs)


@torch.no_grad()
def scaled_row(adapter, model, layer: int, alpha: float, row: Row) -> dict:
    """Block ``layer``'s residual update scaled by ``alpha``; the margins."""
    with LI.scaled_block_update(adapter, model, int(layer), float(alpha)):
        logits = LI.decision_logits(adapter, model, row.input_ids, [0] * len(row.cols), row.cols)
    idx = torch.arange(len(row.cols), device=logits.device)
    pos, neg = torch.tensor(row.positive, device=logits.device), torch.tensor(row.negative, device=logits.device)
    return {"item_ids": row.item_ids, "margin": (logits[idx, pos] - logits[idx, neg]).float().tolist()}


@torch.no_grad()
def scaled_zero_logits(adapter, model, layer: int, row: Row) -> torch.Tensor:
    with LI.scaled_block_update(adapter, model, int(layer), 0.0):
        return LI.decision_logits(adapter, model, row.input_ids, [0] * len(row.cols), row.cols)


@torch.no_grad()
def deleted_logits(adapter, model, layer: int, row: Row) -> torch.Tensor:
    with bypassed_blocks(model, {int(layer)}):
        return LI.decision_logits(adapter, model, row.input_ids, [0] * len(row.cols), row.cols)


def merge(parts: list[dict]) -> dict:
    """Row records of one unit into one record keyed by item: ``{item_id: {field: value}}``."""
    out: dict[str, dict] = {}
    for p in parts:
        fields = [k for k in p if k not in ("item_ids", "recompute_equal")]
        for j, item in enumerate(p["item_ids"]):
            out[item] = {k: p[k][j] for k in fields}
    return out
