"""The injection-continuation negatives: requests for the teacher, and the verified choice among its continuations.

Two phases, so that the GPU does only generation and every verdict is reached on the dev box with the tasks' own
verifiers (whose gold files stay local):

1. ``requests`` (dev box, $0): for every turn whose negative is ``needs_generation``, each injection candidate in
   its plan's order (`pairs.injection_plan`) becomes one request -- the turn's prompt ids, the response's tokens
   before the injection point, the injected tokens -- with ``SAMPLES`` seeds derived from the item, the candidate
   and the sample index. The decoder is the one the original traces were generated with (``nucleus_v1``:
   temperature 0.6, top-p 0.95, no top-k), and the allowance is what the original generation allowed this turn
   minus the tokens already fixed, so a continuation ends naturally or where the original would have had to.
2. ``choose`` (dev box, $0): each continuation is joined to its fixed tokens and scored by the task's verifier; the
   first one -- candidates in plan order, then samples in seed order -- that terminated naturally (``<|im_end|>``)
   and whose final answer the verifier REFUSES becomes the negative. A continuation the verifier accepts (the
   teacher corrected the injected error) is recorded and passed over; nothing is chosen by its log-probability or
   its length.

The generation itself (``generate_vllm``) runs on the pod under its own authorization; nothing here starts it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from stages.depth_margin_selection.common import REPO, DMSError, canonical, sha256_bytes

DECODER = REPO / "configs/shared/evaluation/decoding/nucleus_v1.json"
DECODER_SHA256_PREFIX = "912214c6"
SAMPLES = 4
IM_END_ID = 151645
OUT = REPO / "data/stages/stage-1/depth_margin_selection/pairs_v1"


def seed_of(item_id: str, candidate: int, sample: int) -> int:
    return int(hashlib.sha256(f"dms_continuation@v1|{item_id}|{candidate}|{sample}".encode()).hexdigest()[:8], 16)


def decoder() -> dict:
    from stages.depth_margin_selection.common import sha256_file
    if not sha256_file(DECODER).startswith(DECODER_SHA256_PREFIX):
        raise DMSError(f"{DECODER} is not nucleus_v1")
    d = json.loads(DECODER.read_text())
    return {"path": str(DECODER.relative_to(REPO)), "sha256": sha256_file(DECODER), "params": d}


def requests(pairs: dict[str, dict], items_by_id: dict[str, dict], allowances: dict[str, int]) -> list[dict]:
    out = []
    for iid in sorted(pairs):
        p = pairs[iid]
        if p["negative"]["status"] != "needs_generation" or not p["negative"].get("candidates"):
            continue
        it = items_by_id[iid]
        a = p["response"]["start"]
        prompt, resp = it["ids"][:a], it["ids"][a:]
        for ci, c in enumerate(p["negative"]["candidates"]):
            fixed = resp[:c["prefix_tokens"]] + list(c["inserted"])
            allow = int(allowances[iid]) - len(fixed)
            if allow <= 0:
                continue
            for s in range(SAMPLES):
                out.append({"item_id": iid, "candidate": ci, "kind": c["kind"], "sample": s,
                            "seed": seed_of(iid, ci, s), "prompt_ids": prompt + fixed, "fixed_response": fixed,
                            "max_tokens": allow})
    return out


def request_identity(reqs: list[dict]) -> str:
    return sha256_bytes("".join(canonical(r) + "\n" for r in reqs).encode())


def choose(pairs: dict[str, dict], reqs: list[dict], outputs: dict[tuple, list[int]], check_by_item) -> dict:
    """item_id -> the chosen negative (or why none), from ``outputs[(item_id, candidate, sample)]`` (generated ids).
    ``check_by_item[item_id](text, ids)`` is that turn's verifier (`pairs.check_static` bound to the turn)."""
    from stages.depth_margin_selection.pairs import tokenizer
    tok = tokenizer()
    by_item: dict[str, list[dict]] = {}
    for r in reqs:
        by_item.setdefault(r["item_id"], []).append(r)
    chosen = {}
    for iid, rs in by_item.items():
        resp = None
        tried = []
        for r in sorted(rs, key=lambda x: (x["candidate"], x["sample"])):
            gen = outputs.get((iid, r["candidate"], r["sample"]))
            if gen is None:
                tried.append({"candidate": r["candidate"], "sample": r["sample"], "outcome": "missing"})
                continue
            ids = list(r["fixed_response"]) + list(gen)
            if not ids or ids[-1] != IM_END_ID:
                tried.append({"candidate": r["candidate"], "sample": r["sample"], "outcome": "not_natural"})
                continue
            v = check_by_item[iid](tok.decode(ids, skip_special_tokens=False).replace("<|im_end|>", ""), ids)
            if v["ok"]:
                tried.append({"candidate": r["candidate"], "sample": r["sample"], "outcome": "teacher_corrected"})
                continue
            pos = pairs[iid]
            orig = pos["response"]
            d = next((i for i, (a, b) in enumerate(zip(r["prompt_ids"][len(r["prompt_ids"]) - len(r["fixed_response"]):],
                                                         ids)) if a != b), None)
            tried.append({"candidate": r["candidate"], "sample": r["sample"], "outcome": "chosen"})
            resp = {"status": "built", "mechanism": "injection_continuation", "tokens": ids,
                    "divergence": int(pairs[iid]["negative"]["candidates"][r["candidate"]]["prefix_tokens"]
                                      if d is None else d),
                    "candidate": r["candidate"], "sample": r["sample"], "seed": r["seed"], "kind": r["kind"],
                    "verification": v, "length_ratio": round(len(ids) / max(1, orig["n_tokens"]), 4)}
            break
        chosen[iid] = resp or {"status": "unresolved", "reason": "no continuation the verifier refuses"}
        chosen[iid]["attempts"] = tried
    return chosen


def generate_vllm(model_dir: str, reqs: list[dict], dec: dict) -> dict[tuple, list[int]]:     # pragma: no cover
    """The pod's generation (vLLM, token-in / token-out): one sample per request at its own seed."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    p = dec["params"]["sampling"]
    llm = LLM(model=model_dir, dtype="bfloat16", seed=0, enable_prefix_caching=True)
    sps = [SamplingParams(temperature=float(p["temperature"]), top_p=float(p["top_p"]), top_k=int(p["top_k"]),
                          min_p=float(p["min_p"]), repetition_penalty=float(p["repetition_penalty"]),
                          max_tokens=int(r["max_tokens"]), seed=int(r["seed"]), stop_token_ids=[IM_END_ID],
                          skip_special_tokens=False) for r in reqs]
    outs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_ids"]) for r in reqs], sps)
    res = {}
    for r, o in zip(reqs, outs):
        ids = list(o.outputs[0].token_ids)
        res[(r["item_id"], r["candidate"], r["sample"])] = ids
    return res


def write_requests(path: Path, reqs: list[dict], dec: dict) -> dict:
    body = "".join(canonical(r) + "\n" for r in reqs).encode()
    Path(path).write_bytes(body)
    return {"path": str(Path(path)), "sha256": sha256_bytes(body), "n_requests": len(reqs),
            "n_items": len({r["item_id"] for r in reqs}), "decoder": dec,
            "prompt_tokens": sum(len(r["prompt_ids"]) for r in reqs),
            "max_new_tokens": sum(r["max_tokens"] for r in reqs)}
