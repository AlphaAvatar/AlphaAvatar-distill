"""The teacher generation depth_margin_selection still needs: frozen requests, and the verified choice among outputs.

Two kinds of request, one file (``requests_v1``), each with a stable ``request_id``:

* ``positive_resample`` -- for every turn whose original response is not ``correct`` (`pairs`): a fresh sample of
  the same teacher on the turn's own prompt ids, ``RESAMPLES`` seeds, the original allowance (``pairs.allowance``).
  The first sample (seed order) that ends naturally and whose class is ``correct`` becomes the DERIVED positive.
* ``continuation`` -- for every injection plan (`pairs.injection_plan`, `thinking_call_plan`, `forced_call_plan`):
  the prompt, the response's tokens before the candidate point and the injected tokens, ``SAMPLES`` seeds, the
  allowance minus the fixed tokens. The first continuation -- candidates in plan order, then seeds -- that ends
  naturally and whose OWN class is ``wrong`` becomes the negative; a continuation whose class is correct (the
  teacher corrected the edit), unverifiable or a format failure is recorded and passed over. Nothing is chosen by
  its log-probability or its length.

The decoder is the one the original traces were generated with (``nucleus_v1``). Seeds are derived from the
request's identity (`seed_of`), never from its position, so a resumed generation draws the same samples.

Round 2 (``round2_requests``): a turn whose derived positive exists but whose original response is neither correct
nor shown wrong gets its negative from the derived positive -- deterministically on the dev box (QA answer span)
or by a second, small generation round (an injection plan on the derived positive). The pod's driver
(`gen_driver`) generates; every verdict is reached here, on the dev box, with the tasks' own verifiers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from stages.depth_margin_selection.common import REPO, DMSError, canonical, sha256_bytes, sha256_file

DECODER = REPO / "configs/shared/evaluation/decoding/nucleus_v1.json"
DECODER_SHA256_PREFIX = "912214c6"
SAMPLES = 4                    #: per continuation candidate
RESAMPLES = 16                 #: per derived positive (the non-thinking grid family is 4/20 correct at the original)
IM_END_ID = 151645
SCHEMA = "aadistill.stage1.depth_margin_selection.generation_requests/v1"
#: the frozen request file lives outside git (its manifest and sha256 are tracked)
REQUESTS_DIR = REPO / "artifacts/stages/stage-1/depth_margin_selection/requests_v3"
MANIFEST = REPO / "data/stages/stage-1/depth_margin_selection/pairs_v3/requests_manifest.json"


def seed_of(kind: str, item_id: str, candidate: int, sample: int) -> int:
    return int(hashlib.sha256(f"dms_generation@v1|{kind}|{item_id}|{candidate}|{sample}".encode()).hexdigest()[:8], 16)


def request_id(kind: str, item_id: str, candidate: int, sample: int) -> str:
    return hashlib.sha256(f"{kind}|{item_id}|{candidate}|{sample}".encode()).hexdigest()[:20]


def decoder() -> dict:
    if not sha256_file(DECODER).startswith(DECODER_SHA256_PREFIX):
        raise DMSError(f"{DECODER} is not nucleus_v1")
    d = json.loads(DECODER.read_text())
    return {"path": str(DECODER.relative_to(REPO)), "sha256": sha256_file(DECODER), "sampling": d["sampling"]}


def _req(kind, iid, ci, s, prompt, fixed, allow, extra=None) -> dict:
    return {"request_id": request_id(kind, iid, ci, s), "kind": kind, "item_id": iid, "candidate": ci, "sample": s,
            "seed": seed_of(kind, iid, ci, s), "prompt_ids": list(prompt) + list(fixed), "fixed_response": list(fixed),
            "max_tokens": int(allow) - len(fixed), **(extra or {})}


def requests(pairs: dict[str, dict], items_by_id: dict[str, dict]) -> list[dict]:
    """Round 1: every derived positive's resamples and every plan's continuations, in item order."""
    out = []
    for iid in sorted(pairs):
        p, it = pairs[iid], items_by_id[iid]
        a = p["response"]["start"]
        prompt, resp = it["ids"][:a], it["ids"][a:]
        if p["positive"]["source"] == "derived" and p["positive"]["status"] == "needs_generation":
            for s in range(RESAMPLES):
                out.append(_req("positive_resample", iid, 0, s, prompt, [], p["allowance"]))
        neg = p["negative"]
        if neg["status"] == "needs_generation":
            for ci, c in enumerate(neg["candidates"]):
                fixed = resp[:c["prefix_tokens"]] + list(c["inserted"])
                if p["allowance"] - len(fixed) <= 0:
                    continue
                for s in range(SAMPLES):
                    out.append(_req("continuation", iid, ci, s, prompt, fixed, p["allowance"],
                                    {"candidate_kind": c["kind"], "contrast": c["contrast"]}))
    ids = [r["request_id"] for r in out]
    if len(set(ids)) != len(ids):
        raise DMSError("two requests share an id")
    return out


#: round 3 (`resample_requests`): the derived-positive gaps left after every existing output was read (dms_verify@v5)
TIER_A_SAMPLES = 16             #: a turn never resampled: sample indices 0-15, as round 1
TIER_B_EXTRA = 32               #: a turn whose 16 round-1 resamples were all read and none is correct: at most 32 more
REQUESTS_DIR_V5 = REPO / "artifacts/stages/stage-1/depth_margin_selection/requests_v5"
MANIFEST_V5 = REPO / "data/stages/stage-1/depth_margin_selection/pairs_v5/requests_manifest.json"


def resample_requests(rows: dict[str, dict], items_by_id: dict[str, dict], prior: list[dict]) -> list[dict]:
    """The positive resamples a candidate still needs, never repeating a request: every turn whose derived positive is
    not verified gets ``positive_resample`` requests on its own prompt ids with its original allowance -- tier A (no
    earlier resample) at sample indices 0-15, tier B (exactly 16 earlier resamples, every one read and none correct)
    at 16-47. The seed is derived from (kind, item, candidate, sample index) as in round 1 (`seed_of`), so a new
    sample index is a new seed; any request id, (item, sample index) or seed an earlier round holds is refused."""
    done: dict[str, set] = {}
    for q in prior:
        if q["kind"] == "positive_resample":
            done.setdefault(q["item_id"], set()).add(int(q["sample"]))
    out = []
    for iid in sorted(rows):
        r = rows[iid]
        if r["positive"]["source"] != "derived" or r["positive"]["status"] == "verified":
            continue
        had = done.get(iid, set())
        if not had:
            tier, samples = "A", range(TIER_A_SAMPLES)
        elif had == set(range(RESAMPLES)) and len(r["positive"].get("attempts") or []) == RESAMPLES:
            tier, samples = "B", range(RESAMPLES, RESAMPLES + TIER_B_EXTRA)
        else:
            raise DMSError(f"{iid}: {len(had)} earlier resamples, not the 0 or 16 the tiers define")
        it = items_by_id[iid]
        a = r["response"]["start"]
        for s in samples:
            out.append(_req("positive_resample", iid, 0, s, it["ids"][:a], [], r["allowance"], {"tier": tier}))
    old_ids = {q["request_id"] for q in prior}
    old_seeds = {(q["item_id"], q["seed"]) for q in prior}
    old_samples = {(q["item_id"], q["kind"], q["candidate"], q["sample"]) for q in prior}
    for q in out:
        if (q["request_id"] in old_ids or (q["item_id"], q["seed"]) in old_seeds
                or (q["item_id"], q["kind"], q["candidate"], q["sample"]) in old_samples):
            raise DMSError(f"{q['item_id']} sample {q['sample']}: an earlier round already holds this request")
    if len({q["request_id"] for q in out}) != len(out):
        raise DMSError("two new requests share an id")
    return out


def body(reqs: list[dict]) -> bytes:
    return "".join(canonical(r) + "\n" for r in reqs).encode()


def write(reqs: list[dict], path: Path, *, round_: int) -> dict:
    b = body(reqs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b)
    by = {}
    for r in reqs:
        k = r["kind"]
        by.setdefault(k, {"requests": 0, "items": set(), "prompt_tokens": 0, "max_new_tokens": 0})
        by[k]["requests"] += 1
        by[k]["items"].add(r["item_id"])
        by[k]["prompt_tokens"] += len(r["prompt_ids"])
        by[k]["max_new_tokens"] += r["max_tokens"]
    return {"round": round_, "path": str(path.relative_to(REPO)), "sha256": sha256_bytes(b), "bytes": len(b),
            "n_requests": len(reqs), "by_kind": {k: {**v, "items": len(v["items"])} for k, v in by.items()}}


def read(path: Path, sha256: str) -> list[dict]:
    b = Path(path).read_bytes()
    if sha256_bytes(b) != sha256:
        raise DMSError(f"{path} is not the frozen request file {sha256[:12]}")
    return [json.loads(x) for x in b.decode().splitlines() if x]


# ---- the verified choice (dev box) -----------------------------------------------------------------------------

def choose(pairs: dict[str, dict], reqs: list[dict], outputs: dict[str, list[int]], classify) -> dict:
    """item_id -> ``{"positive": ..., "negative": ...}`` for the generated parts, from ``outputs[request_id]`` (the
    generated ids). ``classify(item_id, kind, request, ids)`` is the turn's dms_verify@v3 class of the full response
    (fixed tokens + continuation). A missing output is recorded as missing: never a choice."""
    by: dict[tuple[str, str], list[dict]] = {}
    for r in reqs:
        by.setdefault((r["item_id"], r["kind"]), []).append(r)
    out: dict[str, dict] = {}
    for (iid, kind), rs in sorted(by.items()):
        want = "correct" if kind == "positive_resample" else "wrong"
        tried, chosen = [], None
        for r in sorted(rs, key=lambda x: (x["candidate"], x["sample"])):
            gen = outputs.get(r["request_id"])
            if gen is None:
                tried.append({"request_id": r["request_id"], "outcome": "missing"})
                continue
            ids = list(r["fixed_response"]) + list(gen)
            if not ids or ids[-1] != IM_END_ID:
                tried.append({"request_id": r["request_id"], "outcome": "not_natural"})
                continue
            v = classify(iid, kind, r, ids)
            tried.append({"request_id": r["request_id"], "outcome": v["class"]})
            if v["class"] == want:
                chosen = {"status": "built", "tokens": ids, "request_id": r["request_id"], "seed": r["seed"],
                          "candidate": r["candidate"], "sample": r["sample"], "verdict": v,
                          **({"contrast": r.get("contrast"), "candidate_kind": r.get("candidate_kind")}
                             if kind != "positive_resample" else {})}
                break
        side = "positive" if kind == "positive_resample" else "negative"
        out.setdefault(iid, {})[side] = (chosen or {"status": "unresolved",
                                                    "reason": f"no generated response is {want}"}) | {"attempts": tried}
    return out
