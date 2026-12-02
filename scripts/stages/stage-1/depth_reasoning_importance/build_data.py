#!/usr/bin/env python3
"""Build P1's probe data and its frozen forward materialization ($0, dev box, CPU).

    PYTHONPATH=src:scripts .venv/bin/python scripts/stages/stage-1/depth_reasoning_importance/build_data.py \\
        {write|check}

From `probes.py` (the generators and verifiers) and the design (`configs/stages/stage-1/depth_reasoning_importance/
design.json :: data`), it writes under the design's data directory (``data/stages/stage-1/depth_reasoning_importance/
p1_probes_v2/``; ``p1_probes_v1/`` is the first readout, kept as attempt 3's evidence):

* ``problems.jsonl`` -- every problem: type, template family, state, the decision, the correct and incorrect
  candidates, the incorrect candidate's mechanism, the generation seed and the verifier's result;
* ``items.jsonl`` -- every scoring item: the problem's two orders (correct at A, correct at B), rendered with the
  teacher's own tokenizer and chat template in NON-thinking mode (`enable_thinking=False`: a direct-decision proxy)
  as a COMPLETE turn -- the generation prompt, the answer prefix ``The correct option is``, the correct label
  (`` A`` / `` B``), ``.`` and ``<|im_end|>\\n`` -- its token ids, the decision position (the prefix's last token,
  whose next token is the item's own label), the label token ids and the pass it is read in;
* ``manifest.json`` -- counts, file hashes, the tokenizer's file hashes, the packing of every (set, pass) and its
  identity, the per-item scoring positions inside the packed rows, and the isolation checks.

The two orders of one problem are read in DIFFERENT passes (each pass holds every problem of its set once, half of
them with the correct candidate at A), so a problem's twin -- the only item whose answer would reveal its own -- is
never in its context, and the decision position precedes the item's own label. Items are complete conversations,
as Stage 1's packed calibration items are: an earlier item's label is visible to later items of its row (another
problem, its label assigned by hash, balanced within each pass). The first readout (``p1_probes_v1``: the item ended
at the empty think block, no answer anywhere) was invalid: the teacher's top-1 there was ``</think>`` for 899 of
1,024 decisions and P(A) + P(B) averaged 0.019 (design :: amendments, whose text says 0.017 in error).
``check`` rebuilds everything in memory and refuses unless the committed files are byte-identical.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_reasoning_importance import probes as P  # noqa: E402

DESIGN = REPO / "configs/stages/stage-1/depth_reasoning_importance/design.json"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
LABELS = ("A", "B")
ITEMS_VERSION = "p1_items@v2"
ANSWER_PREFIX = "The correct option is"
LABEL_TEXT = {"A": " A", "B": " B"}
END = ".<|im_end|>\n"


def out_dir() -> Path:
    return REPO / design()["data"]["dir"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def design() -> dict:
    return json.loads(DESIGN.read_text())


def tokenizer_dir(d: dict) -> Path:
    t = d["teacher"]
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(t["model"], revision=t["revision"], allow_patterns=list(TOKENIZER_FILES),
                                  local_files_only=True))


def load_tokenizer(path: Path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path))


def generation_prompt(tok, text: str) -> str:
    """The teacher's own chat template, one user turn, the generation prompt, NON-thinking mode."""
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def render_item(tok, text: str, label: str) -> tuple[list[int], int]:
    """``(ids, decision_position)``: the complete turn -- the generation prompt, the answer prefix, the correct
    label, ``.<|im_end|>\\n`` -- tokenized as ONE string, and the position of the prefix's last token. Refuses unless
    the prefix tokenizes as a prefix of the whole and the next token is the label's single token."""
    gen = generation_prompt(tok, text)
    ids = tok(gen + ANSWER_PREFIX + LABEL_TEXT[label] + END, add_special_tokens=False)["input_ids"]
    pre = tok(gen + ANSWER_PREFIX, add_special_tokens=False)["input_ids"]
    lab = label_ids(tok)[label]
    if ids[: len(pre)] != pre or ids[len(pre)] != lab:
        raise SystemExit(f"the answer prefix and label do not tokenize at a clean boundary: {ids[len(pre) - 3:]}")
    if not gen.endswith("<think>\n\n</think>\n\n"):
        raise SystemExit("the generation prompt does not end in the non-thinking empty think block")
    return ids, len(pre) - 1


def render_ids(tok, text: str, label: str) -> list[int]:
    return render_item(tok, text, label)[0]


def label_ids(tok) -> dict[str, int]:
    out = {}
    for lab in LABELS:
        ids = tok(LABEL_TEXT[lab], add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise SystemExit(f"label {LABEL_TEXT[lab]!r} is not one token: {ids}")
        out[lab] = ids[0]
    return out


def assign_passes(problems: list[dict]) -> dict[str, dict[str, int]]:
    """Which pass reads each order: within a family, problems sorted by sha256(problem_id) alternate, so each pass
    holds every problem once and half of them with the correct candidate at A."""
    out = {}
    by_family: dict[str, list[dict]] = {}
    for p in problems:
        by_family.setdefault(p["family_id"], []).append(p)
    for fam, ps in by_family.items():
        for k, p in enumerate(sorted(ps, key=lambda q: sha256_bytes(q["problem_id"].encode()))):
            a_pass = k % 2
            out[p["problem_id"]] = {"A": a_pass, "B": 1 - a_pass}
    return out


def build(d: dict | None = None) -> dict[str, bytes]:
    """Every file, as bytes (nothing written)."""
    d = d or design()
    dd = d["data"]
    problems = []
    for fam_id, fam in P.FAMILIES.items():
        problems += P.generate_family(fam_id, int(dd["problems_per_family"]), int(dd["seed"]))
    ids_seen = Counter(p["problem_id"] for p in problems)
    if any(c > 1 for c in ids_seen.values()):
        raise SystemExit("a problem id repeats across families")
    tdir = tokenizer_dir(d)
    tok = load_tokenizer(tdir)
    labs = label_ids(tok)
    passes = assign_passes(problems)
    items = []
    for p in problems:
        for lab in LABELS:
            text = P.render(p, lab)
            ids, dec = render_item(tok, text, lab)
            other = "B" if lab == "A" else "A"
            items.append({"item_id": f"{p['problem_id']}|{lab}", "problem_id": p["problem_id"],
                          "group_id": p["group_id"], "family_id": p["family_id"], "dimension": p["dimension"],
                          "split": p["split"], "correct_label": lab, "pass": passes[p["problem_id"]][lab],
                          "prompt_text": text, "n_tokens": len(ids), "decision_position": dec,
                          "positive_token_id": labs[lab], "negative_token_id": labs[other], "input_ids": ids})
    materialization = materialize(items, d)
    iso = isolation(problems, items, tok)
    prob_bytes = "".join(json.dumps(p, sort_keys=True) + "\n" for p in problems).encode()
    item_bytes = "".join(json.dumps(i, sort_keys=True) + "\n" for i in items).encode()
    t = d["teacher"]
    manifest = {
        "schema": "aadistill.stage1.depth_reasoning_importance.probe_data/v1",
        "data_version": P.DATA_VERSION, "items_version": ITEMS_VERSION, "authorizes": "nothing",
        "generator": {"code": "scripts/stages/stage-1/depth_reasoning_importance/probes.py",
                      "seed": int(dd["seed"]), "problems_per_family": int(dd["problems_per_family"]),
                      "families": {f.family_id: {"dimension": f.dimension, "split": f.split, "template": f.template}
                                   for f in P.FAMILIES.values()},
                      "per_family": {f: next(p["family_generation"] for p in problems if p["family_id"] == f)
                                     for f in P.FAMILIES}},
        "counts": {"problems": len(problems), "items": len(items),
                   "by_split": dict(Counter(p["split"] for p in problems)),
                   "by_split_dimension": {s: dict(Counter(p["dimension"] for p in problems if p["split"] == s))
                                          for s in ("measurement", "validation")},
                   "mechanisms": dict(Counter(f"{p['family_id']}:{p['mechanism']}" for p in problems)),
                   "correct_label_by_split_pass": {f"{s}|{k}": dict(Counter(i["correct_label"] for i in items
                                                                           if i["split"] == s and i["pass"] == k))
                                                   for s in ("measurement", "validation") for k in (0, 1)},
                   "tokens_before_packing": {s: sum(i["n_tokens"] for i in items if i["split"] == s)
                                             for s in ("measurement", "validation")}},
        "verifier": {"all_ok": all(p["verifier"]["ok"] for p in problems),
                     "rejected_during_generation": {f: next(p["family_generation"] for p in problems
                                                            if p["family_id"] == f)["rejected_by_verifier_or_equal_candidates"]
                                                    for f in P.FAMILIES}},
        "teacher": {"model": t["model"], "revision": t["revision"],
                    "tokenizer_files_sha256": {f: sha256_bytes((tdir / f).read_bytes()) for f in TOKENIZER_FILES}},
        "prompt_protocol": {"chat_template": "the teacher's tokenizer_config.json template, one user turn, "
                                             "add_generation_prompt=True, enable_thinking=False, then the assistant "
                                             "text 'The correct option is <label>.' and '<|im_end|>\\n': a complete "
                                             "turn, tokenized as one string",
                            "proxy": "direct-decision proxy: the non-thinking mode's forced choice after the answer "
                                     "prefix, NOT the thinking mode's reasoning",
                            "instruction": P.INSTRUCTION, "answer_prefix": ANSWER_PREFIX,
                            "label_token_ids": labs, "label_text": LABEL_TEXT,
                            "decision_position": "the answer prefix's last token (' is'); the margin is "
                                                 "logit(correct label) - logit(other label) of the next-token "
                                                 "distribution read there; the item's own label is the next token"},
        "files": {"problems.jsonl": sha256_bytes(prob_bytes), "items.jsonl": sha256_bytes(item_bytes)},
        "materialization": materialization,
        "isolation": iso,
    }
    man_bytes = (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode()
    return {"problems.jsonl": prob_bytes, "items.jsonl": item_bytes, "manifest.json": man_bytes}


def materialize(items: list[dict], d: dict) -> dict:
    """The frozen packing of each (set, pass): Stage 1's rule (random shuffle -> sequential packing -> truncation ->
    standard causal attention, continuous positions) through the core `ForwardContext`. Records, per item, the row
    and in-row position of its decision token, and checks the scoring positions."""
    import torch
    from aadistill.initialization.calibration.packing import ForwardContext
    fc_raw = d["forward_context"]
    fc = ForwardContext(sequence_length=int(fc_raw["sequence_length"]), shuffle_seed=int(fc_raw["shuffle_seed"]))
    if fc.as_dict() != fc_raw:
        raise SystemExit(f"the design's forward context {fc_raw} is not the core's {fc.as_dict()}")
    out = {"forward_context": fc.as_dict(), "context_hash": fc.context_hash, "passes": {}}
    for split in ("measurement", "validation"):
        for k in (0, 1):
            sub = [i for i in items if i["split"] == split and i["pass"] == k]
            views = [{"item_id": i["item_id"], "input_ids": torch.tensor([i["input_ids"]])} for i in sub]
            plan = fc.plan(views)
            report = fc.report(views)
            rows, decisions = [], {}
            for r, seq in enumerate(plan):
                at, row_items = 0, []
                for pl in seq:
                    it = sub[pl.index]
                    row_items.append([it["item_id"], pl.tokens, pl.final])
                    if pl.final:
                        if pl.tokens != it["n_tokens"]:
                            raise SystemExit(f"{it['item_id']}: its final placement holds {pl.tokens} of "
                                             f"{it['n_tokens']} tokens")
                        decisions[it["item_id"]] = [r, at + it["decision_position"]]
                    elif pl.tokens >= it["n_tokens"]:
                        raise SystemExit(f"{it['item_id']}: a fragment holds the whole item")
                    at += pl.tokens
                rows.append(row_items)
                problems_in_row = Counter(x[0].split("|")[0] for x in row_items)
                if any(c > 1 for c in problems_in_row.values()):
                    raise SystemExit(f"{split} pass {k} row {r}: a problem appears twice in one row")
            if sorted(decisions) != sorted(i["item_id"] for i in sub):
                raise SystemExit(f"{split} pass {k}: not every item has exactly one scored decision")
            #: each decision position holds the item's own answer-prefix token and the next token of the row is the
            #: item's OWN label (no other item's token, nothing of it before the decision)
            for r, seq in enumerate(plan):
                row_ids = [t for pl in seq for t in sub[pl.index]["input_ids"][: pl.tokens]]
                for pl in seq:
                    it = sub[pl.index]
                    if pl.final and decisions[it["item_id"]][0] == r:
                        pos = decisions[it["item_id"]][1]
                        if (pos + 1 >= len(row_ids) or row_ids[pos] != it["input_ids"][it["decision_position"]]
                                or row_ids[pos + 1] != it["positive_token_id"]):
                            raise SystemExit(f"{it['item_id']}: the decision position does not precede its own label")
            ident = fc.packing_identity(views)
            out["passes"][f"{split}|{k}"] = {"items": len(sub), "rows": rows, "decisions": decisions,
                                            "report": report, "packing_identity": ident}
    return out


def isolation(problems: list[dict], items: list[dict], tok) -> dict:
    """Prompt-key disjointness from eval-set-1's held-out units (`shared.eval_sets.require_disjoint`), and word
    8-gram overlap of every problem's CONTENT (context, decision, candidates; the fixed instruction line excluded)
    with eval-set-1's prompts and the calibration and state-evaluation items the Stage-1 forward baseline reads."""
    from shared import eval_sets as ES
    rep = ES.require_disjoint([{"prompt_text": i["prompt_text"]} for i in items])
    held_overlap = [x for x in rep.get("pairs", []) if "candidate" in (x.get("a"), x.get("b"))]

    def grams(text: str, n: int = 8) -> set:
        w = text.split()
        return {" ".join(w[j:j + n]) for j in range(len(w) - n + 1)}
    ref: dict[str, set] = {}
    n_ref = Counter()
    for unit, rows in ES.component_items().items():
        for r in rows:
            ref.setdefault(f"eval-set-1/{unit}", set()).update(grams(ES.prompt_text(r)))
            n_ref[f"eval-set-1/{unit}"] += 1
    for rel in ("artifacts/stages/stage-2/teacher_modes/calibration_v3/calib.hybrid_d4_base.v2.items.jsonl",
                "artifacts/stages/stage-2/teacher_modes/calibration_v3/calib.hybrid_d4_rh.v2.items.jsonl"):
        p = REPO / rel
        if not p.is_file():
            raise SystemExit(f"{rel}: the calibration items are not on this machine to check against")
        for line in p.open():
            r = json.loads(line)
            ref.setdefault(Path(rel).name, set()).update(grams(tok.decode(r["ids"])))
            n_ref[Path(rel).name] += 1
    se = REPO / "artifacts/stages/stage-2/teacher_modes/state_eval_hybrid_v3"
    for f in sorted(se.glob("*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            ids = r.get("ids") or r.get("input_ids")
            if ids:
                ref.setdefault(f"state_eval_hybrid_v3/{f.name}", set()).update(grams(tok.decode(ids)))
                n_ref[f"state_eval_hybrid_v3/{f.name}"] += 1
    if not n_ref.get("state_eval_hybrid_v3/items.jsonl"):
        raise SystemExit("the state-evaluation suite is not on this machine to check against")
    hits = {}
    for p in problems:
        content = "\n".join((p["context"], p["decision"], p["correct"], p["incorrect"]))
        g = grams(content)
        by = {name: sorted(g & s) for name, s in ref.items() if g & s}
        if by:
            hits[p["problem_id"]] = {"of": len(g), "by_reference": {k: {"shared_8grams": len(v), "examples": v[:3]}
                                                                     for k, v in by.items()}}
    return {"eval_set_1_held_out_prompt_keys": held_overlap,
            "eval_set_1_disjoint_checked": rep.get("checked") is not None,
            "ngram_reference_items": dict(n_ref), "ngram": "word 8-grams of each problem's content",
            "problems_with_any_shared_8gram": len(hits), "shared": hits}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "check"
    files = build()
    OUT = out_dir()
    if cmd == "write":
        OUT.mkdir(parents=True, exist_ok=True)
        for name, b in files.items():
            (OUT / name).write_bytes(b)
        print(json.dumps({n: sha256_bytes(b) for n, b in files.items()}, indent=1))
        return 0
    bad = [n for n, b in files.items() if not (OUT / n).is_file() or (OUT / n).read_bytes() != b]
    print("OK: the committed probe data is the build" if not bad else f"DIFFERS: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
