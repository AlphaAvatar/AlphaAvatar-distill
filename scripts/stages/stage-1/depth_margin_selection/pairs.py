"""Positive verification and negative construction for every turn of D's calibration profile (CPU, $0).

    PYTHONPATH=src:scripts .venv/bin/python scripts/stages/stage-1/depth_margin_selection/pairs.py write|check

For each of the 558 turns of ``calib.hybrid_d4_base@v2`` (the file D's DEPTH search read, verified by sha256) this
records, without changing the original file:

* **the positive**: the stored teacher response, checked by the task's own verifier (fluid families: the stage-0
  battery's ``score_static`` under scoring protocol v2; code: ``generation_adapter.external_answer``; gsm8k /
  openmath / squad_v2 / hotpot: ``aadistill.data.verify.verify_answer_key``; tool turns: ``tool_episodes.verify``
  on the whole episode and, for a call turn, its step gold or recorded execution). A response that does not pass is
  recorded as such, never replaced or dropped.
* **the negative**, by one of these mechanisms (``negative.mechanism``):
  - ``answer_span`` -- a non-thinking QA answer with no derivation before it: every occurrence of the gold span is
    replaced by one distractor of the same shape taken from the supplied passage (one evidence-use error);
  - ``tool_argument`` -- a non-thinking tool call: one numeric or enumerated argument changed (one tool-decision
    error), refused by the step gold (Pivot) or by the recorded execution (Toucan) and not itself a recorded call;
  - ``evidence_value`` -- a tool answer turn: one number copied from a recorded tool response changed everywhere in
    the answer, checked against those responses;
  - ``injection_continuation`` -- every response with a visible derivation (all thinking turns; non-thinking fluid,
    code and math): the answer's FIRST appearance is replaced by a pre-verified wrong value and the same teacher
    continues from there under the original decoding; the continuation is accepted only if the task's verifier
    refuses its final answer. This needs the teacher on a GPU and is recorded here as a plan
    (``status: needs_generation``), not as a negative.
  Anything else is ``unresolved`` with its reason. Nothing here uses eval-set-1.

Written: ``data/stages/stage-1/depth_margin_selection/pairs_v1/{pairs.jsonl, manifest.json}``.
"""
from __future__ import annotations

import collections
import copy
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_margin_selection.common import REPO, DMSError, canonical, rel, sha256_bytes, sha256_file  # noqa: E402

PAIRS_VERSION = "dms_pairs@v1"
ITEMS = REPO / "artifacts/stages/stage-2/teacher_modes/calibration_v3/calib.hybrid_d4_base.v2.items.jsonl"
ITEMS_SHA256 = "c335032d9bf497724489d646713810492512c50da545e57817734f9e59893a7e"
TOKENIZER_DIR = Path.home() / (".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/"
                               "1cfa9a7208912126459214e8b04321603b3df60c")
FLUID_TASKS = REPO / "data/stages/stage-0/calibration_volume/tasks/calibration_v2.jsonl"
CODE_TASKS = REPO / "data/stages/stage-2/teacher_modes/tasks/calibration_code_v1.jsonl"
SUPPORT_GOLD = [REPO / f"data/stages/stage-2/stage2_v1/train/{n}.jsonl"
                for n in ("code_math", "rag_evidence", "multihop_qa")]
TOOL_TASKS = REPO / "data/stages/stage-2/teacher_modes/tool_pool_v1/calibration.tasks.jsonl"
SEALED = (".scratch/research_a/*/store/generation/cal_H-*_pass0_cal_g0.part*.jsonl",
          ".scratch/research_a/*/store/generation/s00*_pass0_*.part*.jsonl",
          ".scratch/research_a/*/store/inputs_generation/c00*_pass0_*.part*.jsonl")
OUT = REPO / "data/stages/stage-1/depth_margin_selection/pairs_v1"
#: the agent's reading of the QA positives the span rule refuses (for review; never overrides the verifier's field)
ADJ = json.loads((OUT / "adjudication.json").read_text())
THINK_CLOSE = "</think>"
IM_END = "<|im_end|>"
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _imports():
    from aadistill.data.tool_calls import parse_tool_calls
    from aadistill.data.verify import verify_answer_key
    from stages.calibration_volume import score_battery as SB
    from stages.reasoning_data import generation_adapter as GA
    from stages.teacher_modes import tool_episodes as TE
    return SB, GA, TE, verify_answer_key, parse_tool_calls


def load_items() -> list[dict]:
    if sha256_file(ITEMS) != ITEMS_SHA256:
        raise DMSError(f"{rel(ITEMS)} is not the calibration file D's DEPTH search read")
    return [json.loads(line) for line in ITEMS.open()]


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))


def category(it: dict) -> str:
    st = it["subtype"].split("|")[0]
    if st.startswith("tool_calling"):
        return "tool"
    return {"code": "code", "gsm8k": "math", "openmath": "math", "multihop_qa": "qa",
            "rag_evidence": "qa"}.get(st, "fluid")


# ---- sources -------------------------------------------------------------------------------------------------

def sealed_records(items: list[dict]) -> tuple[dict, dict]:
    """item_id -> the sealed generation record that produced the turn (exact prompt + output ids), and the files
    read with their sha256."""
    def h(ids):
        return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()
    want = {h(it["ids"]): it["item_id"] for it in items if it["source"] == "hybrid_teacher_native"}
    found, files = {}, {}
    for pat in SEALED:
        for p in sorted(glob.glob(str(REPO / pat))):
            files[rel(Path(p))] = sha256_file(Path(p))
            for line in open(p):
                rec = json.loads(line)
                t = rec["turns"][0]
                k = h(list(t.get("prompt_token_ids") or []) + list(t.get("output_token_ids") or []))
                if k in want and want[k] not in found:
                    found[want[k]] = rec
    return found, files


def gold_tables() -> dict:
    g = {"fluid": {}, "code": {}, "support": {}, "tool": {}}
    for line in FLUID_TASKS.open():
        r = json.loads(line)
        g["fluid"][r["task_id"]] = r
    for line in CODE_TASKS.open():
        r = json.loads(line)
        g["code"][r["task_id"]] = r
    for p in SUPPORT_GOLD:
        for line in p.open():
            r = json.loads(line)
            g["support"][r["id"]] = r
    for line in TOOL_TASKS.open():
        r = json.loads(line)
        g["tool"][r["task_id"]] = r
    return g


def source_files() -> dict:
    return {rel(p): sha256_file(p) for p in [ITEMS, FLUID_TASKS, CODE_TASKS, *SUPPORT_GOLD, TOOL_TASKS]} | \
        {f"tokenizer:{n}": sha256_file(TOKENIZER_DIR / n) for n in ("tokenizer.json", "tokenizer_config.json")}


# ---- verification ----------------------------------------------------------------------------------------------

def _turn(rec: dict, raw: str, out_ids: list[int], GA) -> dict:
    """A copy of the record's turn carrying another response: raw text, output ids and the split answer."""
    t = copy.deepcopy(rec["turns"][0])
    t["raw"] = raw
    t["output_token_ids"] = list(out_ids)
    t["generated_tokens"] = len(out_ids)
    parts = GA.split_turn(t)
    t["answer"] = parts[1] if parts else ""
    return t


def check_static(cat: str, it: dict, rec: dict, raw: str, out_ids: list[int], gold: dict) -> dict:
    """The task's own verdict on a response of a non-tool turn: {"ok", "reason", "extracted"}."""
    SB, GA, _TE, verify_answer_key, _ = _imports()
    t = _turn(rec, raw, out_ids, GA)
    uid = it["unit_id"].split("|")[0]
    if cat == "fluid":
        s = SB.score_static(gold["fluid"][uid], {**rec, "turns": [t]}, "v2")
        return {"ok": bool(s["answer_correct"]), "reason": s["reason"], "extracted": s.get("extracted"),
                "verifier": "score_battery.score_static@v2"}
    parts = GA.split_turn(t)
    answer = parts[1] if parts else ""
    if cat == "code":
        c = GA.external_answer(gold["code"][uid], answer)
        return {"ok": c.state == "correct", "reason": c.reason, "verifier": "generation_adapter.external_answer"}
    src = gold["support"][uid]
    sample = {"group": src["group"], "source": src["source"],
              "messages": [{"role": "assistant", "content": src["messages"][-1]["content"]}]}
    ok, why = verify_answer_key(sample, answer)
    return {"ok": bool(ok), "reason": why, "verifier": "aadistill.data.verify.verify_answer_key"}


# ---- wrong values ----------------------------------------------------------------------------------------------

def _bump(m: re.Match) -> str:
    s = m.group(0)
    if "." in s:
        a, b = s.split(".")
        return f"{a}.{(int(b) + 1) % (10 ** len(b)):0{len(b)}d}" if int(b) + 1 < 10 ** len(b) else f"{int(a) + 1}.{b}"
    return str(int(s) + 1)


def wrong_values(value: str) -> list[str]:
    """Minimal surface edits of an answer value, in a fixed order: the last number + 1, the first number + 1, two
    adjacent distinct elements swapped, one character changed. The caller keeps the first one its verifier
    refuses."""
    out = []
    nums = list(NUM.finditer(value))
    if nums:
        for m in (nums[-1], nums[0]):
            v = value[:m.start()] + _bump(m) + value[m.end():]
            if v not in out:
                out.append(v)
    parts = re.split(r"(\s*[,;]\s*|\s+)", value)
    elems = [i for i in range(0, len(parts), 2) if parts[i]]
    for a, b in zip(elems, elems[1:]):
        if parts[a] != parts[b]:
            q = list(parts)
            q[a], q[b] = q[b], q[a]
            out.append("".join(q))
            break
    letters = [i for i, ch in enumerate(value) if ch.isalpha()]
    if letters:
        i = letters[-1]
        ch = value[i]
        rep = "b" if ch.lower() == "a" else "a"
        out.append(value[:i] + (rep.upper() if ch.isupper() else rep) + value[i + 1:])
    return [v for v in out if v != value]


# ---- token surgery ---------------------------------------------------------------------------------------------

def token_prefix(tok, out_ids: list[int], offset: int) -> tuple[int, str]:
    """The largest k with decode(out_ids[:k]) a prefix of the response text up to ``offset`` characters; that text."""
    k, text = 0, ""
    lo, hi = 0, len(out_ids)
    full = tok.decode(out_ids, skip_special_tokens=False)
    target = full[:offset]
    while lo < hi:                                  #: decode is monotone in k for these responses
        mid = (lo + hi + 1) // 2
        d = tok.decode(out_ids[:mid], skip_special_tokens=False)
        if target.startswith(d):
            lo = mid
        else:
            hi = mid - 1
    k = lo
    text = tok.decode(out_ids[:k], skip_special_tokens=False)
    return k, text


def respliced(tok, out_ids: list[int], new_text: str, first_change: int) -> tuple[list[int], int]:
    """Negative ids: the original tokens before the first changed character, then the changed text re-tokenised.
    Returns the ids and the first token index where they differ from ``out_ids``."""
    k, head = token_prefix(tok, out_ids, first_change)
    tail = tok.encode(new_text[len(head):], add_special_tokens=False)
    neg = list(out_ids[:k]) + tail
    d = next((i for i, (a, b) in enumerate(zip(out_ids, neg)) if a != b), min(len(out_ids), len(neg)))
    return neg, d


# ---- negatives -------------------------------------------------------------------------------------------------

def _context_text(tok, it: dict) -> str:
    return tok.decode(it["ids"][: it["tags"]["assistant"][0] + 1], skip_special_tokens=False)


def qa_distractor(context: str, gold: str) -> str | None:
    """A span of the supplied passage of the gold's shape (a number if the gold has one, a capitalised phrase
    otherwise, a word of similar length as a last resort), overlapping neither way with the gold; closest length
    first, earliest first."""
    g = gold.strip()
    low = g.lower()
    if low in ("yes", "no"):
        return "no" if low == "yes" else "yes"
    head, _sep, body = context.partition("Context:")
    body = body or head
    body = re.split(r"\n\s*Question\s*:", body)[0]          #: the passage only, not the question or labels
    stop = {w.lower() for w in re.findall(r"[A-Za-z][\w'-]*", head if _sep else "")} | {"answer", "question", "assistant",
                                                                                        "context", "user"}
    if any(ch.isdigit() for ch in g):
        cands = [m.group(0) for m in re.finditer(r"\b\d[\d,.]*\b", body)]
    else:
        cands = [m.group(0) for m in re.finditer(r"\b[A-Z][\w'-]*(?:[ ]+(?:of|the|de|and)?[ ]*[A-Z][\w'-]*)*", body)]
        if not cands:
            cands = [m.group(0) for m in re.finditer(r"\b[a-z]{3,}\b", body)]
    seen, ok = set(), []
    for i, c in enumerate(cands):
        cl = c.lower().strip(" .,")
        if not cl or cl in seen or cl in low or low in cl or cl in stop:
            continue
        seen.add(cl)
        ok.append((abs(len(cl) - len(low)), i, c.strip(" .,")))
    return min(ok)[2] if ok else None


def negative_answer_span(tok, it, rec, raw, out_ids, gold, check) -> dict:
    uid = it["unit_id"].split("|")[0]
    g = gold["support"][uid]["messages"][-1]["content"].strip()
    if THINK_CLOSE in raw:
        head, ans = raw.rsplit(THINK_CLOSE, 1)
        head += THINK_CLOSE
    else:
        head, ans = "", raw
    hits = [m.start() for m in re.finditer(re.escape(g), ans, flags=re.I)]
    if not hits:
        return {"status": "unresolved", "reason": "the gold span is not written verbatim in the answer"}
    dis = qa_distractor(_context_text(tok, it), g)
    if dis is None:
        return {"status": "unresolved", "reason": "no distractor of the gold's shape in the passage"}
    new_ans = re.sub(re.escape(g), dis.replace("\\", "\\\\"), ans, flags=re.I)
    new_raw = head + new_ans
    neg, d = respliced(tok, out_ids, new_raw, len(head) + hits[0])
    v = check(tok.decode(neg, skip_special_tokens=False), neg)
    if v["ok"]:
        return {"status": "unresolved", "reason": f"the verifier still accepts the distractor {dis!r}"}
    return {"status": "built", "mechanism": "answer_span", "tokens": neg, "divergence": d,
            "edit": {"from": g, "to": dis, "occurrences": len(hits)}, "verification": v}


def _calls(raw: str, TE, parse_tool_calls):
    P = TE.TOOL_PROTOCOL
    calls, _ = parse_tool_calls(raw, open_tag=P["open_tag"], close_tag=P["close_tag"])
    return calls


def negative_tool_argument(tok, it, raw, out_ids, task) -> dict:
    _SB, _GA, TE, _v, parse_tool_calls = _imports()
    calls = _calls(raw, TE, parse_tool_calls)
    if not calls:
        return {"status": "unresolved", "reason": "no tool call in the turn"}
    call = calls[0]
    name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
    args = call.get("arguments") if isinstance(call, dict) else getattr(call, "arguments", None)
    schema = next((t for t in task["tools"] if (t.get("function") or t).get("name") == name), None)
    props = (((schema or {}).get("function") or schema or {}).get("parameters") or {}).get("properties") or {}
    for key, val in (args or {}).items():
        enum = (props.get(key) or {}).get("enum")
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)):
            new = val + 1
        elif isinstance(val, str) and enum and val in enum and len(enum) > 1:
            new = enum[(enum.index(val) + 1) % len(enum)]
        else:
            continue
        old_s, new_s = json.dumps(val, ensure_ascii=False), json.dumps(new, ensure_ascii=False)
        pat = f'"{key}": {old_s}'
        at = raw.find(pat)
        if at < 0:
            continue
        new_raw = raw[:at] + f'"{key}": {new_s}' + raw[at + len(pat):]
        neg, d = respliced(tok, out_ids, new_raw, at)
        return {"status": "candidate", "mechanism": "tool_argument", "tokens": neg, "divergence": d,
                "edit": {"tool": name, "argument": key, "from": val, "to": new}, "raw": new_raw}
    return {"status": "unresolved", "reason": "no numeric or enumerated argument to change"}


def negative_evidence_value(tok, it, raw, out_ids) -> dict:
    ctx = _context_text(tok, it)
    evidence = " ".join(re.findall(r"<tool_response>(.*?)</tool_response>", ctx, flags=re.S))
    head, ans = (raw.rsplit(THINK_CLOSE, 1)[0] + THINK_CLOSE, raw.rsplit(THINK_CLOSE, 1)[1]) \
        if THINK_CLOSE in raw else ("", raw)
    ev_nums = set(NUM.findall(evidence))
    #: the most specific copied value first (most digits), then the earliest
    for m in sorted(NUM.finditer(ans), key=lambda x: (-len(x.group(0).strip("-").replace(".", "")), x.start())):
        if m.group(0) in ev_nums and len(m.group(0).lstrip("-")) >= 2:
            new = _bump(m)
            if new in ev_nums:
                continue
            new_ans = re.sub(rf"(?<![\d.]){re.escape(m.group(0))}(?![\d])", new, ans)
            neg, d = respliced(tok, out_ids, head + new_ans, len(head) + m.start())
            return {"status": "built", "mechanism": "evidence_value", "tokens": neg, "divergence": d,
                    "edit": {"from": m.group(0), "to": new},
                    "verification": {"ok": False, "verifier": "recorded tool responses in the turn's context",
                                     "reason": f"the recorded tool output states {m.group(0)}; the negative "
                                               f"reports {new}, which no recorded output states"}}
    return {"status": "unresolved", "reason": "no number copied from a recorded tool response into the answer"}


def answer_surface(cat: str, it: dict, raw: str, gold: dict, positive: dict) -> str | None:
    """The answer value as the response writes it (the string an injection replaces)."""
    ans = raw.rsplit(THINK_CLOSE, 1)[-1]
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", ans)
    if boxed:
        return boxed[-1].strip()
    if cat == "math":
        nums = NUM.findall(ans)
        return nums[-1] if nums else None
    if cat == "qa":
        uid = it["unit_id"].split("|")[0]
        g = gold["support"][uid]["messages"][-1]["content"].strip()
        return g if re.search(re.escape(g), raw, flags=re.I) else None
    return None


ENUMERATOR = re.compile(r"(?:^|\n)\s*(?:[-*#]\s*)?(?:step\s*)?$", re.I)


def first_computed_value(raw: str, prompt: str, before: int) -> re.Match | None:
    """The first number the response writes before ``before`` that the prompt does not contain: a value the
    reasoning derived (step enumerators and list markers are passed over)."""
    given = set(NUM.findall(prompt))
    for m in NUM.finditer(raw[:before]):
        nxt = raw[m.end():m.end() + 1]
        if m.group(0) in given or (ENUMERATOR.search(raw[max(0, m.start() - 12):m.start()]) and nxt in ".):"):
            continue
        return m
    return None


def _candidate(tok, out_ids, raw, at, old, new, kind) -> dict:
    k, head = token_prefix(tok, out_ids, at)
    return {"kind": kind, "prefix_tokens": k, "inserted": tok.encode(raw[len(head):at] + new, add_special_tokens=False),
            "from": old, "to": new, "char_offset": at, "fraction_of_response": round(k / max(1, len(out_ids)), 4)}


def injection_plan(tok, cat, it, rec, raw, out_ids, gold, positive, check) -> dict:
    """Where the continuation starts and with what, as ranked candidates tried in order on the GPU:

    1. ``first_computed_value`` -- the first value the reasoning derives (a number the prompt does not contain),
       before the answer first appears, plus one;
    2. ``answer_first_appearance`` -- the answer's first appearance, replaced by the first wrong value whose
       substitution into the FINAL answer the task's verifier refuses (``late`` when that appearance is the final
       answer itself).

    A continuation is accepted only if the verifier refuses its own final answer."""
    surf = answer_surface(cat, it, raw, gold, positive)
    if not surf:
        return {"status": "unresolved", "reason": "the answer value is not written in a form that can be located"}
    first = raw.find(surf)
    final = raw.rfind(surf)
    cands, check_v = [], None
    m = first_computed_value(raw, _context_text(tok, it), first)
    if m is not None:
        cands.append(_candidate(tok, out_ids, raw, m.start(), m.group(0), _bump(m), "first_computed_value"))
    for wv in wrong_values(surf):
        v = check(raw[:final] + wv + raw[final + len(surf):], out_ids)
        if not v["ok"]:
            c = _candidate(tok, out_ids, raw, first, surf, wv, "answer_first_appearance")
            cands.append({**c, "late": first == final})
            check_v = v
            break
    if not cands:
        return {"status": "unresolved", "reason": f"no candidate edit of {surf[:40]!r} is refused by the verifier"}
    return {"status": "needs_generation", "mechanism": "injection_continuation", "candidates": cands,
            **({"wrong_value_check": check_v} if check_v else {})}


# ---- the build -------------------------------------------------------------------------------------------------

def build() -> tuple[list[dict], dict]:
    items = load_items()
    tok = tokenizer()
    gold = gold_tables()
    recs, sealed_files = sealed_records(items)
    SB, GA, TE, _v, parse_tool_calls = _imports()
    episodes = collections.defaultdict(list)
    for it in items:
        if category(it) == "tool":
            episodes[(it["task_id"], it["mode"])].append(it)
    episode_verdict = {}
    for (tid, mode), rows in episodes.items():
        rows.sort(key=lambda r: r["turn"])
        task = gold["tool"][tid]
        be = TE.backend_of(task)
        single = TE.episode_shape(task) == TE.SINGLE_STEP
        turns = []
        for r in rows:
            raw = tok.decode(r["ids"][r["tags"]["assistant"][0] + 1:], skip_special_tokens=False)
            calls = _calls(raw, TE, parse_tool_calls)
            turns.append({"raw": raw, "stop_reason": "eos", "responses": [] if single else [be(c) for c in calls]})
        v = TE.verify(task, turns, thinking=(mode == "H-T"))
        episode_verdict[(tid, mode)] = {"admitted": bool(v.admitted), "levels": list(v.verified_levels()),
                                        "problems": list(v.problems)[:3]}
    rows = []
    for it in items:
        cat = category(it)
        a0 = it["tags"]["assistant"][0]
        out_ids = it["ids"][a0 + 1:]
        raw = tok.decode(out_ids, skip_special_tokens=False)
        row = {"item_id": it["item_id"], "domain": it["domain"], "subtype": it["subtype"], "mode": it["mode"],
               "category": cat, "response": {"start": a0 + 1, "n_tokens": len(out_ids)}}
        if cat != "tool":
            rec = recs.get(it["item_id"])
            if rec is None or list(rec["turns"][0]["output_token_ids"]) != out_ids:
                raise DMSError(f"{it['item_id']}: no sealed record with these exact ids")

            def check(text, ids, _cat=cat, _it=it, _rec=rec):
                return check_static(_cat, _it, _rec, text.replace(IM_END, ""), ids, gold)
            pos = check(raw, out_ids)
            row["positive"] = {**pos, "verdict": "correct" if pos["ok"] else "refused_by_verifier"}
            if not pos["ok"] and it["item_id"] in ADJ["equivalent"]:
                row["positive"]["adjudication"] = {"verdict": "equivalent", "why": ADJ["equivalent"][it["item_id"]]}
            elif not pos["ok"] and it["item_id"] in ADJ["wrong"]:
                row["positive"]["adjudication"] = {"verdict": "wrong", "why": ADJ["wrong"][it["item_id"]]}
            if cat == "qa" and it["mode"] == "H-N":
                row["negative"] = negative_answer_span(tok, it, rec, raw, out_ids, gold, lambda t, i: check(t, i))
            else:
                row["negative"] = injection_plan(tok, cat, it, rec, raw, out_ids, gold, pos, lambda t, i: check(t, i))
        else:
            task = gold["tool"][it["task_id"]]
            ev = episode_verdict[(it["task_id"], it["mode"])]
            calls = _calls(raw, TE, parse_tool_calls)
            kind = "call" if calls else ("no_tool" if (task.get("final_check") or {}).get("kind") == "no_call"
                                         else "answer")
            row["tool_turn"] = kind
            row["positive"] = {"ok": ev["admitted"], "verdict": "admitted_episode" if ev["admitted"]
                               else "refused_by_verifier", "verifier": "tool_episodes.verify (tool_verification@v2)",
                               "levels": ev["levels"], "content_gold": bool(task.get("gold_steps")) and kind == "call"}
            if kind == "call" and it["mode"] == "H-N":
                neg = negative_tool_argument(tok, it, raw, out_ids, task)
                if neg["status"] == "candidate":
                    neg = verify_tool_negative(tok, it, task, neg, episodes, TE, parse_tool_calls)
                row["negative"] = neg
            elif kind == "answer":
                row["negative"] = negative_evidence_value(tok, it, raw, out_ids)
            elif kind == "call":
                row["negative"] = {"status": "needs_generation", "mechanism": "injection_continuation",
                                   "reason": "a thinking call turn: the argument is decided in the think block",
                                   "plan": "inject the changed argument at its first appearance in the think "
                                           "block; accept a continuation the step gold / recorded execution refuses"}
            else:
                row["negative"] = {"status": "unresolved", "reason": "a no-tool turn: its only verifiable error "
                                   "(calling a tool) changes the response's format, against the brief's rule"}
        rows.append(row)
    return rows, {"sealed_records": sealed_files}


def verify_tool_negative(tok, it, task, neg, episodes, TE, parse_tool_calls) -> dict:
    """The changed call inside its whole episode: refused by the step gold or the recorded execution, and the
    changed call is not itself a recorded call of the replay table."""
    rows = sorted(episodes[(it["task_id"], it["mode"])], key=lambda r: r["turn"])
    be = TE.backend_of(task)
    single = TE.episode_shape(task) == TE.SINGLE_STEP
    turns = []
    for r in rows:
        raw = neg["raw"] if r["item_id"] == it["item_id"] else \
            tok.decode(r["ids"][r["tags"]["assistant"][0] + 1:], skip_special_tokens=False)
        calls = _calls(raw, TE, parse_tool_calls)
        resp = [] if single else []
        if not single:
            for c in calls:
                try:
                    resp.append(be(c))
                except Exception as exc:                       # noqa: BLE001 -- an off-script call
                    resp.append(f"<off-script: {type(exc).__name__}>")
        turns.append({"raw": raw, "stop_reason": "eos", "responses": resp})
    v = TE.verify(task, turns, thinking=(it["mode"] == "H-T"))
    out = {k: v for k, v in neg.items() if k not in ("raw", "status")}
    if v.admitted:
        return {"status": "unresolved", "reason": "the episode verifier still admits the changed call", **out}
    return {"status": "built", **out, "verification": {"ok": False, "verifier": "tool_episodes.verify",
                                                       "problems": list(v.problems)[:3]}}


def summary(rows: list[dict]) -> dict:
    by = collections.defaultdict(collections.Counter)
    for r in rows:
        by[r["subtype"]][f"positive:{r['positive']['verdict']}"] += 1
        by[r["subtype"]][f"negative:{r['negative']['status']}"] += 1
    tot = collections.Counter()
    for c in by.values():
        tot.update(c)
    return {"by_subtype": {k: dict(v) for k, v in sorted(by.items())}, "total": dict(tot)}


def write() -> dict:
    rows, extra = build()
    OUT.mkdir(parents=True, exist_ok=True)
    body = "".join(canonical(r) + "\n" for r in rows).encode()
    (OUT / "pairs.jsonl").write_bytes(body)
    man = {"schema": "aadistill.stage1.depth_margin_selection.pairs/v1", "version": PAIRS_VERSION,
           "pairs_sha256": sha256_bytes(body), "n_rows": len(rows), "sources": source_files(), **extra,
           "builder": {"path": rel(Path(__file__)), "sha256": sha256_file(Path(__file__))},
           "summary": summary(rows),
           "status": "positives verified and deterministic negatives built at $0; injection continuations need "
                     "the teacher on a GPU (status needs_generation), not yet run",
           "uses_eval_set_1": False, "authorizes": "nothing"}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    return man


def check() -> list[str]:
    man = json.loads((OUT / "manifest.json").read_text())
    rows, _extra = build()
    body = "".join(canonical(r) + "\n" for r in rows).encode()
    bad = []
    if sha256_bytes(body) != man["pairs_sha256"]:
        bad.append("a rebuild differs from the committed pairs.jsonl")
    if sha256_bytes((OUT / "pairs.jsonl").read_bytes()) != man["pairs_sha256"]:
        bad.append("pairs.jsonl is not the manifest's")
    return bad


def main(argv=None) -> int:
    cmd = (argv or sys.argv[1:] or ["check"])[0]
    if cmd == "write":
        print(json.dumps(write()["summary"]["total"], indent=1))
        return 0
    bad = check()
    print("\n".join(bad) or "pairs_v1 rebuilds byte for byte")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
