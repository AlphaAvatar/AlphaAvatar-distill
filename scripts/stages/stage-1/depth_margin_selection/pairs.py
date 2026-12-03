"""Every turn of D's calibration profile with its positive and its negative, classified by dms_verify@v3 (CPU, $0).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_margin_selection/pairs.py write|check

``pairs_v3`` (this version) supersedes ``pairs_v2`` (commit fc265819) and ``pairs_v1`` (268d64bc), both kept as
written. For each of the 558 turns of ``calib.hybrid_d4_base@v2`` (the file D's DEPTH search read, verified by sha256; never edited) it records:

* **the original response's class** (`verdicts`, dms_verify@v3: correct / wrong / unverifiable / format_failure,
  with the evidence and the original verifier's own result);
* **the positive**: the original response when it is ``correct``; otherwise a DERIVED positive -- a fresh sample
  of the same teacher on the same prompt (``positive_resample`` requests, `generation`), accepted only when
  ``correct`` -- with the original kept as written in the packed stream as context. A tool turn whose task has no
  gold for it keeps its original as an ``unverified_content`` positive (admission is not correctness); whether that
  counts is the data contract's decision;
* **the negative**, by one mechanism, accepted only when ``wrong``:
  - ``original_wrong`` -- the original response itself when its class is ``wrong`` (its positive is derived);
  - ``answer_span`` -- a non-thinking QA answer: every occurrence of the reference span (or the recorded
    correction's span) replaced by a passage value of the SAME semantic type (`value_type`), sharing no word or
    stem with it; a reference whose type no surface rule confirms stays unresolved;
  - ``tool_argument`` -- a call argument changed against the step gold (Pivot-style tasks);
  - ``request_value`` -- a call argument the user's request states FOR ITS FIELD changed to a value of the same
    type the request does not state (a missing replay record is NOT the evidence; another word of the request is
    not either);
  - ``evidence_value`` / ``evidence_entity`` -- a whole number or a named alert the answer copies from a recorded
    tool response changed to one of the same type no recorded response states;
  - ``injection_continuation`` -- a response with a derivation or a think block: an edit at a candidate point,
    then the same teacher continues under the original decoding (`generation`); accepted only when the
    continuation's own class is ``wrong``;
  - ``forced_call`` -- a no-tool task: the teacher continues after an opened ``<tool_call>``; a parseable call in a
    task whose check forbids calls is a wrong decision;
  - ``after_derived_positive`` -- the original is neither correct nor shown wrong: the negative is built from the
    derived positive once it exists.
* **the contrast** the pair carries (``process``, ``answer_after_reasoning``, ``terminal_answer``,
  ``answer_substitution``, ``tool_decision``, ``evidence_report``, ``unneeded_call``, ``independent_responses``):
  what differs between the two responses, so no pair is read as more than it is.

Anything not resolved is recorded with its reason. Nothing here uses eval-set-1, drops a turn or replaces the
original trace. Written: ``data/stages/stage-1/depth_margin_selection/pairs_v3/{pairs.jsonl, manifest.json,
verification_corrections.json}``.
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

PAIRS_VERSION = "dms_pairs@v6"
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
OUT = REPO / "data/stages/stage-1/depth_margin_selection/pairs_v6"
#: the agent's reading of every QA positive the verbatim span rule refuses (hand-written; the builder adds the
#: question, reference, response and the original verifier's result to each record it applies)
READING = OUT / "verification_reading.json"
#: v4: each tool turn's content as read against its request, schema, target tools and recorded results
TOOL_READING = OUT / "tool_reading.json"
#: v5: negatives built from a per-item reading -- the source response, the edit, its type and the evidence -- where
#: the automatic rules leave a verified positive without one
NEGATIVE_READING = OUT / "negative_readings.json"
#: the original generation's allowance rule (every sealed record: prompt + allowance = 8,184)
TRAINING_CONTEXT = 8184
THINK_CLOSE = "</think>"
IM_END = "<|im_end|>"
NUM = re.compile(r"-?\d+(?:\.\d+)?")
WORD = re.compile(r"[a-z0-9]+")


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
    return {rel(p): sha256_file(p) for p in [ITEMS, FLUID_TASKS, CODE_TASKS, *SUPPORT_GOLD, TOOL_TASKS, READING,
                                             *([TOOL_READING] if TOOL_READING.is_file() else [])]} | \
        {f"tokenizer:{n}": sha256_file(TOKENIZER_DIR / n) for n in ("tokenizer.json", "tokenizer_config.json")}


def _turn(rec: dict, raw: str, out_ids, GA) -> dict:
    """A copy of the record's turn carrying another response: raw text, output ids and the split answer."""
    t = copy.deepcopy(rec["turns"][0])
    t["raw"] = raw
    t["output_token_ids"] = list(out_ids)
    t["generated_tokens"] = len(out_ids)
    parts = GA.split_turn(t)
    t["answer"] = parts[1] if parts else ""
    return t


def allowance(it: dict, rec: dict | None) -> int:
    """What the original generation allowed this turn: the sealed record's own ``generation_allowance``; a tool turn
    (no static record) the same rule, 8,184 minus its prompt."""
    a = it["tags"]["assistant"][0] + 1
    if rec is not None:
        t = rec["turns"][0]
        if int(t["prompt_tokens"]) + int(t["generation_allowance"]) != TRAINING_CONTEXT:
            raise DMSError(f"{it['item_id']}: the record's allowance breaks the {TRAINING_CONTEXT} rule")
        return int(t["generation_allowance"])
    return TRAINING_CONTEXT - a


# ---- text helpers -----------------------------------------------------------------------------------------------

def _bump(m: re.Match) -> str:
    """The number plus one in its last place, its width kept ('001' -> '002', '9.9' -> '10.9')."""
    s = m.group(0)
    if "." in s:
        a, b = s.split(".")
        return f"{a}.{(int(b) + 1) % (10 ** len(b)):0{len(b)}d}" if int(b) + 1 < 10 ** len(b) else f"{int(a) + 1}.{b}"
    sign = "-" if s.startswith("-") else ""
    digits = s.lstrip("-")
    return sign + str(int(digits) + 1).zfill(len(digits))


def flip_binary(value: str) -> str | None:
    """A grid of 0/1 cells (any separators) with its LAST cell flipped: same dimensions, same format."""
    if not re.fullmatch(r"[01\s,;/|\[\]()]+", value) or not re.search(r"[01]", value):
        return None
    i = max(value.rfind("0"), value.rfind("1"))
    return value[:i] + ("1" if value[i] == "0" else "0") + value[i + 1:]


def whole(value: str) -> str:
    """A regex for ``value`` as a whole token: never inside a longer number or word."""
    return rf"(?<![\w.]){re.escape(value)}(?![\w]|\.\d)"


def find_value(text: str, value: str, *, last: bool = False) -> int:
    ms = [m.start() for m in re.finditer(whole(value), text)]
    if not ms:
        return -1
    return ms[-1] if last else ms[0]


def bump_digits(s: str) -> str | None:
    """``s`` with its LAST run of digits plus one (an identifier, a street number); None without digits."""
    ms = list(re.finditer(r"\d+", s))
    if not ms:
        return None
    m = ms[-1]
    return s[:m.start()] + str(int(m.group(0)) + 1).zfill(len(m.group(0))) + s[m.end():]


def wrong_values(value: str) -> list[str]:
    """Minimal surface edits of an answer value, in a fixed order: the last number + 1, the first number + 1, two
    adjacent distinct elements swapped, one letter changed. The caller keeps the first one its task classifies as
    WRONG (a refusal for any other reason is not taken)."""
    out = []
    fb = flip_binary(value)
    if fb is not None:
        out.append(fb)
    nums = list(NUM.finditer(value))
    for m in (nums[-1], nums[0]) if nums else ():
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


def locate(text: str, phrase: str) -> list[tuple[int, int]]:
    """Character spans of ``text`` whose words, normalised as the span rule normalises them (lower case, alphanumeric
    runs), are exactly ``phrase``'s words."""
    want = WORD.findall(phrase.lower())
    if not want:
        return []
    words = [(m.start(), m.end(), m.group(0)) for m in WORD.finditer(text.lower())]
    out = []
    for i in range(len(words) - len(want) + 1):
        if all(words[i + k][2] == w for k, w in enumerate(want)):
            out.append((words[i][0], words[i + len(want) - 1][1]))
    if not out:          #: the span rule's containment is on the normalised STRING ('band' in 'bands'): follow it
        out = [m.span() for m in re.finditer(re.escape(phrase.strip()), text, flags=re.I)]
    return out


def replace_spans(text: str, spans: list[tuple[int, int]], new: str) -> str:
    for a, b in sorted(spans, reverse=True):
        text = text[:a] + new + text[b:]
    return text


def _first_diff(a: str, b: str) -> int:
    """The first character offset at which ``a`` and ``b`` differ (an exchange may edit before the first span)."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def choice_of(context: str, reference: str) -> tuple[str, str] | None:
    """`verdicts.choice_options` on a turn's context: (the reference, the question's other option) or None."""
    from stages.depth_margin_selection.verdicts import choice_options, question_and_passage
    q, passage = question_and_passage(context)
    return choice_options(q, reference, passage)


def substitute(text: str, spans: list[tuple[int, int]], new: str, swap: str | None = None) -> tuple[str, int]:
    """``spans`` replaced by ``new``; with ``swap`` (a choice question's other option, ``new`` itself) the options
    are EXCHANGED: its own occurrences outside ``spans`` become the reference as the text wrote it, so the answer stays
    coherent and commits to the other option. (the text, how many occurrences of ``swap`` were exchanged)."""
    if swap is None or not spans:
        return replace_spans(text, spans, new), 0
    back = text[spans[0][0]:spans[0][1]]
    exact = [m.span() for m in re.finditer(rf"(?<!\w){re.escape(swap)}(?!\w)", text, flags=re.I)]
    other = [(a, b) for a, b in exact or locate(text, swap) if not any(a < y and x < b for x, y in spans)]
    for a, b, t in sorted([(a, b, new) for a, b in spans] + [(a, b, back) for a, b in other], reverse=True):
        text = text[:a] + t + text[b:]
    return text, len(other)


# ---- token surgery ---------------------------------------------------------------------------------------------

def token_prefix(tok, out_ids, offset: int) -> tuple[int, str]:
    """The largest k with decode(out_ids[:k]) a prefix of the response text up to ``offset`` characters; that text."""
    full = tok.decode(out_ids, skip_special_tokens=False)
    target = full[:offset]
    lo, hi = 0, len(out_ids)
    while lo < hi:                                  #: decode is monotone in k for these responses
        mid = (lo + hi + 1) // 2
        if target.startswith(tok.decode(out_ids[:mid], skip_special_tokens=False)):
            lo = mid
        else:
            hi = mid - 1
    return lo, tok.decode(out_ids[:lo], skip_special_tokens=False)


def respliced(tok, out_ids, new_text: str, first_change: int) -> tuple[list[int], int]:
    """Negative ids: the original tokens before the first changed character, then the changed text re-tokenised
    (``new_text`` ends on ``<|im_end|>``). Returns the ids and the first token index where they differ."""
    k, head = token_prefix(tok, out_ids, first_change)
    tail = tok.encode(new_text[len(head):], add_special_tokens=False)
    neg = list(out_ids[:k]) + tail
    d = next((i for i, (a, b) in enumerate(zip(out_ids, neg)) if a != b), min(len(out_ids), len(neg)))
    return neg, d


def _candidate(tok, out_ids, raw, at, old, new, kind, contrast) -> dict:
    """An injection point: the original tokens before ``at``, then the re-tokenised text up to ``at`` and ``new``."""
    k, head = token_prefix(tok, out_ids, at)
    return {"kind": kind, "contrast": contrast, "prefix_tokens": k,
            "inserted": tok.encode(raw[len(head):at] + new, add_special_tokens=False), "from": old, "to": new,
            "char_offset": at, "fraction_of_response": round(k / max(1, len(out_ids)), 4)}


def _context_text(tok, it: dict) -> str:
    return tok.decode(it["ids"][: it["tags"]["assistant"][0] + 1], skip_special_tokens=False)


def _user_and_tools(context: str) -> tuple[str, str]:
    """The user's own words in the context and the recorded tool responses, apart."""
    users = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", context, flags=re.S)
    tools = " ".join(re.findall(r"<tool_response>(.*?)</tool_response>", context, flags=re.S))
    request = " ".join(re.sub(r"<tool_response>.*?</tool_response>", " ", u, flags=re.S) for u in users)
    return request, tools


# ---- QA -----------------------------------------------------------------------------------------------------------

STOP = {"answer", "question", "assistant", "context", "user", "the", "a", "an"}
FUNCTION = {"the", "a", "an", "in", "on", "at", "during", "after", "before", "because", "however", "although",
            "while", "when", "since", "this", "that", "these", "those", "it", "its", "his", "her", "their", "there",
            "then", "also", "both", "some", "many", "most", "such", "other", "for", "from", "with", "by", "as", "of",
            "and", "but", "or", "if", "unlike", "like", "according", "following", "today", "interesting"}


MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December")
NUMBER_WORDS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"}
WEEKDAYS = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}
DATE = re.compile(rf"\b(?:\d{{1,2}} )?(?:{MONTHS})(?: \d{{1,2}})?,? \d{{4}}\b")
NUMWORD = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|" \
          r"sixty|hundred|several|a few|\d[\d,.]*)"
TIME_UNIT = r"(second|minute|hour|day|week|month|year|decade|centur(?:y|ies))s?"
SCALE = r"(?: (?:thousand|million|billion|trillion))?"
#: name keyword groups: a reference naming an institution, a place feature or a work shares its group with the
#: replacement (a university for a university); a person-like name (2-4 capitalised words, no keyword) with another
GROUPS = {
    "institution": {"university", "college", "school", "academy", "institute", "hospital", "museum", "library",
                    "church", "cathedral", "abbey", "council", "court", "parliament", "ministry", "agency"},
    "organisation": {"company", "corporation", "inc", "ltd", "group", "records", "studios", "network", "party",
                     "association", "society", "league", "club", "union", "army", "navy", "band", "orchestra"},
    "place": {"river", "lake", "mountain", "mountains", "island", "islands", "bay", "sea", "ocean", "county", "city",
              "province", "state", "district", "park", "street", "road", "bridge", "airport", "station", "castle",
              "palace", "tower", "hall", "square", "valley", "forest"},
    "event": {"war", "battle", "revolution", "championship", "cup", "olympics", "games", "festival", "award",
              "awards", "prize", "election", "bowl", "series", "tournament"},
}


def _group(text: str) -> str | None:
    ws = set(WORD.findall(text.lower()))
    return next((g for g, kw in GROUPS.items() if ws & kw), None)


PRONOUNS = {"i", "you", "he", "she", "it", "we", "they", "his", "her", "its", "our", "their", "this", "that", "these",
            "those", "who", "what", "when", "where", "why", "how", "which", "there", "here", "spring", "summer",
            "autumn", "fall", "winter"}


def mid_sentence(body: str, name: str) -> bool:
    """``name`` is written capitalised somewhere other than a sentence's (or a line's) start: a proper noun, not a
    common word that opens a sentence."""
    for m in re.finditer(re.escape(name), body):
        before = body[:m.start()].rstrip(" \t\"'(“‘")
        if before and before[-1] not in ".!?:\n[" and not before.endswith("]"):
            return True
    return False


def value_type(value: str) -> tuple | None:
    """The semantic type of an answer value, as far as its own surface confirms it: a date, a year, a duration
    (with its time unit), money (with its currency and scale), a percentage, an ordinal, a count, a decimal, a quantity
    (with its unit word), a name (person-like, single, or its keyword group); ``None`` for a common-noun phrase, whose
    type no surface rule confirms."""
    t = value.strip().rstrip(".")
    low = t.lower()
    if DATE.fullmatch(t):
        return ("date",)
    if re.fullmatch(r"(?:in )?(1[0-9]{3}|20[0-9]{2})(s?)", low):
        return ("year", low.endswith("s"))
    m = re.fullmatch(rf"{NUMWORD}[ -]{TIME_UNIT}", low)
    if m:
        return ("duration", re.sub(r"ies$", "y", m.group(1)))
    m = re.fullmatch(rf"([$£€])\s?\d[\d,.]*{SCALE}", t) or re.fullmatch(
        rf"\d[\d,.]*{SCALE} (dollars|pounds|euros|yen)", low)
    if m:
        sc = re.search(r"thousand|million|billion|trillion", low)
        return ("money", m.group(1), sc.group(0) if sc else "")
    if re.fullmatch(r"\d[\d,.]*\s?(?:%|percent)", low):
        return ("percent",)
    if re.fullmatch(r"\d+(?:st|nd|rd|th)", low):
        return ("ordinal",)
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+|\d+", t):
        return ("count", bool("," in t))
    if low in NUMBER_WORDS:
        return ("count", False)
    if re.fullmatch(r"\d+\.\d+", t):
        return ("decimal",)
    m = re.fullmatch(rf"({NUMWORD}){SCALE} ([a-z]+)", low)
    if m:
        return ("quantity", m.group(2).rstrip("s"))
    if re.fullmatch(r"(?:the )?[A-Z][\w'.&-]*(?:[ ]+(?:of|the|de|and|for|&)?[ ]*[A-Z][\w'.&-]*){0,5}", t):
        w = WORD.findall(low)
        if len(w) == 1 and (w[0] in WEEKDAYS or re.fullmatch(MONTHS.lower(), w[0])):
            return ("calendar",)
        g = _group(t)
        if g:
            return ("name", g)
        return ("name", "person-like" if 2 <= len(t.split()) <= 4 else "single")
    return None


def _spans(body: str, kind: str) -> list[str]:
    if kind == "date":
        return [m.group(0) for m in DATE.finditer(body)]
    if kind == "year":
        return [m.group(0) for m in re.finditer(r"\b(?:1[0-9]{3}|20[0-9]{2})s?\b", body)]
    if kind == "duration":
        return [m.group(0) for m in re.finditer(rf"\b{NUMWORD}[ -]{TIME_UNIT}\b", body, flags=re.I)]
    if kind == "money":
        return [m.group(0) for m in re.finditer(rf"[$£€]\s?\d[\d,.]*{SCALE}|\b\d[\d,.]*{SCALE} (?:dollars|pounds|euros|yen)\b",
                                                body)]
    if kind == "percent":
        return [m.group(0) for m in re.finditer(r"\b\d[\d,.]*\s?(?:%|percent)", body)]
    if kind == "ordinal":
        return [m.group(0) for m in re.finditer(r"\b\d+(?:st|nd|rd|th)\b", body)]
    if kind in ("count", "decimal"):
        return [m.group(0) for m in re.finditer(r"(?<![\w$£€.,])\d[\d,]*(?:\.\d+)?(?![\w%]|\.\d)", body)] + \
            [m.group(0) for m in re.finditer(rf"\b(?:{'|'.join(sorted(NUMBER_WORDS))})\b", body, flags=re.I)]
    if kind == "quantity":
        return [m.group(0) for m in re.finditer(rf"\b{NUMWORD}{SCALE} [a-z]+\b", body, flags=re.I)]
    if kind == "name":
        #: a list ("A and B") is two names, never one
        w = r"[A-Z][\w'-]*(?:\.[A-Za-z][\w'-]*)*"                 #: an inner dot only inside an abbreviation
        return [m.group(0) for m in re.finditer(rf"\b{w}(?:[ ]+(?:of|the|de|for)?[ ]*{w}){{0,5}}", body)]
    return []


PERSON_CUES = {"born", "he", "she", "his", "her", "actor", "actress", "singer", "director", "writer", "player", "coach",
               "president", "king", "queen", "musician", "composer", "author", "politician", "artist", "poet",
               "producer", "son", "daughter", "wife", "husband", "father", "mother", "mr", "mrs", "sir", "dr"}
TYPE_SKIP = {"is", "was", "are", "were", "did", "does", "do", "kind", "type", "sort", "the", "a", "an"}


def question_type(context: str) -> tuple[str, str] | None:
    """The type the question asks for: a person (who), a place (where), or the head noun after what / which
    ('which magazine' -> magazine; 'what kind of fish' -> fish); None when the question names none."""
    q = (re.findall(r"Question\s*:\s*(.*?)(?:<\|im_end\|>|\n|$)", context) or [""])[-1]
    if re.match(r"\s*(?:who|whom|whose)\b", q, flags=re.I):
        return ("person", "")
    if re.match(r"\s*where\b", q, flags=re.I):
        return ("place", "")
    found = None
    for m in re.finditer(r"\b(?:what|which)\s+((?:[a-z]+\s*){0,3})", q, flags=re.I):
        for w in m.group(1).lower().split():
            if w in ("is", "was", "are", "were", "did", "does", "do", "has", "have", "had"):
                break                                  #: 'which is shared ...': a relative clause, not the asked type
            if w not in TYPE_SKIP and w != "of":
                found = ("noun", w.rstrip("s"))        #: the LAST typed wh-phrase is the one asked ('in which country?')
                break
    return found


def fits_question(body: str, cand: str, qt: tuple[str, str] | None) -> bool:
    """A passage name fits the question's type: a person name has a person cue beside it, a place is written after
    in / at / from or carries a place keyword, a head noun ('magazine') is written within 60 characters of it."""
    if qt is None:
        return True
    for m in re.finditer(re.escape(cand), body):
        win = body[max(0, m.start() - 60):m.end() + 60].lower()
        ws = set(WORD.findall(win))
        if qt[0] == "person" and ws & PERSON_CUES and _group(cand) is None:
            return True
        if qt[0] == "place" and (_group(cand) == "place" or re.search(r"\b(?:in|at|from|near)\s*$",
                                                                       body[max(0, m.start() - 8):m.start()].lower())):
            return True
        if qt[0] == "noun" and (qt[1] in ws or qt[1] + "s" in ws):
            return True
    return False


ROLE_CUES = {"born", "actor", "actress", "singer", "director", "writer", "player", "coach", "president", "musician",
             "composer", "author", "politician", "artist", "poet", "producer", "songwriter", "rapper", "comedian",
             "footballer", "boxer", "kickboxer", "golfer", "novelist", "painter", "playwright", "screenwriter",
             "astronomer", "scientist", "businessman", "businesswoman", "executive", "founder", "senator",
             "governor", "mr", "mrs", "sir", "dr"}
PERSON_NOUNS = {"person", "man", "woman", "actor", "actress", "singer", "player", "director", "writer", "author",
                "musician", "composer", "artist", "coach", "politician", "president", "member", "rapper", "producer",
                "founder", "leader", "king", "queen", "emperor", "character", "boxer", "athlete", "scientist"}
NOT_A_PERSON_HEAD = {"united", "northern", "southern", "eastern", "western", "prime", "royal", "professor", "state",
                     "national", "royal", "new", "great", "first", "second"}


def name_kind(body: str, name: str) -> str:
    """The kind of a proper name, as far as the passage CONFIRMS it: its keyword group (a university, a party, an
    airport, a war); a person when a role word (born, actor, singer, coach, ...) stands within 25 characters of it
    and its first word is not a demonym, a direction or a title; otherwise ``unconfirmed`` -- such a name gets no
    replacement (its negative stays unresolved)."""
    g = _group(name)
    if g:
        return g
    first = WORD.findall(name.lower())[:1]
    if (not first or first[0] in NOT_A_PERSON_HEAD or first[0] == "the" or re.search(r"(?:an|ese|ish)$", first[0])
            or re.search(r"['’]s$", name)):
        return "unconfirmed"
    for m in re.finditer(re.escape(name), body):
        if set(WORD.findall(body[max(0, m.start() - 25):m.end() + 25].lower())) & ROLE_CUES:
            return "person"
    return "unconfirmed"


WORD_NUMBERS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
WORD_ORDINALS = ["zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
                 "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth",
                 "eighteenth", "nineteenth", "twentieth"]
#: digits: grouped thousands only as ``\d{1,3}(,\d{3})+`` (never a list's separating comma, '(0, \infty)')
DIGITS = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
NUMBERISH = re.compile(r"(?<![\w.])" + DIGITS + r"(?:\.\d+)?(?:st|nd|rd|th)?(?![\w])|\b(?:"
                       + "|".join(WORD_NUMBERS + WORD_ORDINALS) + r")\b", re.I)


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _step(tok: str, k: int) -> str | None:
    """A number token moved by ``k`` in its own format: digits keep their width, separators and decimals, an ordinal
    keeps its suffix rule, a number or ordinal word stays a word."""
    low = tok.lower()
    cap = tok[:1].isupper()
    for table in (WORD_NUMBERS, WORD_ORDINALS):
        if low in table:
            i = table.index(low) + k
            if not 0 < i < len(table):
                return None
            w = table[i]
            return w.capitalize() if cap else w
    m = re.fullmatch(r"(" + DIGITS + r")(\.\d+)?(st|nd|rd|th)?", tok)
    if not m:
        return None
    if m.group(3):
        n = int(m.group(1).replace(",", "")) + k
        return _ordinal(n) if n > 0 else None
    if m.group(2):
        whole_, frac = m.group(1), m.group(2)[1:]
        val = int(whole_.replace(",", "") + frac) + k
        if val < 0:
            return None
        s_ = str(val).zfill(len(frac) + 1)
        head, tail = s_[:-len(frac)], s_[-len(frac):]
        return f"{int(head):,}.{tail}" if "," in whole_ else f"{int(head)}.{tail}"
    digits = m.group(1).replace(",", "")
    n = int(digits) + k
    if n < 0:
        return None
    return f"{n:,}" if "," in m.group(1) else str(n).zfill(len(digits))


def numeric_counterfactuals(reference: str, body: str) -> list[str]:
    """The reference with its LAST number (digits, a number word or an ordinal) moved by one in its own unit and
    format ('200 people' -> '201 people', 'five months' -> 'six months', '1863' -> '1864', '$3.5 billion' -> '$3.6
    billion', '9th century' -> '10th century'), +1 first, then -1, then +2: the first that the passage does not state
    as a whole value. That the passage does not state it is not the evidence of the error (the reference is); it only
    keeps a second legal answer of the passage out."""
    ms = list(NUMBERISH.finditer(reference))
    if not ms:
        return []
    m = ms[-1]
    out = []
    for k in (1, -1, 2):
        new = _step(m.group(0), k)
        if new is None:
            continue
        cand = reference[:m.start()] + new + reference[m.end():]
        if m.group(0).lower() in ("one", "1") and new.lower() not in ("one", "1"):
            #: 'one kilometre' -> 'two kilometres': the unit after the number takes the plural
            cut = m.start() + len(new)
            cand = cand[:cut] + re.sub(r"^(\s+[a-z]+?)(?<!s)\b", r"\1s", cand[cut:], count=1)
        if cand.strip() and not re.search(whole(cand.strip()), body, flags=re.I) and cand not in out:
            out.append(cand.strip())
    return out


COPULA = re.compile(r"\b(?:is|was|are|were)\s+(?:an?|the)\s+((?:[\w'-]+\s+){0,5}?)([a-z][\w-]*)"
                    r"(?=\s+(?:based|from|who|which|that|of|in|with|for|by|known|born|and|founded|formed|located|"
                    r"created|written|directed|released|whose|on|at)\b|\s*[,.;(]|\s*$)")


def copula_type(body: str, name: str) -> str | None:
    """The type the passage itself gives a name: the head noun of the first 'NAME ... is/was a(n) ... NOUN' clause
    ('Greta Garbo ... was a Swedish-born American actress' -> actress); None when no sentence says what it is."""
    for sent in re.split(r"(?<=[.!?])\s+|\s*\[\d+\]\s*", body):
        m = COPULA.search(sent)
        #: the name must be the clause's SUBJECT: what opens the line before the copula, parentheses removed
        pre = re.sub(r"\([^()]*\)", " ", sent[:m.start()] if m else "").strip().splitlines()
        subj = re.sub(r"\s+", " ", pre[-1]).strip(" ,") if pre else ""
        rest = subj[len(name):].strip(" ,")
        if m and subj.startswith(name) and (not rest or rest.startswith(name)):   #: the WHOLE subject, never a part
            h = m.group(2).lower()
            return h[:-1] if h.endswith("s") and not h.endswith("ss") else h
    return None


def qa_distractors(context: str, reference: str) -> list[str]:
    """Values of the supplied passage that can stand where the reference stands: the SAME semantic type
    (`value_type`: a date for a date, a year for a year, a duration in the same time unit, money in the same currency
    and scale, a percentage for a percentage, a name of the same kind), sharing no word or 4-letter stem with the
    reference, never led by a function word nor a sentence-initial common word; closest length, then earliest. A
    yes/no reference has its opposite only. A reference whose type no surface rule confirms (a common-noun phrase)
    has none: its negative stays unresolved rather than take a value of another type."""
    g = reference.strip()
    low = g.lower().rstrip(".")
    if low in ("yes", "no"):
        return ["no" if low == "yes" else "yes"]
    opts = choice_of(context, g)
    if opts is not None:                  #: a choice question: its other option, the type evidence the question's
        return [opts[1]]
    head, sep, body = context.partition("Context:")
    body = body or head
    body = re.split(r"\n\s*Question\s*:", body)[0]
    if NUMBERISH.search(g):
        #: v4 (maintainer, 2026-12-03): a counterfactual of the same type and unit, built from the reference itself
        return numeric_counterfactuals(g, body)
    want = value_type(g)
    if want is None or want == ("calendar",):
        return []
    qt = question_type(context) if want[0] == "name" else None
    gkind = name_kind(body, g) if want[0] == "name" else None
    if gkind == "person" and qt and qt[0] == "noun" and qt[1] not in PERSON_NOUNS:
        gkind = "unconfirmed"             #: 'which magazine' asks for no person: the cue near the name misleads
    gtype = copula_type(body, g) if want[0] == "name" else None
    stop = {w.lower() for w in re.findall(r"[A-Za-z][\w'-]*", head if sep else "")} | STOP
    gw = set(WORD.findall(low))
    stems = {w[:4] for w in gw - GROUPS.get(want[1] if want[0] == "name" else "", set()) if len(w) >= 4}
    lower_words = set(re.findall(r"\b[a-z]+\b", body))
    ranked, seen = [], set()
    for i, c in enumerate(_spans(body, want[0])):
        c = c.strip(" .,;:")
        words_ = WORD.findall(c.lower())
        cw = set(words_)
        if not cw or c.lower() in seen or value_type(c) != want:
            continue
        kw = GROUPS.get(want[1], set()) if want[0] == "name" else set()
        if want[0] == "name":
            same_copula = gtype is not None and copula_type(body, c) == gtype
            same_kind = gkind != "unconfirmed" and name_kind(body, c) == gkind and fits_question(body, c, qt)
            if re.search(r"['’]s$", c) or abs(len(c.split()) - len(g.split())) > 1:
                continue                  #: a possessive, or a name of another length class (a title vs a word)
            alias = re.search(rf"{re.escape(g)}\s*\([^)]*{re.escape(c)}|(?:also known as|a\.k\.a\.?|better known as)"
                              rf"\s+(?:the\s+)?{re.escape(c)}|{re.escape(c)}\s*\([^)]*{re.escape(g)}", body)
            if not (same_copula or same_kind) or ". " in c or (not same_copula and not mid_sentence(body, c)) or alias:
                continue                  #: not the same kind or type, two sentences, or an alias of the reference
        if want[0] in ("name",) and ((cw & gw) - kw or cw <= stop or words_[0] in FUNCTION | PRONOUNS
                                    or any(w[:4] in stems for w in cw - kw if len(w) >= 4)
                                    or (len(words_) == 1 and words_[0] in lower_words)):
            continue
        same_digits = bool(re.sub(r"\D", "", g)) and re.sub(r"\D", "", c) == re.sub(r"\D", "", g)
        if want[0] != "name" and (c.lower() == low or same_digits):
            continue
        seen.add(c.lower())
        ranked.append((abs(len(c) - len(g)), i, c))
    return [c for *_, c in sorted(ranked)]


def negative_answer_span(tok, it, rec, raw, out_ids, reference: str, span: str, classify) -> dict:
    """``span`` (the reference as the answer writes it) replaced wherever the answer writes it by the first passage
    distractor the task classifies as WRONG."""
    head, ans = (raw.rsplit(THINK_CLOSE, 1)[0] + THINK_CLOSE, raw.rsplit(THINK_CLOSE, 1)[1]) \
        if THINK_CLOSE in raw else ("", raw)
    spans = locate(ans, span)
    if not spans:
        return {"status": "unresolved", "reason": f"the answer does not write {span!r} (normalised)"}
    tried = []
    surface = ans[spans[0][0]:spans[0][1]]
    cands = (numeric_counterfactuals(surface, _context_text(tok, it)) if NUMBERISH.search(surface)
             else qa_distractors(_context_text(tok, it), reference))
    if not cands:
        vt = value_type(reference)
        why = ("the reference is a common-noun phrase: no surface rule confirms a replacement of its type"
               if vt is None and reference.strip().lower().rstrip(".") not in ("yes", "no")
               else "the reference is a name whose kind the passage does not confirm" if vt and vt[0] == "name"
               and name_kind(_context_text(tok, it), reference.strip()) == "unconfirmed"
               else "the passage holds no other value of the reference's type")
        return {"status": "unresolved", "reason": why, "reference_type": value_type(reference)}
    opts = choice_of(_context_text(tok, it), reference)
    for dis in cands[:6]:
        new_ans, swapped = substitute(ans, spans, dis, dis if opts and dis == opts[1] else None)
        neg, d = respliced(tok, out_ids, head + new_ans, len(head) + min(spans[0][0], _first_diff(ans, new_ans)))
        v = classify(tok.decode(neg, skip_special_tokens=False), neg, dis)
        tried.append({"to": dis, "class": v["class"]})
        if v["class"] == "wrong":
            return {"status": "built", "mechanism": "answer_span", "contrast": "answer_substitution", "tokens": neg,
                    "divergence": d, "edit": {"from": span, "to": dis, "occurrences": len(spans),
                                              **({"exchanged_options": swapped} if opts and dis == opts[1] else {})},
                    "verdict": v, "tried": tried}
    return {"status": "unresolved", "reason": "no passage distractor is classified wrong", "tried": tried}


# ---- derivations: injection points --------------------------------------------------------------------------------

RESULT_AFTER = re.compile(r"(?:=|→|\bis|\bequals|\bgives|\bbecomes|\bmakes it)\s*\$?\s*\**\s*$")
OPERATION = re.compile(r"[+\-×*/÷^]|\b(?:add|adding|added|plus|minus|subtract|times|multiply|multiplied|divide|"
                       r"divided|sum|total|product|difference)\b", re.I)


def computed_result(raw: str, before: int) -> re.Match | None:
    """A CANDIDATE HEURISTIC, not a verified intermediate value: the first number, before ``before``, that the
    response writes as the result of an arithmetic step -- right after ``=``, ``→``, ``is``, ``equals``, ``gives``,
    ``becomes`` or ``makes it`` (optionally after ``$`` or ``**``), on a line whose text before it shows an operation
    (an operator symbol or an operation word). Step numbers, row labels and restated givens do not qualify."""
    for m in NUM.finditer(raw[:before]):
        line_start = raw.rfind("\n", 0, m.start()) + 1
        left = raw[line_start:m.start()]
        if RESULT_AFTER.search(left) and OPERATION.search(left[:-1] if left else left):
            return m
    return None


def answer_surface(cat: str, raw: str, reference: str | None) -> str | None:
    """The answer value as the response writes it (the string an injection replaces)."""
    ans = raw.rsplit(THINK_CLOSE, 1)[-1]
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", ans)
    if boxed:
        return boxed[-1].strip()
    if cat == "math":
        nums = NUM.findall(ans)
        return nums[-1] if nums else None
    if cat == "qa" and reference and locate(ans, reference):
        a, b = locate(ans, reference)[-1]
        return ans[a:b]
    return None


def _in_answer(raw: str, surf: str, new: str) -> str:
    """``raw`` with every occurrence of ``surf`` in its ANSWER part (after the think block) replaced: what a
    continuation that carries the injected value through would end with."""
    at = raw.rfind(THINK_CLOSE) + len(THINK_CLOSE) if THINK_CLOSE in raw else 0
    spans = locate(raw[at:], surf)
    return raw[:at] + replace_spans(raw[at:], spans, new) if spans else raw


def injection_plan(tok, cat, it, raw, out_ids, reference, classify) -> dict:
    """Candidate injection points for a response with a derivation, tried in this order on the GPU:

    1. ``computed_result`` (contrast ``process``) -- `computed_result`'s number, plus one;
    2. ``answer_first_appearance`` (contrast ``answer_after_reasoning``) -- the answer's first appearance when the
       reasoning continues after it, replaced by the first wrong value whose substitution into the FINAL answer the
       task classifies as wrong;
    3. ``final_answer`` (contrast ``terminal_answer``) -- the final answer itself, replaced by that value: the shared
       prefix is the positive's complete reasoning, so the pair contrasts the answer given that reasoning, not the
       process.

    QA (thinking) uses passage distractors instead of value edits. A continuation is accepted only if its own class
    is ``wrong``."""
    surf = answer_surface(cat, raw, reference)
    if not surf:
        return {"status": "unresolved", "reason": "the answer value is not written in a form that can be located"}
    first, final = find_value(raw, surf), find_value(raw, surf, last=True)
    if first < 0:
        first, final = raw.find(surf), raw.rfind(surf)
    cands = []
    m = computed_result(raw, first)
    if m is not None and cat != "qa":
        cands.append(_candidate(tok, out_ids, raw, m.start(), m.group(0), _bump(m), "computed_result", "process"))
    if cat == "qa":
        wrongs = []
        for dis in qa_distractors(_context_text(tok, it), reference)[:6]:
            if classify(_in_answer(raw, surf, dis), out_ids, dis, surf)["class"] == "wrong":
                wrongs.append(dis)
                break
    else:
        wrongs = [w for w in wrong_values(surf) if classify(_in_answer(raw, surf, w), out_ids, None)["class"] == "wrong"][:1]
    if wrongs:
        w = wrongs[0]
        if first != final:
            cands.append(_candidate(tok, out_ids, raw, first, surf, w, "answer_first_appearance",
                                    "answer_after_reasoning"))
        cands.append(_candidate(tok, out_ids, raw, final, surf, w, "final_answer", "terminal_answer"))
    if not cands:
        return {"status": "unresolved", "reason": f"no edit of {surf[:40]!r} is classified wrong"}
    return {"status": "needs_generation", "mechanism": "injection_continuation", "candidates": cands,
            **({"injected_entity": wrongs[0], "reference_span": surf} if cat == "qa" and wrongs else {})}


# ---- the deterministic terminal edit (v4, maintainer 2026-12-03) ------------------------------------------------------

def terminal_edit(tok, cat: str, it: dict, raw: str, out_ids, reference: str | None, classify, *,
                  source: str) -> dict:
    """An EDITED derived response, not a teacher generation: a verified-correct response (``raw``, ``source`` names
    it) with only its final answer replaced -- the last ``\\boxed{}`` (or, without one, the single number of the last
    line), or for QA every whole occurrence of the reference in the answer part -- by the first minimal,
    format-valid value of the same type that the task's own evidence classifies ``wrong``. Everything else is kept.
    Contrast ``terminal_answer``: the shared prefix is the correct response's own reasoning; never a process error."""
    from stages.depth_margin_selection.verdicts import response_sha256
    at = raw.rfind(THINK_CLOSE) + len(THINK_CLOSE) if THINK_CLOSE in raw else 0
    ans = raw[at:]
    edits = []                                        #: (start, end, old, [new values], injected?)
    if cat == "qa":
        spans = locate(ans, reference) if reference else []
        if spans:
            surface = ans[spans[0][0]:spans[0][1]]
            vals = (numeric_counterfactuals(surface, _context_text(tok, it)) if NUMBERISH.search(surface)
                    else qa_distractors(_context_text(tok, it), reference))
            edits = [("qa", spans, surface, vals)]
    else:
        boxed = list(re.finditer(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", ans))
        if boxed:
            m = boxed[-1]
            v = m.group(1)
            vals = []
            ms = list(NUMBERISH.finditer(v)) if cat == "math" else []
            if ms:                                     #: a mathematical answer: its last number moved by one
                last = ms[-1]
                vals = [v[:last.start()] + x + v[last.end():] for x in (_step(last.group(0), 1),
                                                                         _step(last.group(0), 2)) if x]
            if cat == "fluid" and re.fullmatch(r"[A-Z][a-z]+", v.strip()):
                #: a single name (who has the ball, who is the knight): another entity the task's own prompt names,
                #: never a respelling that names nobody
                prompt = _context_text(tok, it)
                names = [w for w in dict.fromkeys(re.findall(r"\b[A-Z][a-z]+\b", prompt))
                         if w != v.strip() and w.lower() not in FUNCTION | PRONOUNS | STOP
                         and len(re.findall(rf"\b{w}\b", prompt)) >= 2]
                vals += names
            else:
                vals += [x for x in wrong_values(v) if x not in vals]
            edits = [("box", [(m.start(1), m.end(1))], v, vals)]
        elif cat == "math":
            lines = list(re.finditer(r"[^\n]*\S[^\n]*", ans))
            if lines:
                ln = lines[-1]
                nums = list(re.finditer(r"(?<![\w.])" + DIGITS + r"(?:\.\d+)?", ln.group(0)))
                if len(nums) == 1:
                    n = nums[0]
                    edits = [("line", [(ln.start() + n.start(), ln.start() + n.end())], n.group(0),
                              [c for c in (_step(n.group(0), 1), _step(n.group(0), 2)) if c])]
    opts = choice_of(_context_text(tok, it), reference) if cat == "qa" and reference else None
    for kind, spans, old, vals in edits:
        for new in vals[:6]:
            new_ans, swapped = substitute(ans, spans, new, new if opts and new == opts[1] else None)
            new_raw = raw[:at] + new_ans
            neg, d = respliced(tok, out_ids, new_raw, at + min(spans[0][0], _first_diff(ans, new_ans)))
            text = tok.decode(neg, skip_special_tokens=False)
            v = classify(text, neg, new if kind == "qa" else None, old if kind == "qa" else None)
            if v["class"] == "wrong":
                return {"status": "built", "mechanism": "terminal_edit", "contrast": "terminal_answer",
                        "origin": "edited derived response: the verified response with its final answer replaced "
                                  "(not a teacher generation, not a process error)",
                        "tokens": neg, "divergence": d,
                        "edit": {"source": source, "source_response_sha256": response_sha256(out_ids),
                                 "char_offset": at + min(spans[0][0], _first_diff(ans, new_ans)), "token_offset": d,
                                 "from": old, "to": new, "occurrences": len(spans), "where": kind,
                                 **({"exchanged_options": swapped} if opts and new == opts[1] else {})},
                        "verdict": v}
    return {"status": "unresolved", "reason": "no final answer that a minimal same-type edit makes wrong "
                                              "(none located, ambiguous, or every edit still verified correct)"}


def negative_readings(path: Path | None = None) -> dict[str, dict]:
    """item_id -> its recorded negative reading (`NEGATIVE_READING`); one per item."""
    path = Path(path or NEGATIVE_READING)
    if not path.is_file():
        return {}
    out = {}
    for r in json.loads(path.read_text())["records"]:
        if r["item_id"] in out:
            raise DMSError(f"two negative readings of {r['item_id']}")
        out[r["item_id"]] = r
    return out


def reading_negative(tok, it: dict, raw: str, out_ids, rec: dict, *, auto=None, calls=None) -> dict:
    """The negative a per-item reading records: in the answer part (after the think block) of the response the reading
    was made on (its sha256, checked), ``edit.from`` -> ``edit.to`` at every whole occurrence (or the first
    ``occurrences``); ``edit.exchange`` swaps two options both ways. The verdict is the reading's (``evidence``), with
    two guards that refuse the record instead of building: ``auto(text, ids, to)`` -- the automatic verifier on the
    edited response -- must not call it correct (for a QA edit without an exchange it must call it wrong), and
    ``calls(new_raw)`` -- for a tool call edit -- must find every call still parsing."""
    from stages.depth_margin_selection.verdicts import out as verdict
    from stages.depth_margin_selection.verdicts import response_sha256
    iid = it["item_id"]
    if rec["source_response_sha256"] != response_sha256(out_ids):
        raise DMSError(f"{iid}: the negative reading was made on another response")
    at = raw.rfind(THINK_CLOSE) + len(THINK_CLOSE) if THINK_CLOSE in raw else 0
    ans = raw[at:]
    e = rec["edit"]
    spans = [m.span() for m in re.finditer(rf"(?<![\w-]){re.escape(e['from'])}(?![\w-])", ans)]
    if not spans:
        raise DMSError(f"{iid}: the reading's {e['from']!r} is not in the response's answer")
    if e.get("occurrences", "all") != "all":
        spans = spans[:int(e["occurrences"])]
    new_ans, swapped = substitute(ans, spans, e["to"], e["to"] if e.get("exchange") else None)
    for more in rec.get("edits_more") or ():            #: further edits of the same response, each every occurrence
        sp2 = [m.span() for m in re.finditer(rf"(?<![\w-]){re.escape(more['from'])}(?![\w-])", new_ans)]
        if not sp2:
            raise DMSError(f"{iid}: the reading's {more['from']!r} is not in the response's answer")
        new_ans = replace_spans(new_ans, sp2, more["to"])
    new_raw = raw[:at] + new_ans
    first = at + min(spans[0][0], _first_diff(ans, new_ans))
    neg, d = respliced(tok, out_ids, new_raw, first)
    text = tok.decode(neg, skip_special_tokens=False)
    a = auto(text, neg, e["to"]) if auto is not None else None
    override = rec.get("auto_override")
    if override and not rec.get("result_response_sha256"):
        raise DMSError(f"{iid}: a reading that overrides the automatic verdict must name the edited response's "
                       "sha256 (result_response_sha256)")
    if override and rec["result_response_sha256"] != response_sha256(neg):
        raise DMSError(f"{iid}: the reading overrides the automatic verdict of another response")
    if a is not None and not override and (a["class"] == "correct" or (
            it_cat(rec) == "qa" and not e.get("exchange") and a["class"] != "wrong")):
        raise DMSError(f"{iid}: the automatic verifier reads the edited response as {a['class']}: {a['evidence']}")
    if calls is not None and not calls(new_raw):
        raise DMSError(f"{iid}: the edited call does not parse")
    return {"status": "built", "mechanism": rec["mechanism"], "contrast": rec["contrast"], "tokens": neg,
            "divergence": d,
            "origin": "edited derived response from a recorded per-item reading (pairs NEGATIVE_READING): the verified "
                      "response with the read value replaced (not a teacher generation, not a process error)",
            "edit": {"source": rec.get("source", "original response"), "source_response_sha256": rec[
                "source_response_sha256"], "char_offset": first, "token_offset": d, "from": e["from"], "to": e["to"],
                     "occurrences": len(spans), **({"exchanged_options": swapped} if e.get("exchange") else {}),
                     "where": rec.get("where", "answer"), "type": rec.get("type"), "basis": "reading",
                     **({"edits_more": rec["edits_more"]} if rec.get("edits_more") else {})},
            "verdict": verdict("wrong", rec["evidence"], f"{NEGATIVE_READING.parent.name}/negative_readings.json "
                                                         "(per-item reading)",
                               {"auto": {k: a[k] for k in ("class", "evidence")} if a else None,
                                "excluded": rec.get("excluded"),
                                **({"auto_override": override} if override else {})}),
            "result_response_sha256": response_sha256(neg)}


def it_cat(rec: dict) -> str:
    return rec.get("category") or ("tool" if rec["item_id"].startswith("tc1-") else "qa")


# ---- tool turns ---------------------------------------------------------------------------------------------------

def _calls(raw: str, TE, parse_tool_calls):
    P = TE.TOOL_PROTOCOL
    calls, _ = parse_tool_calls(raw, open_tag=P["open_tag"], close_tag=P["close_tag"])
    return calls


def _call_parts(call):
    name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
    args = call.get("arguments") if isinstance(call, dict) else getattr(call, "arguments", None)
    return name, args or {}


def _leaves(args, path=()):
    """(path, value) for every scalar argument, nested objects included."""
    if isinstance(args, dict):
        for k, v in args.items():
            yield from _leaves(v, (*path, k))
    elif isinstance(args, list):
        for i, v in enumerate(args):
            yield from _leaves(v, (*path, i))
    else:
        yield path, args


def episode_verdict(task, rows, raw_by_item, tok, TE, parse_tool_calls, thinking: bool):
    be = TE.backend_of(task)
    single = TE.episode_shape(task) == TE.SINGLE_STEP
    turns = []
    for r in rows:
        raw = raw_by_item.get(r["item_id"]) or tok.decode(r["ids"][r["tags"]["assistant"][0] + 1:],
                                                          skip_special_tokens=False)
        resp = []
        if not single:
            for c in _calls(raw, TE, parse_tool_calls):
                try:
                    resp.append(be(c))
                except Exception as exc:                       # noqa: BLE001 -- an off-script call
                    resp.append(f"<off-script: {type(exc).__name__}>")
        turns.append({"raw": raw, "stop_reason": "eos", "responses": resp})
    return TE.verify(task, turns, thinking=thinking)


def field_tokens(path) -> set[str]:
    """The words that name an argument's field (``device_serial`` -> device, serial; ``days`` -> day, days)."""
    key = str([p for p in path if isinstance(p, str)][-1]) if any(isinstance(p, str) for p in path) else ""
    out = set()
    for t in re.split(r"[_\W]+|(?<=[a-z])(?=[A-Z])", key):
        t = t.lower()
        if len(t) >= 3:
            out |= {t, t.rstrip("s"), t + "s"}
    return out


def bound_in_request(request: str, value, path) -> str | None:
    """Where the user's request states ``value`` FOR THIS FIELD: a whole-token occurrence of the value with a word
    naming the field within six words of it ('my device serial number is SN98765', 'the next 7 days', 'the word
    "ephemeral"'); the request text around it, or None when the request does not bind the value to the field."""
    if isinstance(value, bool) or value is None:
        return None
    sval = str(value)
    names = field_tokens(path)
    if not names or not sval.strip():
        return None
    for m in re.finditer(whole(sval), request, flags=re.I):
        left, right = request[max(0, m.start() - 80):m.start()], request[m.end():m.end() + 80]
        near = re.findall(r"[A-Za-z]+", left)[-6:] + re.findall(r"[A-Za-z]+", right)[:6]
        if {w.lower() for w in near} & names:
            return (left[-50:] + "[" + sval + "]" + right[:50]).replace("\n", " ")
    return None


def stated(request: str, value) -> bool:
    return bool(re.search(whole(str(value)), request, flags=re.I))


def tool_call_edits(raw: str, task: dict, request: str, TE, parse_tool_calls, *, has_gold: bool,
                    bindings: dict | None = None):
    """Candidate call edits, in order: (path, old, new, basis, evidence).

    * With a step gold: a numeric argument + 1, an enumerated one to the next schema value, an identifier's digits
      + 1 -- the step gold decides (a plain word has no same-type replacement and is not edited).
    * Without: only an argument the request states FOR ITS FIELD (`bound_in_request`), changed to a value of the
      same type the request does not state: a number + 1, an identifier's digits + 1, the next schema enum value.
      A different string that merely appears elsewhere in the request is never evidence.
    * v4: ``bindings`` (the turn's tool reading, `TOOL_READING`): an argument whose value the request decides in other
      words ('the next five days' for ``days=5``, 'from the past month' for ``since=monthly``) is bound by them."""
    calls = _calls(raw, TE, parse_tool_calls)
    out = []
    for ci, call in enumerate(calls):
        name, args = _call_parts(call)
        schema = next((t for t in task["tools"] if (t.get("function") or t).get("name") == name), None)
        props = (((schema or {}).get("function") or schema or {}).get("parameters") or {}).get("properties") or {}
        for path, val in _leaves(args):
            if isinstance(val, bool) or val is None:
                continue
            verbatim = None if has_gold else bound_in_request(request, val, path)
            ctx = verbatim or (None if has_gold else (bindings or {}).get(".".join(map(str, path))))
            if not has_gold and ctx is None:
                continue
            enum = (props.get(path[0]) or {}).get("enum") if len(path) == 1 else None
            if isinstance(val, (int, float)):
                new = val + 1
            elif enum and val in enum and len(enum) > 1:
                new = next((e for e in enum[enum.index(val) + 1:] + enum[:enum.index(val)]
                            if has_gold or not stated(request, e)), None)
            elif isinstance(val, str) and bump_digits(val):
                new = bump_digits(val)
            else:
                continue
            if new is None or (not has_gold and stated(request, new)):
                continue                        #: the request states the changed value too: no contradiction
            where = ".".join(map(str, path))
            ev = (f"the step gold decides `{where}`" if has_gold else
                  f"the request states {val!r} for `{where}` (\"{ctx}\"); the call passes {new!r}, which the "
                  "request does not state" if verbatim else
                  f"the request decides `{where}` = {val!r} in its own words (\"{ctx}\", the tool reading's "
                  f"binding); the call passes {new!r}, which the request does not state")
            out.append({"call": ci, "path": list(path), "from": val, "to": new,
                        "basis": "step_gold" if has_gold else "request" if verbatim else "request_reading",
                        "evidence": ev})
    return out


def apply_call_edit(raw: str, edit: dict, TE, parse_tool_calls) -> str | None:
    """The response with one argument of one call changed (the call's JSON re-serialised in place)."""
    P = TE.TOOL_PROTOCOL
    spans = [m.span(1) for m in re.finditer(re.escape(P["open_tag"]) + r"(.*?)" + re.escape(P["close_tag"]), raw,
                                            flags=re.S)]
    if edit["call"] >= len(spans):
        return None
    a, b = spans[edit["call"]]
    body = raw[a:b]
    try:
        obj = json.loads(body)
    except ValueError:
        return None
    node = obj["arguments"]
    for k in edit["path"][:-1]:
        node = node[k]
    node[edit["path"][-1]] = edit["to"]
    lead = body[:len(body) - len(body.lstrip())]
    trail = body[len(body.rstrip()):]
    return raw[:a] + lead + json.dumps(obj, ensure_ascii=False) + trail + raw[b:]


def negative_tool_call(tok, it, raw, out_ids, task, episodes, request, TE, parse_tool_calls, has_gold,
                       bindings=None) -> dict:
    """A non-thinking call turn: the first argument edit whose episode the task's own evidence shows wrong."""
    tried = []
    for e in tool_call_edits(raw, task, request, TE, parse_tool_calls, has_gold=has_gold, bindings=bindings):
        new_raw = apply_call_edit(raw, e, TE, parse_tool_calls)
        if new_raw is None:
            continue
        rows = sorted(episodes[(it["task_id"], it["mode"])], key=lambda r: r["turn"])
        v = episode_verdict(task, rows, {it["item_id"]: new_raw}, tok, TE, parse_tool_calls, it["mode"] == "H-T")
        ch = v.checks
        tried.append({**e, "checks": {k: ch.get(k) for k in ("protocol", "schema_validity", "step_gold")}})
        if not (ch.get("protocol") and ch.get("schema_validity")):
            continue                                   #: a format failure is never the negative
        if has_gold and ch.get("step_gold") is False:
            ev = f"the changed call differs from the step gold ({e['path']}: {e['from']!r} -> {e['to']!r})"
        elif not has_gold:
            ev = e["evidence"] + " (a missing replay record is not the evidence)"
        else:
            continue
        first = next((i for i, (x, y) in enumerate(zip(raw, new_raw)) if x != y), min(len(raw), len(new_raw)))
        neg, d = respliced(tok, out_ids, new_raw, first)
        from stages.depth_margin_selection.verdicts import out as verdict
        return {"status": "built", "mechanism": "tool_argument" if has_gold else "request_value",
                "contrast": "tool_decision", "tokens": neg, "divergence": d,
                "edit": {k: e[k] for k in ("path", "from", "to", "basis", "evidence")},
                "verdict": verdict("wrong", ev, "tool_episodes.verify + " + ("step gold" if has_gold else
                                                                             "the user's request text"),
                                   {"checks": ch}), "tried": tried}
    return {"status": "unresolved", "reason": ("no argument edit is refused by the step gold" if has_gold else
                                               "no argument states a value the user's request gives verbatim"),
            "tried": tried}


ALERT = re.compile(r"\b(?:[A-Z][\w-]*\s+){1,3}(?:Warning|Watch|Advisory|Alert|Statement)s?\b")


def negative_evidence(tok, it, raw, out_ids, request: str, tools: str) -> dict:
    """An answer turn: one value the response copies from a recorded tool response, changed everywhere in the
    response to a value of the same type that no recorded response (and not the request) states:

    * ``evidence_value`` -- a whole number of at least two digits (never a year, never a number the request also
      states), plus one in its last place;
    * ``evidence_entity`` -- a named alert (``... Warning / Watch / Advisory``) the recorded output reports, replaced by
      another named alert the user asks about and no recorded output reports.

    A requested term swapped for another word is never evidence (removed in v3)."""
    from stages.depth_margin_selection.verdicts import out as verdict

    def year(x):
        return bool(re.fullmatch(r"(?:19|20)\d\d", x.group(0)))
    for m in sorted(NUM.finditer(raw), key=lambda x: (year(x), -len(x.group(0).strip("-").replace(".", "")),
                                                      x.start())):
        old = m.group(0)
        if year(m) or len(old.lstrip("-").replace(".", "")) < 2 or stated(request, old):
            continue
        at = re.search(whole(old), tools)
        if at is None or not re.fullmatch(whole(old), old) or re.search(whole(old), raw) is None:
            continue
        new = _bump(m)
        if re.search(whole(new), tools) or stated(request, new):
            continue
        new_raw = re.sub(whole(old), new, raw)
        neg, d = respliced(tok, out_ids, new_raw, re.search(whole(old), raw).start())
        ctx = tools[max(0, at.start() - 60):at.end() + 40].replace("\n", " ")
        return {"status": "built", "mechanism": "evidence_value", "contrast": "evidence_report", "tokens": neg,
                "divergence": d, "edit": {"from": old, "to": new},
                "verdict": verdict("wrong", f"the recorded tool response states {old} (\"{ctx}\"); the response "
                                            f"reports {new}, which no recorded response states",
                                   "the recorded tool responses")}
    tl = tools.lower()
    for m in ALERT.finditer(raw):
        old = m.group(0).strip()
        if old.lower() not in tl:
            continue
        alts = [x.group(0).strip().title() for x in ALERT.finditer(request.title())
                if x.group(0).strip().lower() not in tl]
        if not alts:
            continue
        new = alts[0]
        new_raw = raw.replace(old, new)
        neg, d = respliced(tok, out_ids, new_raw, raw.find(old))
        return {"status": "built", "mechanism": "evidence_entity", "contrast": "evidence_report", "tokens": neg,
                "divergence": d, "edit": {"from": old, "to": new},
                "verdict": verdict("wrong", f"the recorded tool output reports {old!r}; the response reports {new!r}, "
                                            "an alert no recorded output reports", "the recorded tool responses")}
    return {"status": "unresolved", "reason": "the answer copies no whole value of a confirmable type from a recorded "
                                              "tool response (a requested word swapped for another is not evidence)"}


# ---- the build -------------------------------------------------------------------------------------------------

def corrections_for(items_by_id, tok, gold) -> tuple[list[dict], dict]:
    """The recorded corrections: the hand reading (`READING`) completed with the question, the reference, the
    response, its sha256 and the original verifier's result."""
    from aadistill.data.verify import verify_answer_key
    from stages.depth_margin_selection.verdicts import response_sha256
    reading = json.loads(READING.read_text())
    recs = []
    for iid, r in sorted(reading["records"].items()):
        it = items_by_id[iid]
        a = it["tags"]["assistant"][0] + 1
        raw = tok.decode(it["ids"][a:], skip_special_tokens=False)
        src = gold["support"][it["unit_id"].split("|")[0]]
        ref = src["messages"][-1]["content"]
        ans = raw.rsplit(THINK_CLOSE, 1)[-1].replace(IM_END, "").strip()
        q = re.findall(r"Question\s*:\s*(.*?)(?:<\|im_end\|>|\n)", _context_text(tok, it))
        ok, why = verify_answer_key({"group": src["group"], "source": src["source"],
                                     "messages": [{"role": "assistant", "content": ref}]}, ans)
        if r["verdict"] in ("correct", "wrong") and r["verdict"] == "correct" and not locate(ans, r["response_span"]):
            raise DMSError(f"{iid}: the reading's span {r['response_span']!r} is not in the response")
        recs.append({"item_id": iid, "response_sha256": response_sha256(it["ids"][a:]), "question": q[-1] if q else None,
                     "reference": ref, "response_answer": ans, "response_span": r.get("response_span"),
                     "original_verifier": {"ok": bool(ok), "reason": why}, "verdict": r["verdict"],
                     "rationale": r["rationale"]})
    applied = [x for x in recs if x["verdict"] in ("correct", "wrong", "unverifiable")]
    return recs, {"schema": "aadistill.stage1.depth_margin_selection.verification_corrections/v1",
                  "version": "dms_verify@v5", "by": reading["by"], "scope": reading["scope"],
                  "rule": "a reading applies only to the response it was read on (item and sha256) and decides before any "
                          "automatic rule (v5); an 'unverifiable' reading makes the response neither a positive nor a "
                          "negative",
                  "records": applied, "reviewed_without_correction": [x for x in recs if x not in applied]}


def build() -> tuple[list[dict], dict]:
    from stages.depth_margin_selection import verdicts as V
    items = load_items()
    by_id = {it["item_id"]: it for it in items}
    tok = tokenizer()
    gold = gold_tables()
    recs, sealed_files = sealed_records(items)
    _SB, _GA, TE, _v, parse_tool_calls = _imports()
    corr_recs, corr_doc = corrections_for(by_id, tok, gold)
    corrections = V.Corrections.__new__(V.Corrections)
    corrections.path, corrections.by = V.CORRECTIONS, {(r["item_id"], r["response_sha256"]): r
                                                         for r in corr_doc["records"]}
    reading = {r["item_id"]: r for r in corr_recs}
    tool_reading = {(r["item_id"], r["response_sha256"]): r for r in
                    json.loads(TOOL_READING.read_text())["records"]} if TOOL_READING.is_file() else {}
    episodes = collections.defaultdict(list)
    for it in items:
        if category(it) == "tool":
            episodes[(it["task_id"], it["mode"])].append(it)
    ep_checks = {}
    for (tid, mode), rows in episodes.items():
        v = episode_verdict(gold["tool"][tid], sorted(rows, key=lambda r: r["turn"]), {}, tok, TE, parse_tool_calls,
                            mode == "H-T")
        ep_checks[(tid, mode)] = {"admitted": bool(v.admitted), "checks": dict(v.checks)}
    out_rows = []
    for it in items:
        cat = category(it)
        a0 = it["tags"]["assistant"][0]
        out_ids = it["ids"][a0 + 1:]
        raw = tok.decode(out_ids, skip_special_tokens=False)
        rec = recs.get(it["item_id"])
        row = {"item_id": it["item_id"], "domain": it["domain"], "subtype": it["subtype"], "mode": it["mode"],
               "category": cat, "response": {"start": a0 + 1, "n_tokens": len(out_ids),
                                             "sha256": V.response_sha256(out_ids)},
               "allowance": allowance(it, rec if cat != "tool" else None)}
        if cat != "tool":
            if rec is None or list(rec["turns"][0]["output_token_ids"]) != out_ids:
                raise DMSError(f"{it['item_id']}: no sealed record with these exact ids")
            src = gold["support"].get(it["unit_id"].split("|")[0]) if cat in ("qa", "math") else None
            reference = src["messages"][-1]["content"].strip() if src else None

            def classify(text, ids, injected=None, span=None, _cat=cat, _it=it, _rec=rec):
                return V.classify_static(_cat, _it, _rec, text, ids, gold, injected=injected, reference_span=span)
            orig = V.classify_static(cat, it, rec, raw, out_ids, gold, corrections=corrections)
            row["original"] = orig
            row["original_seed"] = int(rec["turns"][0]["seed"])
            if orig["class"] == "correct":
                row["positive"] = {"source": "original", "status": "verified", "verdict": orig}
            else:
                row["positive"] = {"source": "derived", "status": "needs_generation",
                                   "reason": f"the original is {orig['class']}: {orig['evidence']}"}
            if orig["class"] == "wrong":
                row["negative"] = {"status": "built", "mechanism": "original_wrong", "contrast": "independent_responses",
                                   "tokens": list(out_ids), "divergence": None, "verdict": orig,
                                   "note": "the original response, kept as written; the divergence is computed against "
                                           "the derived positive"}
            elif orig["class"] != "correct":
                row["negative"] = {"status": "awaits_positive", "mechanism": "after_derived_positive",
                                   "reason": f"the original is {orig['class']}, neither a positive nor a shown error"}
            elif cat == "qa" and it["mode"] == "H-N":
                c = reading.get(it["item_id"])
                span = c["response_span"] if c and c["verdict"] == "correct" else reference
                row["negative"] = negative_answer_span(tok, it, rec, raw, out_ids, reference, span,
                                                       lambda t, i, d, _s=span: classify(t, i, d, _s))
            else:
                ref = (reading.get(it["item_id"]) or {}).get("response_span") or reference
                row["negative"] = injection_plan(tok, cat, it, raw, out_ids, ref, classify)
        else:
            task = gold["tool"][it["task_id"]]
            ev = ep_checks[(it["task_id"], it["mode"])]
            calls = _calls(raw, TE, parse_tool_calls)
            kind = "call" if calls else ("no_tool" if (task.get("final_check") or {}).get("kind") == "no_call"
                                         else "answer")
            has_gold = any(g is not None for g in task.get("gold_steps") or [])
            row["tool_turn"] = kind
            request, tools = _user_and_tools(_context_text(tok, it))
            orig = V.classify_tool_positive(kind, task, ev["checks"], step_gold_for_turn=has_gold)
            rd = tool_reading.get((it["item_id"], V.response_sha256(out_ids)))
            if rd is not None and orig["class"] == "unverifiable":
                #: v4: the turn's content as read against its request, schema, target tools and recorded results
                orig = V.out(rd["verdict"], f"tool reading ({rd['basis']}): {rd['rationale']}",
                             "tool_episodes.verify + pairs_v6/tool_reading.json", {"checks": ev["checks"],
                                                                                   "basis": rd["basis"]})
            row["original"] = {**orig, "episode_admitted": ev["admitted"]}
            row["positive"] = ({"source": "original", "status": "verified", "verdict": orig} if orig["class"] == "correct"
                               else {"source": "original", "status": "unverified_content", "verdict": orig}
                               if orig["class"] == "unverifiable"
                               else {"source": "derived", "status": "needs_generation", "reason": orig["evidence"]})
            if orig["class"] == "wrong":
                row["negative"] = {"status": "built", "mechanism": "original_wrong", "contrast": "independent_responses",
                                   "tokens": list(out_ids), "divergence": None, "verdict": orig}
            elif kind == "call" and it["mode"] == "H-N":
                row["negative"] = negative_tool_call(tok, it, raw, out_ids, task, episodes, request, TE,
                                                     parse_tool_calls, has_gold, (rd or {}).get("bindings"))
            elif kind == "call":
                row["negative"] = thinking_call_plan(tok, it, raw, out_ids, task, request, TE, parse_tool_calls,
                                                     has_gold, (rd or {}).get("bindings"))
                if orig["class"] == "correct":
                    fb = negative_tool_call(tok, it, raw, out_ids, task, episodes, request, TE, parse_tool_calls,
                                            has_gold, (rd or {}).get("bindings"))
                    if fb["status"] == "built":
                        #: v4 (approved): the TERMINAL EDIT of a thinking call turn -- its final call's argument
                        #: changed, the think block kept -- taken only when the continuation route yields nothing
                        row["negative"]["terminal_fallback"] = {
                            **fb, "mechanism": "terminal_edit", "contrast": "terminal_answer",
                            "origin": "edited derived response: the verified response with its final call's argument "
                                      "replaced (not a teacher generation, not a process error)",
                            "edit": {**fb["edit"], "source": "original response",
                                     "source_response_sha256": V.response_sha256(out_ids), "where": "call",
                                     "token_offset": fb["divergence"]}}
            elif kind == "answer":
                row["negative"] = negative_evidence(tok, it, raw, out_ids, request, tools)
            else:
                row["negative"] = forced_call_plan(tok, raw, out_ids)
        out_rows.append(row)
    return out_rows, {"sealed_records": sealed_files, "corrections": corr_doc}


def thinking_call_plan(tok, it, raw, out_ids, task, request, TE, parse_tool_calls, has_gold, bindings=None) -> dict:
    """A thinking call turn: the argument edit injected where the think block first writes the old value (the
    teacher then continues and writes its own call), else at the call itself (contrast ``terminal_answer``)."""
    edits = tool_call_edits(raw, task, request, TE, parse_tool_calls, has_gold=has_gold, bindings=bindings)
    if not edits:
        return {"status": "unresolved", "reason": ("no argument to edit against the step gold" if has_gold else
                                                   "no argument states a value the user's request gives verbatim")}
    cands = []
    head = raw.rsplit(THINK_CLOSE, 1)[0] if THINK_CLOSE in raw else ""
    for e in edits[:2]:
        old, new = (str(e["from"]), str(e["to"]))
        at = head.find(old)
        if at >= 0:
            c = _candidate(tok, out_ids, raw, at, old, new, "think_argument", "process")
        else:
            body_at = raw.find(json.dumps(e["from"], ensure_ascii=False) if not isinstance(e["from"], str) else old,
                               len(head))
            if body_at < 0:
                continue
            c = _candidate(tok, out_ids, raw, body_at, old, new, "call_argument", "terminal_answer")
        cands.append({**c, "edit": {k: e[k] for k in ("call", "path", "from", "to", "basis", "evidence")}})
    if not cands:
        return {"status": "unresolved", "reason": "the edited value is written nowhere it can be injected"}
    return {"status": "needs_generation", "mechanism": "injection_continuation", "candidates": cands,
            "verify": "the continuation's own call: step gold refuses it" if has_gold else
                      "the continuation's own call passes the injected value the request does not state"}


def forced_call_plan(tok, raw, out_ids) -> dict:
    """A no-tool turn: the teacher continues after an opened ``<tool_call>`` (after the think block in thinking
    mode); a parseable call fails the task's no-call check (tool selection) -- a wrong decision, whatever its
    wording."""
    at = (raw.rfind(THINK_CLOSE) + len(THINK_CLOSE)) if THINK_CLOSE in raw else 0
    lead = raw[at:at + len(raw[at:]) - len(raw[at:].lstrip())]
    c = _candidate(tok, out_ids, raw, at + len(lead), raw[at + len(lead):][:20], "<tool_call>\n", "open_call",
                   "unneeded_call")
    return {"status": "needs_generation", "mechanism": "forced_call", "candidates": [c],
            "verify": "the continuation contains a call that parses; the task's final check forbids any call"}


def summary(rows: list[dict]) -> dict:
    by = collections.defaultdict(collections.Counter)
    for r in rows:
        k = f"{r['domain']}|{r['mode']}"
        by[k]["turns"] += 1
        by[k][f"original:{r['original']['class']}"] += 1
        by[k][f"positive:{r['positive']['source']}:{r['positive']['status']}"] += 1
        by[k][f"negative:{r['negative']['status']}"] += 1
        if r["negative"].get("mechanism"):
            by[k][f"mechanism:{r['negative']['mechanism']}"] += 1
    tot = collections.Counter()
    for c in by.values():
        tot.update(c)
    return {"by_domain_mode": {k: dict(sorted(v.items())) for k, v in sorted(by.items())}, "total": dict(sorted(tot.items()))}


def _body(rows) -> bytes:
    return "".join(canonical(r) + "\n" for r in rows).encode()


def write() -> dict:
    rows, extra = build()
    OUT.mkdir(parents=True, exist_ok=True)
    body = _body(rows)
    (OUT / "pairs.jsonl").write_bytes(body)
    corr = json.dumps(extra["corrections"], indent=1, ensure_ascii=False) + "\n"
    (OUT / "verification_corrections.json").write_text(corr)
    from stages.depth_margin_selection.verdicts import VERSION
    man = {"schema": "aadistill.stage1.depth_margin_selection.pairs/v3", "version": PAIRS_VERSION,
           "supersedes": [{"version": "dms_pairs@v5", "dir": "data/stages/stage-1/depth_margin_selection/pairs_v5",
                           "commit": "9a911a62"},
                          {"version": "dms_pairs@v4", "dir": "data/stages/stage-1/depth_margin_selection/pairs_v4",
                           "commit": "2b8c3717"},
                          {"version": "dms_pairs@v3", "dir": "data/stages/stage-1/depth_margin_selection/pairs_v3",
                           "commit": "6ab757b4"},
                          {"version": "dms_pairs@v2", "dir": "data/stages/stage-1/depth_margin_selection/pairs_v2",
                           "commit": "fc265819"},
                          {"version": "dms_pairs@v1", "dir": "data/stages/stage-1/depth_margin_selection/pairs_v1",
                           "commit": "268d64bc"}],
           "pairs_sha256": sha256_bytes(body), "corrections_sha256": sha256_bytes(corr.encode()), "n_rows": len(rows),
           "verification": f"{VERSION} (verdicts.py)", "sources": source_files(),
           "sealed_records": extra["sealed_records"],
           "builder": {p: sha256_file(REPO / p) for p in (rel(Path(__file__)),
                                                          "scripts/stages/stage-1/depth_margin_selection/verdicts.py")},
           "summary": summary(rows),
           "status": "classified and every deterministic negative built at $0; derived positives and continuations "
                     "need the teacher on a GPU (needs_generation): the existing outputs are reused by assemble.py "
                     "(generated_v6/candidate); NOT a frozen data set",
           "uses_eval_set_1": False, "enters_stage3_training": False, "authorizes": "nothing"}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    return man


def check() -> list[str]:
    man = json.loads((OUT / "manifest.json").read_text())
    rows, extra = build()
    bad = []
    if sha256_bytes(_body(rows)) != man["pairs_sha256"]:
        bad.append("a rebuild differs from the committed pairs.jsonl")
    if sha256_bytes((OUT / "pairs.jsonl").read_bytes()) != man["pairs_sha256"]:
        bad.append("pairs.jsonl is not the manifest's")
    corr = json.dumps(extra["corrections"], indent=1, ensure_ascii=False) + "\n"
    if sha256_bytes(corr.encode()) != man["corrections_sha256"]:
        bad.append("the corrections file does not rebuild")
    return bad


def load(path: Path | None = None) -> dict[str, dict]:
    return {r["item_id"]: r for r in (json.loads(x) for x in Path(path or OUT / "pairs.jsonl").open())}


def main(argv=None) -> int:
    cmd = (argv or sys.argv[1:] or ["check"])[0]
    if cmd == "write":
        print(json.dumps(write()["summary"]["total"], indent=1))
        return 0
    bad = check()
    print("\n".join(bad) or f"{OUT.name} rebuilds byte for byte")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
