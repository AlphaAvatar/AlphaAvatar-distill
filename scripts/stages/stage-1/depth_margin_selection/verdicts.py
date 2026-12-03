"""dms_verify@v4: what a task's own evidence says about ONE response, in four classes (CPU, $0).

A verifier's refusal is not evidence that a response is wrong. Each response is classified as

* ``correct`` -- the task's gold accepts it (the fluid canonical answer key, the math answer key, the code
  comparator, a QA gold span, a tool step gold), or a recorded correction says so (`Corrections`);
* ``wrong`` -- the task's evidence shows an error: a final answer that parses and differs from the gold, a call that
  differs from the step gold, a call argument that contradicts the value the user's request states FOR THAT FIELD, a
  reported value that contradicts a recorded tool response, a QA answer that names an injected passage value of the
  reference's type instead of the reference (whole words; a yes/no reference by the answer's leading word), a no-tool
  task answered with a call; or a recorded correction with its rationale;
* ``unverifiable`` -- nothing in the task decides it (a QA paraphrase the verbatim span rule cannot see, a tool turn
  without a gold, a call no replay records);
* ``format_failure`` -- no final answer the verifier can read (no ``\\boxed{}``, an unparseable answer, no natural
  termination).

Only ``correct`` makes a positive and only ``wrong`` makes a negative. The original verifier's own result is kept
beside the class (``original``), never overwritten; this version reinterprets nothing outside depth_margin_selection
(no historical evaluation, no sealed D set).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from stages.depth_margin_selection.common import REPO, DMSError

VERSION = "dms_verify@v4"
CLASSES = ("correct", "wrong", "unverifiable", "format_failure")
CORRECTIONS = REPO / "data/stages/stage-1/depth_margin_selection/pairs_v4/verification_corrections.json"
IM_END = "<|im_end|>"


def response_sha256(ids) -> str:
    return hashlib.sha256(json.dumps([int(t) for t in ids]).encode()).hexdigest()


def out(cls: str, evidence: str, verifier: str, original: dict | None = None) -> dict:
    if cls not in CLASSES:
        raise DMSError(f"{cls!r} is not a verdict class")
    return {"class": cls, "evidence": evidence, "verifier": verifier, "version": VERSION,
            "original": original or {}}


class Corrections:
    """Recorded corrections of the verbatim span rule, one per (item, exact response): the question, the reference,
    the response's answer, the span the response uses for it, the verdict and why. A correction applies only to the
    response it was read on (its sha256), never to another response of the same item."""

    def __init__(self, path: Path = CORRECTIONS):
        self.path = Path(path)
        doc = json.loads(self.path.read_text()) if self.path.is_file() else {"records": []}
        self.by = {(r["item_id"], r["response_sha256"]): r for r in doc["records"]}

    def get(self, item_id: str, ids) -> dict | None:
        return self.by.get((item_id, response_sha256(ids)))


def _norm(s: str) -> str:
    from aadistill.data.verify import normalize_text
    return normalize_text(s)


#: a number as ONE token: grouped thousands joined ('1,600' -> 1600), a decimal kept whole ('3.5' -> 3d5)
NUMBER_TOKEN = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def words(s: str) -> list[str]:
    """The span rule's normalisation as a word list (lower case, alphanumeric runs), every number kept WHOLE: the
    span rule splits '1,600' into '1 600' and '3.5' into '3 5', so '600' or '5' would match inside them."""
    s = NUMBER_TOKEN.sub(lambda m: " " + m.group(0).replace(",", "").replace(".", "d") + " ", s)
    return _norm(s).split()


def final_line_number(answer: str) -> str | None:
    """The single number on the answer's last non-empty line (currency, thousands separators and markup dropped);
    None when that line holds no number or more than one."""
    lines = [x for x in answer.strip().splitlines() if x.strip()]
    if not lines:
        return None
    #: grouped thousands only as \d{1,3}(,\d{3})+: '1, 2' is two numbers, never 12
    nums = re.findall(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", lines[-1].replace("$", ""))
    nums = [n.replace(",", "") for n in nums]
    return nums[0] if len(nums) == 1 else None


def reference_boxed(ref: str) -> str | None:
    m = re.findall(r"\\boxed\{([^{}]*)\}", ref)
    return m[-1].strip() if m else None


def numbers_equal(a: str, b: str) -> bool:
    try:
        from fractions import Fraction
        return Fraction(a.replace(",", "")) == Fraction(b.replace(",", "").replace("$", "").strip())
    except (ValueError, ZeroDivisionError):
        return False


ARTICLES = ("a", "an", "the")


def question_and_passage(user: str) -> tuple[str | None, str]:
    """(the question after the user message's last ``Question:``, the supplied passage before it); no question
    marker: (None, the message)."""
    parts = re.split(r"\n\s*Question\s*:", user)
    if len(parts) < 2:
        return None, user
    body = "\n".join(parts[:-1])
    return parts[-1].split("<|im_end|>")[0].strip(), body.split("Context:", 1)[-1]


def _occurs(passage: str, phrase: str) -> bool:
    return bool(phrase) and re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", passage) is not None


def choice_options(question: str | None, reference: str, passage: str) -> tuple[str, str] | None:
    """A CHOICE question -- 'Was A or B released first?', 'Which is older: A or B?', 'a democrat or a republican?' --
    whose one option is the reference: (the reference, the other option). The options are the question's own words on
    either side of ``or``, inside its clause (after the last ``,:;`` before it, before the first ``,?:;`` after it).
    The other option of a name is the longest run of the clause's words next to ``or`` that the passage writes
    verbatim; of a common word, the clause's words with a leading article dropped, as many words as the reference.
    None when the question offers no such pair (the type evidence is the question itself)."""
    if not question:
        return None
    g = words(reference)
    if not g:
        return None
    for m in re.finditer(r"\s+or\s+", question):
        left = re.split(r"[,:;]", question[:m.start()])[-1].split()
        right = re.split(r"[,?:;]", question[m.end():])[0].split()
        for ref_side, other_side, ref_left in ((left, right, True), (right, left, False)):
            wl = [words(x) for x in ref_side]
            flat = [w for ws in wl for w in ws]
            here = flat[-len(g):] if ref_left else flat[:len(g)]
            if here != g or not other_side:
                continue
            seen = " ".join(ref_side[-len(g):] if ref_left else ref_side[:len(g)])
            if seen[:1].isupper():
                runs = [other_side[:k] if ref_left else other_side[-k:] for k in range(len(other_side), 0, -1)]
                other = next((" ".join(r).strip("\"'“”") for r in runs if _occurs(passage, " ".join(r).strip("\"'“”"))),
                             None)
            else:
                ws = other_side[:len(g) + 1] if ref_left else other_side[-(len(g) + 1):]
                ws = ws[1:] if ws and ws[0].lower() in ARTICLES else ws[:len(g)] if ref_left else ws[-len(g):]
                other = " ".join(ws).strip("\"'“”")
                if reference.strip()[:1].isupper():
                    other = other[:1].upper() + other[1:]
            if other and words(other) and words(other) != g:
                return reference.strip(), other
    return None


CONCLUSION = re.compile(r"^\W*(?:therefore|thus|hence|so|in conclusion|in summary|overall)\b|\bthe answer is\b", re.I)
COMPARED = re.compile(r"\b(?:than|before)\b", re.I)
INVERTED = re.compile(r"\b(?:fewer|less|later|after|younger|smaller|lower|shorter|worse)\b", re.I)


def chosen_option(answer: str, options: tuple[str, str]) -> str | None:
    """The option a choice answer commits to. Its CONCLUSION decides: the last sentence led by therefore / thus /
    hence / so / in conclusion / in summary / overall, or holding 'the answer is', that names an option -- the one it
    names; naming both in a comparison ('X won more titles than Y', 'X was released before Y'), the one it names
    first, unless the comparison is inverted (fewer, less, later, after, ...: then no reading). Without such a
    sentence, the first sentence that names exactly one option, as a yes/no answer's leading word decides. None when
    neither reads one option."""
    sents = re.findall(r"[^.!?\n]+(?:[.!?]+|$)", answer)

    def named(sent):
        hits = []
        for o in options:
            m = re.search(rf"(?<!\w){re.escape(o)}(?!\w)", sent, flags=re.I)
            if m is not None or has_words(sent, o):
                hits.append((m.start() if m else len(sent), o))
        return [o for _, o in sorted(hits)]

    concl = [n for n in (named(x) for x in sents if CONCLUSION.search(x)) if n]
    if concl:
        last = concl[-1]
        sent = [x for x in sents if CONCLUSION.search(x) and named(x) == last][-1]
        if len(last) == 1:
            return last[0]
        return last[0] if COMPARED.search(sent) and not INVERTED.search(sent) else None
    return next((n[0] for n in (named(x) for x in sents) if len(n) == 1), None)


def has_words(text: str, phrase: str) -> bool:
    """``phrase``'s words appear as a contiguous run of WHOLE words of ``text`` ('no' is not in 'know', '3' is not in
    '13'); an empty phrase is never contained."""
    t, p = words(text), words(phrase)
    return bool(p) and any(t[i:i + len(p)] == p for i in range(len(t) - len(p) + 1))


def classify_static(cat: str, it: dict, rec: dict, raw: str, out_ids, gold: dict, *, injected: str | None = None,
                    reference_span: str | None = None, corrections: Corrections | None = None) -> dict:
    """The class of a non-tool response (``raw`` with its ``<|im_end|>``; ``out_ids`` its token ids). ``injected``:
    the passage entity an edit put in place of the reference (``reference_span``: how the positive wrote it, when
    not verbatim). ``corrections``: only for the ORIGINAL response (a correction is keyed by its exact ids)."""
    from stages.depth_margin_selection.pairs import _imports, _turn
    SB, GA, _TE, verify_answer_key, _ = _imports()
    if not raw.endswith(IM_END):
        return out("format_failure", "the response does not end on <|im_end|> (no natural termination)", "termination")
    text = raw[: -len(IM_END)]
    t = _turn(rec, text, out_ids, GA)
    uid = it["unit_id"].split("|")[0]
    if cat == "fluid":
        task = gold["fluid"][uid]
        s = SB.score_static(task, {**rec, "turns": [t]}, "v2")
        orig = {k: s.get(k) for k in ("answer_correct", "extracted", "boxed_present", "reason")}
        v = "score_battery.score_static@v2"
        if not s["boxed_present"]:
            return out("format_failure", "no \\boxed{} final answer", v, orig)
        if s["extracted"] is None:
            return out("format_failure", f"the boxed answer does not parse as {task['answer_type']}", v, orig)
        if s["answer_correct"]:
            return out("correct", "the boxed answer equals the gold key", v, orig)
        return out("wrong", f"the boxed answer reads {s['extracted']!r}; the gold key is {SB.gold_key_for(task, 'v2')!r}",
                   v, orig)
    parts = GA.split_turn(t)
    if parts is None:
        return out("format_failure", "the think block is not closed (no answer to read)", "generation_adapter.split_turn")
    answer = parts[1]
    if cat == "code":
        c = GA.external_answer(gold["code"][uid], answer)
        orig = {"state": c.state, "reason": c.reason}
        v = "generation_adapter.external_answer"
        if c.state == "correct":
            return out("correct", "the boxed answer equals the generator's gold", v, orig)
        if c.state == "unverifiable":
            return out("unverifiable", c.reason, v, orig)
        if c.reason == "wrong answer":
            return out("wrong", "the boxed answer parses and differs from the generator's gold", v, orig)
        return out("format_failure", c.reason, v, orig)
    src = gold["support"][uid]
    ref = src["messages"][-1]["content"]
    sample = {"group": src["group"], "source": src["source"], "messages": [{"role": "assistant", "content": ref}]}
    ok, why = verify_answer_key(sample, answer)
    orig = {"ok": bool(ok), "reason": why}
    v = "aadistill.data.verify.verify_answer_key"
    if cat == "math":
        if ok:
            return out("correct", "the answer key accepts it", v, orig)
        if why == "answer_mismatch":
            return out("wrong", "the final answer parses and differs from the reference", v, orig)
        if why == "no_boxed":
            #: DMS's extraction (dms_math_extract@v1): the unique number of the answer's last line, checked for
            #: mathematical equality with the reference's boxed value; anything ambiguous stays a format failure
            got = final_line_number(answer)
            want = reference_boxed(ref)
            if got is not None and want is not None:
                same = numbers_equal(got, want)
                return out("correct" if same else "wrong",
                           f"no \\boxed{{}}; the answer's last line states exactly one number, {got}, "
                           f"{'equal to' if same else 'different from'} the reference's {want} (dms_math_extract@v1)",
                           v + " + dms_math_extract@v1", {**orig, "extracted": got, "reference": want})
            return out("format_failure", "no \\boxed{} and no single number on the answer's last line", v, orig)
        if why == "no_final_number":
            return out("format_failure", why, v, orig)
        return out("unverifiable", why, v, orig)
    #: QA: DMS's own decision. The answer key's span rule tests containment on the normalised STRING ('3' inside
    #: '13' passes), so its acceptance is kept as the original result and re-decided here by whole words: a yes/no
    #: reference by the answer's leading word, any other reference as a contiguous run of whole words.
    g = words(ref)
    if src["group"] == "refusal_uncertainty":
        if ok:
            return out("correct", "the answer key's refusal rule accepts it", v, orig)
        return out("unverifiable", why, v, orig)
    question, passage = question_and_passage(src["messages"][-2]["content"]) if len(src["messages"]) >= 2 \
        else (None, "")
    opts = choice_options(question, ref, passage)
    if opts is not None:
        #: a choice question: containing the reference is not choosing it (the answer may name both options)
        pick = chosen_option(answer, opts)
        oc = {**orig, "choice": {"options": list(opts), "chosen": pick}}
        vc = v + " + the chosen option"
        if pick == opts[0]:
            return out("correct", f"a choice question: the answer commits to {pick!r}, the reference "
                                  "(`chosen_option`: its conclusion, else its first sentence naming one option)", vc, oc)
        if pick == opts[1] and (injected is None or words(injected) == words(pick)):
            return out("wrong", f"a choice question: the answer commits to {pick!r}, the question's other option; "
                                f"the reference is {opts[0]!r} (`chosen_option`)", vc, oc)
        c = corrections.get(it["item_id"], out_ids) if corrections is not None and injected is None else None
        if c is not None:
            return out(c["verdict"], f"recorded correction: {c['rationale']}", vc + " + " + VERSION + " correction",
                       {**oc, "correction": {k: c[k] for k in ("response_answer", "reference", "verdict")}})
        return out("unverifiable", "a choice question whose answer commits to neither option by `chosen_option`'s "
                                   "reading", vc, oc)
    if g in (["yes"], ["no"]):
        lead = (words(answer) or [""])[0]
        if injected is None and lead == g[0]:
            return out("correct", f"the answer leads with {lead!r}, the reference", v + " + the leading word", orig)
    elif injected is None and (has_words(answer, ref) or (reference_span and has_words(answer, reference_span))):
        return out("correct", "the answer writes the reference as whole words", v + " + whole words", orig)
    c = corrections.get(it["item_id"], out_ids) if corrections is not None and injected is None else None
    if c is not None:                   #: a recorded reading of THIS response decides before any string fallback
        return out(c["verdict"], f"recorded correction: {c['rationale']}", v + " + " + VERSION + " correction",
                   {**orig, "correction": {k: c[k] for k in ("response_answer", "reference", "verdict")}})
    if g not in (["yes"], ["no"]) and injected is None and ok:
        return out("unverifiable", "the answer key's containment matched only inside a longer word or number; "
                                   "no whole-word reference", v + " + whole words", orig)
    if g in (["yes"], ["no"]):
        lead = (words(answer) or [""])[0]
        if lead in ("yes", "no") and lead != g[0] and (injected is None or lead == _norm(injected)):
            return out("wrong", f"the answer leads with {lead!r}; the reference is {g[0]!r}", v + " + the leading word",
                       orig)
        return out("unverifiable", f"{why}: the answer does not lead with yes or no", v, orig)
    if injected is not None:
        span = reference_span or ref
        if has_words(answer, injected) and not has_words(answer, ref) and not has_words(answer, span):
            return out("wrong", f"the answer names {injected!r}, a value of the reference's type distinct from the "
                                f"reference {ref.strip()!r}, and not the reference", v + " + the injected value", orig)
        return out("unverifiable", f"{why}: the answer names neither the injected value alone nor the reference", v,
                   orig)
    return out("unverifiable", f"{why}: the verbatim span rule cannot tell a paraphrase from an error", v, orig)


# ---- tool turns -------------------------------------------------------------------------------------------------

def classify_tool_positive(kind: str, task: dict, checks: dict, *, step_gold_for_turn: bool) -> dict:
    """A recorded tool turn: what its task's own evidence decides about it (never upgraded from episode admission).
    A call without a step gold and every answer stay ``unverifiable`` here; an original turn's content is decided
    only by its recorded reading (`pairs.TOOL_READING`, bound to the response's sha256). A field word near a value
    only locates it and is never evidence."""
    v = "tool_episodes.verify (tool_verification@v2)"
    orig = {"checks": checks}
    if kind == "call" and step_gold_for_turn:
        if checks.get("step_gold") is True:
            return out("correct", "the call equals the task's step gold", v, orig)
        return out("wrong", "the call differs from the task's step gold", v, orig)
    if kind == "no_tool":
        if checks.get("tool_selection") is True:
            return out("correct", "the turn makes no call, as the no-tool task requires (tool selection); its "
                                  "text is not checked", v, orig)
        return out("wrong", "the turn calls a tool in a no-tool task", v, orig)
    if kind == "call":
        return out("unverifiable", "no gold decides this call: the episode is admitted at protocol, schema, recorded "
                                   "execution and target-tool recall only", v, orig)
    return out("unverifiable", "no gold decides this answer's content: the episode is admitted at protocol, schema, "
                               "recorded execution and target-tool recall only", v, orig)


NUM = re.compile(r"-?\d+(?:\.\d+)?")
