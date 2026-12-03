"""dms_verify@v2: what a task's own evidence says about ONE response, in four classes (CPU, $0).

A verifier's refusal is not evidence that a response is wrong. Each response is classified as

* ``correct`` -- the task's gold accepts it (the fluid canonical answer key, the math answer key, the code
  comparator, a QA gold span, a tool step gold), or a recorded correction says so (`Corrections`);
* ``wrong`` -- the task's evidence shows an error: a final answer that parses and differs from the gold, a call that
  differs from the step gold, a reported value that contradicts a recorded tool response or the user's request, a QA
  answer that names an injected passage entity instead of the gold, a no-tool task answered with a call; or a
  recorded correction with its rationale;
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

VERSION = "dms_verify@v2"
CLASSES = ("correct", "wrong", "unverifiable", "format_failure")
CORRECTIONS = REPO / "data/stages/stage-1/depth_margin_selection/pairs_v2/verification_corrections.json"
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
    if ok:
        return out("correct", "the answer key accepts it", v, orig)
    if cat == "math":
        if why == "answer_mismatch":
            return out("wrong", "the final answer parses and differs from the reference", v, orig)
        if why in ("no_boxed", "no_final_number"):
            return out("format_failure", why, v, orig)
        return out("unverifiable", why, v, orig)
    #: QA (span rule): a missing verbatim span is not evidence of an error
    if injected is not None:
        a, g, x = _norm(answer), _norm(ref), _norm(injected)
        sp = _norm(reference_span) if reference_span else g
        if x and x in a and g not in a and sp not in a:
            return out("wrong", f"the answer names {injected!r}, a passage entity distinct from the reference "
                                f"{ref.strip()!r}, and not the reference", v + " + the injected entity", orig)
        return out("unverifiable", f"{why}: the answer names neither the injected entity alone nor the reference", v,
                   orig)
    c = corrections.get(it["item_id"], out_ids) if corrections is not None else None
    if c is not None:
        return out(c["verdict"], f"recorded correction: {c['rationale']}", v + " + " + VERSION + " correction",
                   {**orig, "correction": {k: c[k] for k in ("response_answer", "reference", "verdict")}})
    return out("unverifiable", f"{why}: the verbatim span rule cannot tell a paraphrase from an error", v, orig)


# ---- tool turns -------------------------------------------------------------------------------------------------

def classify_tool_positive(kind: str, task: dict, checks: dict, *, step_gold_for_turn: bool) -> dict:
    """A recorded tool turn: what its task's own checks decide about it (never upgraded from episode admission)."""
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
