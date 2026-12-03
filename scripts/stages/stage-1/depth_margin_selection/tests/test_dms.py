"""depth_margin_selection on the dev box ($0), against the defects the review of 948d4e6c named:

* a verifier's refusal is not an error: a paraphrase, a missing ``\\boxed{}``, a call no replay records are never a
  negative; only an evidence-backed ``wrong`` is (and only ``correct`` is a positive);
* the original task is kept whole: weights are the full set's, frozen; an incomplete set, a missing domain or other
  weights are refused by the formal entry BEFORE any teacher loads; the wrong teacher is refused by its bytes;
* responses of different lengths: a short negative scores only its own tokens, a long one stops at the placement's
  cut (8,192 or a fragment's), EOS is an ordinary scored token, a cut before the divergence leaves identical tokens,
  a derived positive is branched from the original context; counts and normalisers agree;
* resume: sealed generation shards, the init state machine, the search journal (tests/test_search.py);
* the execution chain refuses without a grant and the selection refuses a contract that is not approved.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    sys.path.insert(0, str(REPO / _p))

from stages.depth_margin_selection import contract as C  # noqa: E402
from stages.depth_margin_selection import gen_driver as GD  # noqa: E402
from stages.depth_margin_selection import generation as G  # noqa: E402
from stages.depth_margin_selection import inits as I  # noqa: E402
from stages.depth_margin_selection import pairs as P  # noqa: E402
from stages.depth_margin_selection import rows as R  # noqa: E402
from stages.depth_margin_selection.common import ARMS, DMSError, design  # noqa: E402

LOCAL = P.ITEMS.is_file() and P.TOKENIZER_DIR.is_dir()
needs_local = pytest.mark.skipif(not LOCAL, reason="the calibration file and tokenizer are local to the dev box")


@pytest.fixture(scope="module")
def pairs():
    return P.load()


@pytest.fixture(scope="module")
def items():
    return P.load_items()


@pytest.fixture(scope="module")
def ctx(pairs):
    from stages.depth_margin_selection import freeze as F
    return F.Context(pairs)


# ---- verification: four classes ------------------------------------------------------------------------------------

@needs_local
def test_a_paraphrase_is_unverifiable_never_wrong(items, pairs):
    """hotpot-000165: the right event, not the asked name -- the span rule refuses it; that is not an error."""
    r = pairs["hotpot-000165|H-N"]
    assert r["original"]["class"] == "unverifiable"
    assert r["original"]["original"]["reason"] == "gold_span_missing"
    assert r["positive"]["source"] == "derived" and r["negative"]["status"] == "awaits_positive"
    #: a corrected paraphrase is correct only through its recorded correction, the verifier's result kept beside it
    c = pairs["squad_v2-015913|H-N"]["original"]
    assert c["class"] == "correct" and c["original"]["ok"] is False and "correction" in c["original"]


@needs_local
def test_a_missing_box_is_a_format_failure_never_wrong(ctx, pairs):
    """No \\boxed{} is never wrong for that alone. Round 4: dms_math_extract@v1 reads the single number of the answer's
    last line against the reference's boxed value (openmath-002937 and -003616 state 39 and 495); none, or two, stays a
    format failure. The outputs are never rewritten."""
    for iid, want in (("openmath-002937|H-N", "39"), ("openmath-003616|H-N", "495")):
        o = pairs[iid]["original"]
        assert o["class"] == "correct" and o["original"]["reason"] == "no_boxed" and o["original"]["extracted"] == want
    iid = "openmath-002937|H-N"
    assert _static(ctx, iid, "math", "It is 39 or 40.", "\\boxed{39}")["class"] == "format_failure"
    assert _static(ctx, iid, "math", "We get\n40.", "\\boxed{39}")["class"] == "wrong"
    assert _static(ctx, iid, "math", "We get\n39.", "\\boxed{39}")["class"] == "correct"
    assert all(r["negative"]["mechanism"] == "after_derived_positive" for r in pairs.values()
               if r["original"]["class"] == "format_failure")


@needs_local
def test_every_negative_is_shown_wrong_and_every_positive_correct(pairs):
    for r in pairs.values():
        n = r["negative"]
        if n["status"] == "built":
            assert n["verdict"]["class"] == "wrong", r["item_id"]
            assert n["tokens"][-1] == G.IM_END_ID
        if r["positive"]["status"] == "verified":
            assert r["positive"]["verdict"]["class"] == "correct"
        if r["original"]["class"] == "wrong":
            assert n["mechanism"] == "original_wrong" and r["positive"]["source"] == "derived"


@needs_local
def test_a_call_without_a_replay_record_is_not_evidence(pairs):
    """Toucan calls have no step gold: an argument edit counts only against the user's request, never because the
    changed call has no recorded response; their positives stay unverified content (admission is not correctness)."""
    for r in pairs.values():
        if r["category"] == "tool" and r.get("tool_turn") == "call" and r["mode"] == "H-N":
            n = r["negative"]
            if n["status"] == "built":
                assert n["mechanism"] in ("tool_argument", "request_value", "original_wrong")
                assert "replay" not in n["verdict"]["evidence"] or "is not the evidence" in n["verdict"]["evidence"]
                if n["mechanism"] == "request_value":
                    #: bound to its field: the request states the value for it, or (v4) decides it in its own words
                    #: as the turn's tool reading binds -- never a field word merely near a value
                    ev = n["verdict"]["evidence"]
                    assert "for `" in ev or ("decides `" in ev and "the tool reading's binding" in ev)


def test_a_request_word_swap_is_never_evidence_and_a_field_bound_value_is():
    """v3 (review of fc265819): 'ephemeral' -> 'temporary' was taken from the same request; a different string that
    appears in the request is not an error. Only a value the request states FOR THAT FIELD, changed to a value of the
    same type the request does not state, is."""
    from stages.teacher_modes import tool_episodes as TE
    from aadistill.data.tool_calls import parse_tool_calls
    task = {"tools": [{"function": {"name": "get_definitions", "parameters": {"properties": {"word": {}}}}},
                      {"function": {"name": "forecast", "parameters": {"properties": {"days": {}}}}}]}
    word = '<tool_call>\n{"name": "get_definitions", "arguments": {"word": "ephemeral"}}\n</tool_call>'
    req = 'I saw the word "ephemeral"; it seems similar to "temporary". Define it.'
    assert P.tool_call_edits(word, task, req, TE, parse_tool_calls, has_gold=False) == []
    days = '<tool_call>\n{"name": "forecast", "arguments": {"days": 7}}\n</tool_call>'
    e = P.tool_call_edits(days, task, "Give me the forecast for the next 7 days.", TE, parse_tool_calls, has_gold=False)
    assert [(x["from"], x["to"]) for x in e] == [(7, 8)] and "for `days`" in e[0]["evidence"]
    assert P.tool_call_edits(days, task, "the next 7 days, or 8 days", TE, parse_tool_calls, has_gold=False) == []
    assert P.tool_call_edits(days, task, "I have 7 kids; what is the weather?", TE, parse_tool_calls,
                             has_gold=False) == []          #: 7 is stated, but not for `days`


def test_replacements_keep_the_semantic_type_and_unit():
    ctx = ("Context: Founded in 1863 by Alexander Bell, the firm grew for five months and then two years. Revenue "
           "was $3.5 billion, then $2.1 billion and $400 million; margins 30.69% and 12%. Harvard University and "
           "Yale University. The Clinton Fund met.\nQuestion: x")
    #: v4 (approved 2026-12-03): a counterfactual of the reference's own type, unit and format -- never 'two years',
    #: a name, a firm or 30.69%
    assert P.qa_distractors(ctx, "five months")[0] == "six months"
    assert P.qa_distractors(ctx, "$3.5 billion")[0] == "$3.6 billion"
    assert all(P.value_type(x) == ("percent",) for x in P.qa_distractors(ctx, "12.5%"))
    assert P.qa_distractors(ctx, "1901")[0] == "1902"
    assert P.qa_distractors(ctx, "Harvard University") == ["Yale University"]
    assert P.qa_distractors(ctx, "speech balloons") == []                    #: no confirmable type: unresolved
    assert P.value_type("three") == ("count", False) and P.value_type("December 13, 2013") == ("date",)


def test_grids_keep_their_shape_and_numbers_match_whole():
    from stages.depth_margin_selection import verdicts as V
    assert P.wrong_values("001 / 000 / 000")[0] == "001 / 000 / 001"         #: one cell, zeros and shape kept
    assert P._bump(P.NUM.search("007")) == "008"
    assert P.find_value("13 apples and 3 pears", "3") == 14
    assert not V.has_words("I do not know", "no") and V.has_words("No, it is not.", "no")
    assert not V.has_words("in 13 days", "3") and V.has_words("in 3 days", "3")


# ---- round 4: the QA verdict entry, choice questions, counterfactual values, terminal edits ----------------------

def _qa(ctx, iid, answer, reference, injected=None):
    return _static(ctx, iid, "qa", answer, reference, injected)


def _static(ctx, iid, cat, answer, reference, injected=None):
    """``answer`` as the answer part of the real turn ``iid`` (its own think block kept), judged against
    ``reference`` through the REAL entry `verdicts.classify_static` (the answer key's own verifier inside it)."""
    import copy
    from stages.depth_margin_selection import verdicts as V
    it = ctx.items[iid]
    raw = ctx.tok.decode(it["ids"][it["tags"]["assistant"][0] + 1:], skip_special_tokens=False)
    head = raw.rsplit(P.THINK_CLOSE, 1)[0] + P.THINK_CLOSE + "\n\n" if P.THINK_CLOSE in raw else ""
    text = head + answer + P.IM_END
    uid = it["unit_id"].split("|")[0]
    src = copy.deepcopy(ctx.gold["support"][uid])
    src["messages"][-1]["content"] = reference
    gold = {**ctx.gold, "support": {**ctx.gold["support"], uid: src}}
    ids = ctx.tok.encode(text, add_special_tokens=False)
    return V.classify_static(cat, it, ctx.recs[iid], text, ids, gold, injected=injected)


@needs_local
def test_the_answer_keys_containment_is_never_correctness_by_itself(ctx):
    """Round 4, the brief's case: the answer key's span rule accepts '3' inside '13' (string containment); its result
    is kept as the original verifier's, and DMS decides by whole words -- through the real classify_static."""
    iid = "squad_v2-016860|H-N"
    v = _qa(ctx, iid, "It took 13 days.", "3")
    assert v["original"]["ok"] is True and v["class"] != "correct"
    assert _qa(ctx, iid, "It took 3 days.", "3")["class"] == "correct"
    assert _qa(ctx, iid, "About 1,600 people.", "600")["class"] != "correct"      #: grouped digits are one number
    assert _qa(ctx, iid, "About 1,600 people.", "1600")["class"] == "correct"
    assert _qa(ctx, iid, "It costs $3.5 billion.", "5 billion")["class"] != "correct"
    assert _qa(ctx, iid, "The band formed in 1863.", "1863")["class"] == "correct"
    assert _qa(ctx, iid, "The bands formed late.", "band")["class"] != "correct"     #: 'band' inside 'bands'
    #: yes/no by the leading word: 'know' holds 'no', and a leading 'No' is wrong against 'yes'
    assert _qa(ctx, iid, "Yes, both are.", "yes")["class"] == "correct"
    assert _qa(ctx, iid, "I do not know.", "no")["class"] == "unverifiable"
    assert _qa(ctx, iid, "No, they are not.", "yes")["class"] == "wrong"
    #: an injected counterfactual value decides a negative only when the answer names it and not the reference
    assert _qa(ctx, iid, "It took 201 people.", "200", injected="201")["class"] == "wrong"
    assert _qa(ctx, iid, "201 or 200 people.", "200", injected="201")["class"] != "wrong"


@needs_local
def test_a_choice_answer_is_read_by_the_option_it_commits_to(ctx, pairs):
    """Naming both options is not choosing the reference: hotpot-001079's teacher concludes 'Winnie the Pooh (2011)
    was released before The Jungle Book (1994)' -- wrong, though it writes the reference as whole words."""
    from stages.depth_margin_selection import verdicts as V
    o = ("Jonathan Stark", "Henri Leconte")
    assert V.chosen_option("Henri Leconte won 1. Jonathan Stark won 2. Therefore, Jonathan Stark won more titles "
                           "than Henri Leconte.", o) == "Jonathan Stark"
    assert V.chosen_option("Therefore, Henri Leconte won fewer titles than Jonathan Stark.", o) is None
    assert V.chosen_option("Jonathan Stark won more. Henri Leconte was French.", o) == "Jonathan Stark"
    assert V.choice_options("Was Winnie the Pooh or The Jungle Book released first?", "The Jungle Book",
                            "Winnie the Pooh is ... The Jungle Book") == ("The Jungle Book", "Winnie the Pooh")
    assert V.choice_options("Was he a democrat or a republican?", "Democrat", "") == ("Democrat", "Republican")
    assert V.choice_options("What do customers seek at restaurants or taverns?", "food and drink", "") is None
    r = pairs["hotpot-001079|H-N"]
    assert r["original"]["class"] == "wrong" and r["original"]["original"]["choice"]["chosen"] == "Winnie the Pooh"
    #: the negative of a choice question exchanges the two options: coherent, and committed to the other one
    n = pairs["hotpot-000005|H-N"]["negative"]
    text = ctx.tok.decode(n["tokens"], skip_special_tokens=False)
    assert n["edit"]["to"] == "Henri Leconte" and n["edit"]["exchanged_options"] == 2
    assert "Therefore, Henri Leconte won more Grand Slam titles than Jonathan Stark" in text


def test_counterfactual_values_keep_type_unit_and_format():
    """Round 4 (approved): a same-type value moved from the reference itself -- it need not be in the passage, and a
    value the passage states is skipped; the format (width, grouping, unit, number word, ordinal) is kept."""
    body = "The trip took five months and the hall seats 201 people; Lincoln spoke in 1863."
    assert P.numeric_counterfactuals("five months", body)[0] == "six months"
    assert P.numeric_counterfactuals("200 people", body)[0] == "199 people"          #: 201 is stated: skipped
    assert P.numeric_counterfactuals("1863", "") [0] == "1864"
    assert P.numeric_counterfactuals("one kilometre", "")[:1] == ["two kilometres"]
    assert P.numeric_counterfactuals("7,585", "")[0] == "7,586"
    assert P.numeric_counterfactuals("9th century", "")[0] == "10th century"
    #: a list's comma is not a thousands separator: '(0, \\infty)' keeps its comma
    assert [m.group(0) for m in P.NUMBERISH.finditer("(0, \\infty) and 1,2")] == ["0", "1", "2"]
    from stages.depth_margin_selection import verdicts as V
    assert V.final_line_number("so the total is\n39.") == "39" and V.final_line_number("1, 2") is None
    assert V.final_line_number("Total: $1,234.") == "1234"


def test_a_name_takes_its_type_only_from_its_own_whole_subject():
    body = ("The Funtastic World of Hanna-Barbera (replaced by Jimmy Neutron's Nicktoon Blast) is a ride at Universal "
            "Studios. Jimmy Neutron's Nicktoon Blast is a ride too. Yorkshire (in England) is a county.")
    assert P.copula_type(body, "The Funtastic World of Hanna-Barbera") == "ride"
    assert P.copula_type(body, "Jimmy") is None                    #: inside another subject's name or parenthesis
    assert P.copula_type(body, "England") is None


@needs_local
def test_terminal_edits_are_recorded_edits_of_verified_responses(ctx):
    """Round 4 (approved): an edited derived response -- the verified response with only its final answer replaced
    by a minimal value of the same format, shown wrong; recorded with its source, position, values and evidence;
    never called a teacher error or a process error."""
    from stages.depth_margin_selection import assemble as A
    from stages.depth_margin_selection.verdicts import response_sha256
    rows = P.load(A.OUT / "pairs.jsonl")
    seen = 0
    for iid, r in rows.items():
        n = r["negative"]
        if n.get("mechanism") != "terminal_edit":
            continue
        e = n["edit"]
        it = ctx.items[iid]
        src = (list(r["positive"]["tokens"]) if r["positive"]["source"] == "derived"
               else list(it["ids"][r["response"]["start"]:]))
        assert r["positive"]["status"] == "verified" and e["source_response_sha256"] == response_sha256(src)
        assert n["contrast"] == "terminal_answer" and "not a teacher generation, not a process error" in n["origin"]
        assert n["verdict"]["class"] == "wrong" and n["tokens"][-1] == G.IM_END_ID and e["from"] != e["to"]
        a = ctx.tok.decode(src, skip_special_tokens=False)
        b = ctx.tok.decode(n["tokens"], skip_special_tokens=False)
        if e["where"] == "call":                  #: a thinking call turn: only its final call's argument changes
            assert a.rsplit(P.THINK_CLOSE, 1)[0] == b.rsplit(P.THINK_CLOSE, 1)[0]
            assert json.dumps(e["to"]) in b.rsplit(P.THINK_CLOSE, 1)[1] or str(e["to"]) in b
        elif not e.get("exchanged_options"):
            assert b == a[:e["char_offset"]] + a[e["char_offset"]:].replace(e["from"], e["to"], e["occurrences"])
        assert n["tokens"][:e["token_offset"]] == src[:e["token_offset"]]
        seen += 1
    assert seen > 50


@needs_local
def test_tool_content_is_decided_by_its_reading_never_by_a_field_window(pairs, items):
    """Round 4: a field word near a value only locates it. A tool turn's content is correct or wrong only by the
    recorded reading bound to its response's sha256 (or a step gold / the no-tool rule); unverified tool positives
    stay closed."""
    from stages.depth_margin_selection.verdicts import response_sha256
    by = {it["item_id"]: it for it in items}
    reading = {r["item_id"]: r for r in json.loads(P.TOOL_READING.read_text())["records"]}
    assert {"request_explicit", "request_derivable", "tool_result_supported"} <= {r["basis"] for r in reading.values()}
    for iid, r in pairs.items():
        if r["category"] != "tool":
            continue
        ev = r["original"]["evidence"]
        assert "for its own field" not in ev
        if iid in reading:
            it = by[iid]
            assert reading[iid]["response_sha256"] == response_sha256(it["ids"][r["response"]["start"]:])
            assert ev.startswith("tool reading") and r["original"]["class"] == reading[iid]["verdict"]
    assert C.load()["accept"]["unverified_tool_positives"] is None


def test_a_relay_takeover_hashes_a_regular_config_by_its_bytes(tmp_path):
    """Round 4: the weights are LFS objects (their recorded sha256); config.json is a regular small file with no LFS
    hash -- its content sha256 is read from its bytes, so a finished upload is recognised and a changed one is not."""
    import hashlib
    from types import SimpleNamespace as NS
    cfg = tmp_path / "config.json"
    cfg.write_bytes(b'{"num_hidden_layers": 16}')
    infos = [NS(path="p/init/model.safetensors", lfs=NS(sha256="a" * 64), size=10 ** 9),
             NS(path="p/init/config.json", lfs=None, size=cfg.stat().st_size)]
    got = I.content_sha256(["p/init/model.safetensors", "p/init/config.json", "p/init/missing"], infos,
                           lambda path: cfg)
    assert got == {"p/init/model.safetensors": "a" * 64,
                   "p/init/config.json": hashlib.sha256(cfg.read_bytes()).hexdigest(), "p/init/missing": None}
    big = [NS(path="p/x.bin", lfs=None, size=I.SMALL_FILE + 1)]
    assert I.content_sha256(["p/x.bin"], big, lambda path: 1 / 0) == {"p/x.bin": None}   #: never downloaded
    rec = {"arm": ARMS[0], "checkpoint": {"artifact_digest": "f" * 64,
                                          "files_sha256": {"model.safetensors": "a" * 64,
                                                           "config.json": hashlib.sha256(cfg.read_bytes()).hexdigest()},
                                          "bytes": {"model.safetensors": 10 ** 9, "config.json": 25}}}
    _root, prefix = I.prefix_of(ARMS[0], rec)
    lfs_and_regular = [NS(path=f"{prefix}/init/model.safetensors", lfs=NS(sha256="a" * 64), size=10 ** 9),
                       NS(path=f"{prefix}/init/config.json", lfs=None, size=25)]
    held = I.relay_holds(rec, lister=lambda ps: I.content_sha256(ps, lfs_and_regular, lambda path: cfg))
    assert held is not None and held["recovered"] is True
    cfg.write_bytes(b'{"num_hidden_layers": 17}')
    assert I.relay_holds(rec, lister=lambda ps: I.content_sha256(ps, lfs_and_regular, lambda path: cfg)) is None


@needs_local
def test_the_v4_candidate_reuses_outputs_and_records_every_change():
    from stages.depth_margin_selection import assemble as A
    man = json.loads((A.OUT / "manifest.json").read_text())
    assert man["generated_anything"] is False and man["verification"] == "dms_verify@v4"
    assert P.sha256_bytes((A.OUT / "pairs.jsonl").read_bytes()) == man["pairs_sha256"]
    ch = {c["item_id"]: c for c in json.loads((A.OUT / "changes.json").read_text())["changes"]}
    assert ch["hotpot-001079|H-N"]["changed"]["original"] == ["correct", "wrong"]
    assert all(c["why"] for c in ch.values())
    rows = P.load(A.OUT / "pairs.jsonl")
    assert len(rows) == 558 and man["data_status"] == "INCOMPLETE"


def test_choose_takes_only_the_wanted_class():
    reqs = [{"request_id": f"r{s}", "kind": "continuation", "item_id": "x", "candidate": 0, "sample": s, "seed": s,
             "fixed_response": [1], "candidate_kind": "final_answer", "contrast": "terminal_answer"} for s in range(5)]
    outs = {"r0": [2], "r1": [2, G.IM_END_ID], "r2": [3, G.IM_END_ID], "r3": [4, G.IM_END_ID], "r4": [5, G.IM_END_ID]}
    verdict = {2: "correct", 3: "unverifiable", 4: "format_failure", 5: "wrong"}

    def classify(iid, kind, r, ids):
        return {"class": verdict[ids[1]]}
    got = G.choose({}, reqs, outs, classify)["x"]["negative"]
    assert got["status"] == "built" and got["request_id"] == "r4"
    assert [a["outcome"] for a in got["attempts"]] == ["not_natural", "correct", "unverifiable", "format_failure",
                                                       "wrong"]
    pos = [{**r, "kind": "positive_resample"} for r in reqs]
    got = G.choose({}, pos, outs, classify)["x"]["positive"]
    assert got["request_id"] == "r1"
    #: round 2's kind carries its contrast too (a missing field stopped round 2's first apply)
    r2 = [{**r, "kind": "continuation_on_derived"} for r in reqs]
    got = G.choose({}, r2, outs, classify)["x"]["negative"]
    assert got["request_id"] == "r4" and got["contrast"] == "terminal_answer"
    none = G.choose({}, reqs[:3], {"r1": [3, G.IM_END_ID]}, classify)["x"]["negative"]
    assert none["status"] == "unresolved" and none["attempts"][0]["outcome"] == "missing"


@needs_local
def test_injection_points_are_computed_results_not_labels(items, pairs):
    """The computed-result heuristic never takes a step number, a row label or an example index."""
    tok = P.tokenizer()
    by = {it["item_id"]: it for it in items}
    seen = 0
    for r in pairs.values():
        for c in (r["negative"].get("candidates") or []):
            if c["kind"] != "computed_result":
                continue
            it = by[r["item_id"]]
            raw = tok.decode(it["ids"][r["response"]["start"]:], skip_special_tokens=False)
            left = raw[raw.rfind("\n", 0, c["char_offset"]) + 1:c["char_offset"]]
            assert P.RESULT_AFTER.search(left), left[-40:]
            assert not any(w in left.lower().split()[-1:] for w in ("step", "row", "example", "input"))
            seen += 1
    assert seen > 50
    assert P.computed_result("### Step 1: add\n", 100) is None
    assert P.computed_result("Row 3: 0 0 5\n", 100) is None
    assert P.computed_result("So 3 + 0 + 2 = 5. Then", 100).group(0) == "5"


# ---- the data contract --------------------------------------------------------------------------------------------

def _items(n_dom=5):
    out = []
    for d in range(n_dom):
        for s, n in (("a|H-N", 2), ("b|H-T", 3)):
            for k in range(n):
                out.append({"item_id": f"d{d}{s}{k}", "domain": f"d{d}", "subtype": f"d{d}{s}", "mode": s[-3:]})
    return out


def test_weights_are_the_full_sets_and_frozen():
    its = _items()
    w = C.full_set_weights(its)
    assert abs(sum(w.values()) - 1) < 1e-12
    assert w["d0a|H-N0"] == pytest.approx(1 / 5 / 2 / 2) and w["d0b|H-T0"] == pytest.approx(1 / 5 / 2 / 3)
    #: removing a turn does not renormalise the others: it changes the frozen identity, which the contract refuses
    assert C.weights_sha256(C.full_set_weights(its[1:])) != C.weights_sha256(w)


def _row(iid, ready=True):
    return {"item_id": iid, "positive": {"source": "original", "status": "verified", "verdict": {"class": "correct"}},
            "negative": {"status": "built" if ready else "needs_generation", "mechanism": "answer_span",
                         "contrast": "answer_substitution", "verdict": {"class": "wrong"}}}


def test_the_contract_refuses_an_incomplete_set_a_missing_domain_or_other_weights(tmp_path):
    its = _items()
    good = {"schema": C.SCHEMA, "status": "APPROVED", "approved_by": "maintainer", "turns": len(its),
            "weights_sha256": C.weights_sha256(C.full_set_weights(its)),
            "accept": {"mechanisms": list(C.MECHANISMS), "contrasts": list(C.CONTRASTS)}}
    f = tmp_path / "frozen.jsonl"

    def frozen(rows):
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return {**good, "frozen": {"path": str(f), "sha256": C.sha256_file(f)}}
    con = frozen([_row(it["item_id"]) for it in its])
    assert C.problems(con, its, f) == []
    con = frozen([_row(it["item_id"], ready=it["domain"] != "d3") for it in its])        #: a domain not ready
    assert any("not ready" in b for b in C.problems(con, its, f))
    con = frozen([_row(it["item_id"]) for it in its])
    assert any("weights" in b for b in C.problems({**con, "weights_sha256": "x"}, its, f))
    assert any("not APPROVED" in b for b in C.problems({**con, "status": "PROPOSED"}, its, f))
    f.write_text(f.read_text() + "\n")                                                       #: not the named bytes
    assert any("not the frozen pair set" in b for b in C.problems(con, its, f))
    con = frozen([{**_row(it["item_id"]), "positive": {"source": "original", "status": "unverified_content"}}
                  for it in its])
    assert any("unverified tool content" in b for b in C.problems(con, its, f))
    con["accept"] = {**con["accept"], "unverified_tool_positives": True}
    assert C.problems(con, its, f) == []


@needs_local
def test_the_committed_contract_is_proposed_and_the_entry_refuses_it(items):
    con = C.load()
    assert con["status"] == "PROPOSED" and con["frozen"] is None
    assert con["weights_sha256"] == C.weights_sha256(C.full_set_weights(items))
    with pytest.raises(DMSError, match="not APPROVED"):
        C.require(items, None)


@needs_local
def test_the_selection_driver_refuses_before_loading_the_teacher(tmp_path, monkeypatch):
    from stages.depth_margin_selection import driver as DRV
    from stages.depth_margin_selection import teacher as T

    def no(*a, **k):
        raise AssertionError("the teacher was loaded")
    monkeypatch.setattr(T, "load", no)
    with pytest.raises(DMSError, match="data contract refuses"):
        DRV.run(tmp_path / "out", tmp_path / "work", "cpu", DRV.Status(tmp_path / "st"), "t")


def test_the_wrong_teacher_is_refused_by_its_bytes(tmp_path):
    from stages.depth_margin_selection import teacher as T
    ident = T.identity_doc()
    for s in ident["weight_shards"]:
        (tmp_path / s["file"]).write_bytes(b"not the teacher")
    with pytest.raises(Exception, match="not the hybrid teacher"):
        T.check(tmp_path)


@needs_local
def test_the_pair_set_keeps_every_turn_and_rebuilds(items, pairs):
    assert set(pairs) == {it["item_id"] for it in items} and len(pairs) == 558
    man = json.loads((P.OUT / "manifest.json").read_text())
    assert man["uses_eval_set_1"] is False and man["enters_stage3_training"] is False
    assert P.sha256_bytes((P.OUT / "pairs.jsonl").read_bytes()) == man["pairs_sha256"]
    for r in pairs.values():
        if r["negative"]["status"] == "unresolved":
            assert r["negative"]["reason"]


# ---- lengths, truncation, EOS ------------------------------------------------------------------------------------

def _pl(row_start, length, final, item=0):
    return R.Placement(item=item, row_start=row_start, length=length, final=final)


def test_short_and_long_responses_score_only_what_their_placement_holds():
    a, orig = 3, [10, 11, 12, 13, G.IM_END_ID]                  #: prompt 3 tokens, response 5 (EOS last)
    row = R.PackedRow(ids=list(range(100, 103)) + orig + [7] * 4, placements=[], scored={0: list(range(3, 8))})
    final = _pl(0, a + len(orig), True)
    br: list = []
    #: the original: its own five row positions, EOS included
    assert R.placement_response(row, final, a, orig, orig, br).row_targets == (3, 4, 5, 6, 7)
    #: a SHORT negative: shares 2, then 2 of its own (EOS) -- 4 scored positions, never the positive's 5
    short = [10, 11, 99, G.IM_END_ID]
    r = R.placement_response(row, final, a, orig, short, br)
    assert r.row_targets == (3, 4) and br[-1].start == 5 and br[-1].tokens == (99, G.IM_END_ID) and r.n == 4
    #: a LONG negative in a final placement stops at the registered 8,192 (here the branch fits)
    long = [10, 11, 12, 13, 50, 51, 52, G.IM_END_ID]
    r = R.placement_response(row, final, a, orig, long, br)
    assert br[-1].start == 7 and len(br[-1].tokens) == 4 and r.n == 8
    #: a derived positive differing from its first token is a branch from the response start (original context)
    der = [77, 78, G.IM_END_ID]
    r = R.placement_response(row, final, a, orig, der, br)
    assert r.row_targets == () and br[-1].start == 3 and r.n == 3


def test_a_fragment_cuts_both_responses_at_the_same_position():
    a, orig = 3, [10, 11, 12, 13, G.IM_END_ID]
    row = R.PackedRow(ids=[100, 101, 102, 10, 11, 12], placements=[], scored={0: [3, 4, 5]})
    frag = _pl(0, 6, False)                                          #: cut after 3 response tokens
    br: list = []
    #: diverging AFTER the cut: only shared tokens, identical to the original's in this placement
    late = [10, 11, 12, 99, G.IM_END_ID]
    r = R.placement_response(row, frag, a, orig, late, br)
    assert r.row_targets == (3, 4, 5) and not br
    #: diverging BEFORE the cut: the branch stops at the cut (logical length = the fragment's 6)
    early = [10, 98, 97, 96, 95, G.IM_END_ID]
    r = R.placement_response(row, frag, a, orig, early, br)
    assert r.row_targets == (3,) and br[-1].start == 4 and len(br[-1].tokens) == 2
    assert br[-1].start + len(br[-1].tokens) == 6


def test_a_long_branch_never_runs_past_8192():
    a = 4000
    orig = list(range(1000, 1000 + 4000)) + [G.IM_END_ID]
    L = a + len(orig)
    row = R.PackedRow(ids=list(range(a)) + orig, placements=[], scored={0: list(range(a, L))})
    pl = _pl(100 - 100, L, True)
    neg = orig[:10] + [5] * 6000 + [G.IM_END_ID]
    br: list = []
    r = R.placement_response(row, pl, a, orig, neg, br)
    assert br[-1].start + len(br[-1].tokens) == R.SEQUENCE_LENGTH and r.n == R.SEQUENCE_LENGTH - a


@needs_local
def test_counts_equal_the_normalisers_on_the_real_rows():
    items, specs, coef, w, summ = R.materialize()
    n = collections.Counter()
    for sp in specs:
        for (i, s), resp in zip(sp.owners, sp.responses):
            n[(i, s)] += resp.n
        for b in sp.branches:
            assert b.start + len(b.tokens) <= R.SEQUENCE_LENGTH
    for (i, s), c in coef.items():
        assert abs(c * n[(i, s)] - s * w[i]) < 1e-12
    assert summ["weight_materialized"] + summ["weight_unfilled"] == pytest.approx(1.0)
    assert summ["packing"]["packing_identity"] == design()["calibration"]["packing_identity"]


# ---- resume ------------------------------------------------------------------------------------------------------

def test_sealed_generation_resumes_per_request(tmp_path):
    sh = tmp_path / "out" / "shards"
    GD.seal(sh, "shard_a_0000", [{"request_id": "r1", "output_ids": [1, 2]}], "S")
    GD.seal(sh, "shard_a_0001", [{"request_id": "r2", "output_ids": [3]}], "S")
    GD.seal(sh, "shard_x_0000", [{"request_id": "r9", "output_ids": [9]}], "OTHER")      #: another request file
    (sh / ".shard_a_0002.jsonl.partial").write_text('{"request_id": "r3"}\n')            #: never sealed
    assert sorted(GD.sealed(sh, "S")) == ["r1", "r2"]
    #: a later attempt restores the secured shards and generates only the rest
    out2 = tmp_path / "out2"
    got = GD.restore(tmp_path / "out", out2)
    assert sorted(GD.sealed(out2 / "shards", "S")) == ["r1", "r2"] and ".shard_a_0002.jsonl.partial" not in got
    (sh / "shard_a_0001.jsonl").write_text('{"request_id": "r2", "output_ids": [4]}\n')    #: altered after sealing
    with pytest.raises(RuntimeError, match="does not hash"):
        GD.sealed(sh, "S")


def test_a_built_init_already_on_the_relay_is_recovered_not_rebuilt(tmp_path, monkeypatch):
    """The interruption window the review found: the upload verified, the pod lost before the record left BUILT, the
    weights gone with the pod. The takeover finds the files on the relay by their registered prefix and LFS sha256
    and continues to the handoff; it rebuilds only when the relay does not hold them."""
    from stages.depth_margin_selection import driver as DRV
    search = {"identity_sha256": "abc", "kept": list(range(16))}
    rec = {"schema": I.SCHEMA, "status": "BUILT", "arm": ARMS[0], "search": search, "relay": {},
           "checkpoint": {"kept": list(range(16)), "artifact_digest": "f" * 64,
                          "files_sha256": {"model.safetensors": "a" * 64, "config.json": "b" * 64},
                          "bytes": {"model.safetensors": 10, "config.json": 2}}}
    out = tmp_path / "out"
    I.write(out / "inits" / f"init_record_{ARMS[0]}.json", rec)
    calls = []
    monkeypatch.setattr(I, "build", lambda *a, **k: calls.append("build"))
    monkeypatch.setattr(I, "put", lambda *a, **k: calls.append("put") or {})
    monkeypatch.setattr(I, "hand_off", lambda r, w, run: calls.append("handoff") or {"verified": True})
    root, prefix = I.prefix_of(ARMS[0], rec)
    held = {f"{prefix}/init/model.safetensors": "a" * 64, f"{prefix}/init/config.json": "b" * 64}
    monkeypatch.setattr(I, "relay_lfs", lambda paths: {p: held.get(p) for p in paths})
    got = DRV.init_for(ARMS[0], search, out, tmp_path / "work", None, None, {}, "t", DRV.Status(tmp_path / "st"))
    assert got["status"] == "COMPLETE" and calls == ["handoff"]
    after = json.loads((out / "inits" / f"init_record_{ARMS[0]}.json").read_text())
    assert after["relay"]["init"]["recovered"] is True and after["relay"]["init"]["prefix"] == prefix
    #: the relay does not hold it (a different hash): the init is rebuilt, then put
    I.write(out / "inits" / f"init_record_{ARMS[0]}.json", rec)
    held[f"{prefix}/init/model.safetensors"] = "c" * 64
    calls.clear()
    with pytest.raises(DMSError, match="rebuilt init is not the recorded one"):
        DRV.init_for(ARMS[0], search, out, tmp_path / "work", None, None, {}, "t", DRV.Status(tmp_path / "st"))
    assert calls == ["build"]


def test_the_init_state_machine_reuses_only_what_the_record_proves():
    search = {"identity_sha256": "abc", "kept": list(range(16))}
    assert I.state(None, search) == "none"
    rec = {"schema": I.SCHEMA, "status": "BUILT", "search": dict(search)}
    assert I.state(rec, search) == "built"
    assert I.state({**rec, "status": "ON_RELAY"}, search) == "on_relay"
    assert I.state({**rec, "status": "COMPLETE"}, search) == "complete"
    assert I.state({**rec, "search": {**search, "identity_sha256": "other"}}, search) == "other"
    probs = I.record_problems(ARMS[0], {**rec, "arm": ARMS[0], "status": "ON_RELAY", "checkpoint": {"kept": search["kept"]}})
    assert any("not COMPLETE" in p for p in probs) and any("handoff" in p for p in probs)


# ---- the execution chain at $0 ------------------------------------------------------------------------------------

def test_only_generation_is_granted_and_the_chain_refuses_the_rest():
    """Round 3 granted dms_generate alone ($2.06 per attempt, $3.09 cumulative, $1.00 reserve) and closed it after
    both rounds; selection and training have no grant, and the chain refuses them."""
    from shared import study_engineering as SE
    from stages.depth_margin_selection import launch as L
    from stages.depth_merge import session as S
    g = json.loads((REPO / L.VARIANT.grant_path(L.GEN)).read_text())
    assert (g["status"], g["per_session_hard_cap_usd"], g["ceiling_usd"], g["teardown_reserve_usd"]) == \
        ("granted", 2.06, 3.09, 1.0)
    #: both rounds done: the kind is closed and refuses any further issue or launch at $0
    assert g["kinds"][L.GEN]["closed"]["status"] == "CLOSED"
    with pytest.raises(SE.AuthorizationError, match="CLOSED"):
        SE.require_kind_open(L.STUDY, L.GEN)
    for kind in (L.SEL, L.TRAIN):
        assert not (REPO / L.VARIANT.grant_path(kind)).exists()
        with pytest.raises(SE.AuthorizationError):
            S.kind_grant(L.VARIANT, kind, dry_run=False, arm=ARMS[0] if kind == L.TRAIN else None)


@needs_local
def test_the_selection_kind_refuses_a_contract_that_is_not_approved():
    from shared import study_engineering as SE
    from stages.depth_margin_selection import launch as L
    with pytest.raises(SE.AuthorizationError, match="not APPROVED"):
        L.select_conditions(REPO)
    man = json.loads(G.MANIFEST.read_text())
    cur = man["rounds"][str(man["current_round"])]
    got = L.generate_conditions(REPO) if (REPO / cur["path"]).is_file() else None
    if got is not None:
        assert got["requests_sha256"] == cur["sha256"] and got["round"] == str(man["current_round"])
        #: the artifact stores bound conditions as strings: an int here aborted attempt 1 at $0 ('round')
        assert all(isinstance(v, str) for v in got.values())


def test_the_training_design_is_generated_and_keeps_the_recipe_keys():
    from stages.depth_margin_selection import training_design as TD
    assert TD.OUT.read_text() == TD.render()
    src = json.loads(TD.SOURCE.read_text())
    doc = json.loads(TD.OUT.read_text())
    for k in TD.KEEP:
        assert doc[k] == src[k]
    assert doc["training"]["unit_order"]["arms"] == list(ARMS) and doc["training"]["seeds"] == [20260726]
    assert doc["training"]["derived_from"] == src["training"]["derived_from"]


def test_the_plan_derivation_takes_a_complete_init_and_changes_only_declared_fields(tmp_path):
    from stages.depth_merge import common as DC
    from stages.depth_merge import plan as PL
    assert DC.is_margin_selection(ARMS[0]) and not DC.is_recurrent(ARMS[0])
    d = design()
    sha = "ab" * 32
    rec = {"schema": I.SCHEMA, "status": "COMPLETE", "arm": ARMS[1],
           "search": {"kept": list(range(16))}, "checkpoint": {"kept": list(range(16)), "artifact_digest": "cd" * 32,
                                                               "files_sha256": {"model.safetensors": sha,
                                                                                "config.json": "ef" * 32}},
           "commit": {"selected_rows": [{"state_id": "x", "single_shard_sha256": sha}]},
           "root_teacher": {"root_teacher_id": d["teacher"]["root_teacher_id"],
                            "root_teacher_sha256": d["teacher"]["root_teacher_sha256"]},
           "relay": {"init": {"relay": "r", "prefix": "p", "verified": True, "handoff": {"verified": True},
                              "files_sha256": {"init/model.safetensors": sha, "init/config.json": "ef" * 32}}}}
    p = REPO / ".scratch" / "dms_test_init_record.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec))
    try:
        doc = PL.derive(ARMS[1], p)
    finally:
        p.unlink()
    u = doc["units"][0]
    assert doc["unit_order"] == [f"{ARMS[1]}-s20260726"] and u["seed"] == 20260726
    assert u["config"]["lineage"]["initialization"]["model_safetensors_sha256"] == sha
    assert u["initialization"]["relay"]["prefix"] == "p"
    diff = doc["derivation_checks"][u["unit"]]["differs_from_sob1_depth_unit"]
    assert diff and all(x.split(".")[0] in ("run_name", "student_path", "out_dir", "lineage") for x in diff)
    with pytest.raises(PL.PlanError, match="not COMPLETE"):
        p.write_text(json.dumps({**rec, "status": "ON_RELAY"}))
        try:
            PL.derive(ARMS[1], p)
        finally:
            p.unlink()


def test_adopting_an_init_record_refuses_an_incomplete_one(tmp_path):
    from stages.depth_margin_selection import plan as DPL
    (tmp_path / "inits").mkdir()
    (tmp_path / "inits" / f"init_record_{ARMS[0]}.json").write_text(json.dumps(
        {"schema": I.SCHEMA, "status": "ON_RELAY", "arm": ARMS[0], "checkpoint": {"kept": list(range(16))}}))
    with pytest.raises(DMSError, match="not adoptable"):
        DPL.adopt(ARMS[0], tmp_path)
    assert not DPL.init_record_path(ARMS[0]).exists()


def test_d_is_the_registered_control():
    from stages.depth_merge import analysis as DA
    reg = DA.registered_controls()["D"]
    assert reg["final_sha256"] == design()["arms"]["D"]["final_sha256"]
    assert reg["unit"] == "depth_only-s20260726"


def test_the_three_comparisons_pair_items():
    from stages.depth_margin_selection import analysis as A
    groups = {f"g{k}": [f"i{2 * k}", f"i{2 * k + 1}"] for k in range(10)}
    its = [i for v in groups.values() for i in v]
    y = {"H-T": {"G": {i: 1 for i in its}, "R": {i: int(n % 2 == 0) for n, i in enumerate(its)},
                 "D": {i: 0 for i in its}}}
    out = A.compare(y, groups, 20260726)
    assert out["H-T"]["G-D"]["estimate_pp"] == 100.0 and out["H-T"]["R-D"]["estimate_pp"] == 50.0
    assert out["H-N"]["G-D"]["status"] == "not_computed"
