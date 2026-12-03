"""Response-preference pairs (``dms_pref@v1``): the pair's two responses keep their ABSOLUTE verdicts (correct / wrong /
unverifiable, from the verifiers and recorded readings) apart from their RELATIVE order (which one is preferred, on
what task evidence, and whether the order is strict, a tie or incomparable).

* Every pair the earlier rounds built is ``correct_vs_wrong``: the positive is correct, the negative shown wrong -- the
  absolute verdicts are the evidence (`descriptor`).
* A turn with no correct response may take a pair whose preferred response is itself wrong or unverifiable, when a
  per-item reading (`READING`) shows on task evidence that the other is strictly worse. This round's readings take
  the teacher's own response (the original, or a sealed sample of the same teacher) as PREFERRED and an edited derived
  response as DISPREFERRED: the same text with one task-given fact, verifiable step or tool value made false (an
  ``added_error``), everything else identical -- so the order holds on that one claim and nothing else differs. An
  edit is never called a teacher generation.
* A reading may also take an already built negative (an earlier round's evidence edit) as dispreferred.
* A tie or an incomparable reading builds nothing: the turn stays a gap, recorded with its reason.

Never by style, length, a teacher probability, closeness of a wrong number to the reference, or a decline being
better than an attempt. The readings are fixed before any layer is ranked or deleted.

The objective over these pairs is the RESPONSE PREFERENCE MARGIN: the length-normalised log-probability of the
preferred response minus the dispreferred's, at the full set's frozen weights; reported by pair type, never as a
"correct-answer margin".
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from stages.depth_margin_selection.common import REPO, DMSError

PREF_VERSION = "dms_pref@v1"
READING = REPO / "data/stages/stage-1/depth_margin_selection/generated_v7/preference_readings.json"
RELATIONS = ("strict", "tie", "incomparable")
ABSOLUTE = ("correct", "wrong", "unverifiable")
#: the mechanism and contrast of an edited dispreferred response
MECHANISM, CONTRAST = "preference_edit", "added_error"


def pair_type(preferred: str, dispreferred: str) -> str:
    if preferred not in ABSOLUTE or dispreferred not in ABSOLUTE:
        raise DMSError(f"{preferred!r} / {dispreferred!r} are not absolute verdicts")
    return f"{preferred}_vs_{dispreferred}"


def descriptor(row: dict) -> dict:
    """The pair block of a turn built by the earlier rounds' rules: correct preferred over wrong, the absolute verdicts
    being the evidence."""
    return {"rule_version": PREF_VERSION, "type": pair_type("correct", "wrong"), "relation": "strict",
            "basis": "absolute verdicts", "aspect": "the whole response: the positive is correct, the negative wrong",
            "evidence": f"positive: {(row['positive'].get('verdict') or {}).get('evidence')}; negative: "
                        f"{(row['negative'].get('verdict') or {}).get('evidence')}"}


def readings(path: Path | None = None) -> dict[str, dict]:
    path = Path(path or READING)
    if not path.is_file():
        return {}
    out = {}
    for r in json.loads(path.read_text())["records"]:
        if r["item_id"] in out:
            raise DMSError(f"two preference readings of {r['item_id']}")
        if r["relation"] not in RELATIONS:
            raise DMSError(f"{r['item_id']}: relation {r['relation']!r}")
        out[r["item_id"]] = r
    return out


def _edit(text: str, e: dict, iid: str) -> tuple[str, int]:
    """``text`` with ``e.from`` -> ``e.to`` at its first ``e.occurrences`` whole occurrences (all by default); the
    first changed offset."""
    spans = [m.span() for m in re.finditer(rf"(?<![\w-]){re.escape(e['from'])}(?![\w-])", text)]
    n = len(spans) if e.get("occurrences", "all") == "all" else int(e["occurrences"])
    if len(spans) < max(1, n):
        raise DMSError(f"{iid}: the reading's {e['from']!r} occurs {len(spans)} time(s), not {n}")
    for a, b in sorted(spans[:n], reverse=True):
        text = text[:a] + e["to"] + text[b:]
    return text, spans[0][0]


def _check(iid: str, side: str, recorded: str, got: str | None, decisive: bool) -> None:
    if got is None:
        return
    if decisive and got != recorded:
        raise DMSError(f"{iid}: the {side} response is {got} by its verifier or reading, the preference reading says "
                       f"{recorded}")
    if not decisive and got == "correct" and recorded != "correct":
        raise DMSError(f"{iid}: the automatic rule reads the {side} response as correct")


def build(tok, it: dict, row: dict, rec: dict, source_ids, absolute) -> dict:
    """The row's preferred / dispreferred pair from its reading. ``source_ids(spec) -> ids`` resolves a response
    source ("original", or a sealed request's output); ``absolute(ids) -> (class or None, decisive)`` is what decides
    that response's absolute verdict: a verifier or a recorded reading (decisive: it must equal the reading's
    absolute verdict), or an automatic rule that cannot decide (it must only never call the response correct). Refuses: a source whose sha256 is not the read one, a reading
    of a turn that has a correct response, an automatic verdict that disagrees with the recorded absolute one, an edit
    that does not apply, and any tie or incomparable reading (those build nothing)."""
    from stages.depth_margin_selection import pairs as P
    from stages.depth_margin_selection.verdicts import response_sha256
    iid = it["item_id"]
    if rec["relation"] != "strict":
        raise DMSError(f"{iid}: a {rec['relation']} reading builds no pair")
    pref_spec = rec["preferred"]
    pref = list(source_ids(pref_spec["source"]))
    if response_sha256(pref) != pref_spec["response_sha256"]:
        raise DMSError(f"{iid}: the preferred source is not the response the reading names")
    abs_p = rec["absolute"]["preferred"]
    if abs_p == "correct":
        raise DMSError(f"{iid}: a correct response pairs by the absolute rule, not by a preference reading")
    _check(iid, "preferred", abs_p, *absolute(pref))
    disp_spec = rec["dispreferred"]
    if disp_spec["source"] == "edit_of_preferred":
        raw = tok.decode(pref, skip_special_tokens=False)
        at = raw.rfind(P.THINK_CLOSE) + len(P.THINK_CLOSE) if (disp_spec.get("where") == "answer"
                                                                and P.THINK_CLOSE in raw) else 0
        new_part, off = _edit(raw[at:], disp_spec["edit"], iid)
        disp, d = P.respliced(tok, pref, raw[:at] + new_part, at + off)
        neg = {"status": "built", "mechanism": MECHANISM, "contrast": CONTRAST, "tokens": disp, "divergence": d,
               "origin": "edited derived response: the preferred teacher response with one task-given fact, "
                         "verifiable step or tool value made false (not a teacher generation)",
               "edit": {"source": pref_spec["source"], "source_response_sha256": pref_spec["response_sha256"],
                        "char_offset": at + off, "token_offset": d, **disp_spec["edit"],
                        "where": disp_spec.get("where", "response")}}
    elif disp_spec["source"] == "built_negative":
        neg = dict(row["negative"])
        if neg.get("status") != "built":
            raise DMSError(f"{iid}: the reading names a built negative the row does not have")
        disp = list(neg["tokens"])
    else:
        raise DMSError(f"{iid}: dispreferred source {disp_spec['source']!r}")
    if disp_spec.get("response_sha256") not in (None, response_sha256(disp)):
        raise DMSError(f"{iid}: the dispreferred response is not the one the reading names")
    abs_d = rec["absolute"]["dispreferred"]
    if abs_d == "correct":
        raise DMSError(f"{iid}: a dispreferred response read correct")
    auto_d, decisive_d = absolute(disp)
    override = disp_spec.get("auto_override")
    if override:
        #: the reading decides against an automatic rule that cannot (a decline that keeps the reference words):
        #: bound to the exact dispreferred response, refused otherwise
        if decisive_d:
            raise DMSError(f"{iid}: an override against a deciding verifier or reading")
        if disp_spec.get("response_sha256") != response_sha256(disp):
            raise DMSError(f"{iid}: an override must name the dispreferred response's sha256, and it must match")
    else:
        _check(iid, "dispreferred", abs_d, auto_d, decisive_d)
    pos = ({"source": "original"} if pref_spec["source"] == "original"
           else {"source": "derived", "tokens": pref, "request_id": pref_spec["source"]})
    neg["verdict"] = {"class": abs_d, "evidence": rec["evidence"], "verifier": f"{PREF_VERSION} reading",
                      "version": PREF_VERSION, "original": {"automatic": auto_d, "decisive": decisive_d}}
    pair = {"rule_version": PREF_VERSION, "type": pair_type(abs_p, abs_d), "relation": "strict",
            "basis": rec["basis"], "aspect": rec["aspect"], "evidence": rec["evidence"],
            "natural_outputs": rec.get("natural_outputs"),
            "preferred": {"source": pref_spec["source"], "response_sha256": response_sha256(pref), "absolute": abs_p},
            "dispreferred": {"source": disp_spec["source"], "response_sha256": response_sha256(disp), "absolute": abs_d}}
    return {"positive": {**pos, "status": "preferred",
                         "verdict": {"class": abs_p, "evidence": rec.get("preferred_evidence", rec["evidence"]),
                                     "verifier": f"{PREF_VERSION} reading", "version": PREF_VERSION}},
            "negative": neg, "pair": pair}
