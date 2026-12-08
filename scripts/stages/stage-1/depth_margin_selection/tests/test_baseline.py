"""The Stage 1 depth initialization baseline record (maintainer decision 2026-12-08), at $0:

* it resolves: every file it binds is the bound bytes, the init record is R's COMPLETE record with the named weights,
  digest and 16 kept layers, and each seed's finals record and committed evidence name the same final;
* the kept layers are read from the init record, never copied into the baseline record;
* a broken binding, another init, another final or an unregistered seed is refused.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    sys.path.insert(0, str(REPO / _p))

from stages.depth_margin_selection import baseline as B  # noqa: E402

INIT = REPO / "logs/stages/stage-1/depth_margin_selection/inits/depth_margin_real/init_record.json"


def test_the_baseline_record_resolves_against_the_committed_records():
    assert B.problems(B.load()) == []
    doc = B.resolve()
    assert doc["baseline_id"] == "stage1.depth.real_margin_v1" and doc["authorizes"] == "nothing"
    ini = B.initialization()
    rec = json.loads(INIT.read_text())
    assert ini["kept_layers"] == rec["checkpoint"]["kept"] and len(ini["kept_layers"]) == 16
    assert ini["model_safetensors_sha256"].startswith("a16c81ad") and ini["artifact_digest"].startswith("f7bff85a")
    def lists(o):
        if isinstance(o, dict):
            for v in o.values():
                yield from lists(v)
        elif isinstance(o, list):
            yield o
            for v in o:
                yield from lists(v)
    assert rec["checkpoint"]["kept"] not in list(lists(doc))          #: the layer list is never copied here


def test_comparators_are_seed_matched():
    assert B.comparator(20260726)["final_sha256"].startswith("e8b05426")
    assert B.comparator("20260801")["final_sha256"].startswith("c3e85848")
    with pytest.raises(B.BaselineError):
        B.comparator(20261105)


@pytest.mark.parametrize("mutate, expect", [
    (lambda d: d["method"]["frozen_inputs"]["preference_pairs"].update(sha256="0" * 64), "not the bound bytes"),
    (lambda d: d["initialization"].update(model_safetensors_sha256="0" * 64), "weights are not"),
    (lambda d: d["initialization"].update(artifact_digest="0" * 64), "artifact digest"),
    (lambda d: d["initialization"].update(keep=18), "keeps 16 layers"),
    (lambda d: d["post_training_comparators"]["seeds"]["20260801"].update(final_sha256="0" * 64), "seed 20260801"),
    (lambda d: d["post_training_comparators"]["seeds"]["20260726"].update(kept_on="relay"), "keeps the final on"),
    (lambda d: d.update(authorizes="dms_train"), "authorize nothing"),
])
def test_a_broken_binding_is_refused(mutate, expect):
    doc = copy.deepcopy(B.load())
    mutate(doc)
    bad = B.problems(doc)
    assert any(expect in b for b in bad), bad
