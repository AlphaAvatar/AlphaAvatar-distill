"""v1.1-mix's single-seed recovery (maintainer 2026-12-09) at $0: its committed init record is a legal training input
and the trainer's lineage gate reads it (the writer's own output, `mix_driver.put_init`), mutations of it refused;
its committed plan differs from R's seed-20260726 unit only in the declared fields."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    sys.path.insert(0, str(REPO / _p))

from shared.training.initialization_provenance import ProvenanceError, read  # noqa: E402
from stages.depth_margin_selection import inits as I  # noqa: E402
from stages.depth_margin_selection import mix as M  # noqa: E402
from stages.depth_margin_selection import mix_training as MT  # noqa: E402

REC = REPO / "logs/stages/stage-1/depth_margin_selection/inits/depth_margin_mix/init_record.json"


def _rec() -> dict:
    return json.loads(REC.read_text())


def test_the_committed_mix_init_is_a_training_input_and_mutations_are_refused():
    assert I.record_problems(M.ARM, _rec()) == []
    for path, value, why in ((("mix", "choices", "2"), "Keep", "mapping"),
                             (("mix", "base_init_sha256"), "0" * 64, "R's untrained init"),
                             (("status",), "ON_RELAY", "COMPLETE"),
                             (("relay", "init", "handoff", "verified"), False, "handoff"),
                             (("root_teacher", "root_teacher_sha256"), "0" * 64, "root teacher")):
        r = _rec()
        node = r
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = value
        assert any(why in b for b in I.record_problems(M.ARM, r)), path


def test_the_lineage_gate_reads_the_mix_init_record_for_its_own_weights_only(tmp_path):
    raw = REC.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    w = _rec()["checkpoint"]["files_sha256"]["model.safetensors"]
    got = read(REC, sha, w)
    assert got["checkpoint_sha256"] == w and got["root_teacher_id"].startswith("Qwen/Qwen3-4B@")
    with pytest.raises(ProvenanceError):
        read(REC, sha, "a16c81adb7f88059009cd8511940455024d87e47ccc3daae463e4061df8413c5")
    r = _rec()
    r["status"] = "BUILT"
    p = tmp_path / "built.json"
    p.write_text(json.dumps(r))
    with pytest.raises(ProvenanceError):
        read(p, hashlib.sha256(p.read_bytes()).hexdigest(), w)
    r = copy.deepcopy(_rec())
    r["schema"] = "some.other.init/v1"
    p.write_text(json.dumps(r))
    with pytest.raises(ProvenanceError):
        read(p, hashlib.sha256(p.read_bytes()).hexdigest(), w)


def test_the_mix_plan_differs_from_r_s_unit_only_in_the_declared_fields():
    d = MT.plan_diff()
    assert d["problems"] == []
    assert set(d["config_differences"]) == {
        "lineage.initialization.model_safetensors_sha256", "lineage.initialization.provenance.record",
        "lineage.initialization.provenance.record_sha256", "out_dir", "run_name", "student_path"}
    assert set(d["unit_keys_differing"]) <= set(MT.UNIT_KEYS)
    assert {"evaluation_protocol", "checkpoint_policy", "durability", "seed_order"} <= set(d["plan_keys_identical"])
