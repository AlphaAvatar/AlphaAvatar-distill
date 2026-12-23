"""The 2026-12-14 storage round's two tools refuse what they must (maintainer brief dated 2026-12-15, section 3):

* `retire_relay_transfer.problems` -- a transport object is deleted only when it is on the relay at its path with the
  table's exact LFS oid, outside every protected prefix, with its reason and consumer audit, and a named local primary
  re-hashes to it;
* `relocate_dms_option_a.structure` -- a relocated copy is accepted only when the model class built from its own
  config matches the file's tensor names and shapes, and the parameter count, dtype and depth are the expected ones.

Neither test touches the relay, the dev box's store or a real record.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
CONS = REPO / "scripts/maintenance/consolidation"


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", CONS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _row(tmp_path: Path, payload: bytes = b"pack bytes", **kw) -> tuple[dict, dict]:
    oid = hashlib.sha256(payload).hexdigest()
    local = tmp_path / "blocks.npz"
    local.write_bytes(payload)
    row = {"path": "transfer/stage3_sr/X/abc/blocks.npz", "file_oid": oid, "local_primary": str(local),
           "category": "closed-study training pack (transport copy)", "reason": "closed", "consumer_audit": "none"}
    row.update(kw)
    return row, {"lfs_sha256": oid}


def test_a_transport_object_with_its_checks_passes(tmp_path):
    RT = _tool("retire_relay_transfer")
    row, info = _row(tmp_path)
    assert RT.problems(row, info) == []


@pytest.mark.parametrize("path", ["durable/stage1_x/final/model.safetensors", "transfer/wheelhouse_cu128/a.whl",
                                  "permanent_controls/c.safetensors", "stage1/qwen3_0p6b_init_v0/model.safetensors"])
def test_a_protected_prefix_is_refused_whatever_the_table_says(tmp_path, path):
    RT = _tool("retire_relay_transfer")
    row, info = _row(tmp_path, path=path)
    assert "under a protected prefix" in RT.problems(row, info)


def test_absent_or_different_relay_bytes_a_stale_primary_and_a_missing_audit_are_refused(tmp_path):
    RT = _tool("retire_relay_transfer")
    row, info = _row(tmp_path)
    assert "not on the relay at this path" in RT.problems(row, None)
    assert any("not the table's" in b for b in RT.problems(row, {"lfs_sha256": "0" * 64}))
    Path(row["local_primary"]).write_bytes(b"changed")
    assert any("does not re-hash" in b for b in RT.problems(row, info))
    (tmp_path / "b").mkdir()
    row2, info2 = _row(tmp_path / "b", consumer_audit="")
    assert "no consumer_audit" in RT.problems(row2, info2)


def _tiny_model(dest: Path, dtype="float32"):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=1, head_dim=8, tie_word_embeddings=True, max_position_embeddings=64)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg).to(getattr(torch, dtype))
    model.save_pretrained(str(dest), safe_serialization=True)
    n = sum(p.numel() for p in model.parameters())
    return n


def test_a_relocated_copy_is_read_structurally(tmp_path):
    RL = _tool("relocate_dms_option_a")
    n = _tiny_model(tmp_path)
    o = {"config": "config.json", "weights": "model.safetensors",
         "expected": {"n_parameters": n, "dtype": "F32", "num_hidden_layers": 2}}
    got = RL.structure(tmp_path, {}, o)
    assert got["ok"], got
    assert got["model_class"] == "Qwen3ForCausalLM" and got["head_tied"] and not got["missing"]


@pytest.mark.parametrize("expected", [{"dtype": "BF16"}, {"num_hidden_layers": 3}, {"n_parameters": 1}])
def test_a_copy_unlike_its_expectation_is_refused(tmp_path, expected):
    RL = _tool("relocate_dms_option_a")
    n = _tiny_model(tmp_path)
    o = {"config": "config.json", "weights": "model.safetensors",
         "expected": {"n_parameters": n, "dtype": "F32", "num_hidden_layers": 2, **expected}}
    assert not RL.structure(tmp_path, {}, o)["ok"]


def test_a_file_missing_a_tensor_is_refused(tmp_path):
    from safetensors.torch import load_file, save_file
    RL = _tool("relocate_dms_option_a")
    n = _tiny_model(tmp_path)
    t = load_file(str(tmp_path / "model.safetensors"))
    gone = next(k for k in t if "layers.1.mlp.down_proj" in k)
    removed = t.pop(gone).numel()
    save_file(t, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    o = {"config": "config.json", "weights": "model.safetensors",
         "expected": {"n_parameters": n - removed, "dtype": "F32", "num_hidden_layers": 2}}
    got = RL.structure(tmp_path, {}, o)
    assert not got["ok"] and got["missing"] == [gone]


def test_the_ufl_init_relocation_is_the_one_shared_object_with_its_whole_identity_chain():
    """`relocate_dms_option_a.py --ufl-init` (maintainer brief 2026-12-23, item 2): the object is the ONE relay LFS
    object U-FL's and U-FL-Next's recurrent init records both name, read from the selection's sealed record; its
    expectations are the record's own; its identity chain pins every committed record that names it, by sha256."""
    import json
    RL = _tool("relocate_dms_option_a")
    o = RL.ufl_init()
    sealed = json.loads((REPO / o["sealed"]).read_text())
    ri = sealed["relay"]["init"]
    assert ri["verified"] and ri["files_sha256"][o["weights"]].startswith(o["sha256_prefix"])
    assert o["expected"]["n_parameters"] == sealed["checkpoint"]["num_parameters"]
    assert len(sealed["search"]["kept"]) == o["expected"]["num_hidden_layers"]
    for name in ("u_fl_recurrent_init_record", "u_fl_next_recurrent_init_record"):
        rec = json.loads((REPO / o["identity_chain"][name]["path"]).read_text())
        assert rec["relay"]["init"]["prefix"] == ri["prefix"]                  #: one physical object, two consumers
        assert rec["checkpoint"]["files_sha256"]["model.safetensors"] == ri["files_sha256"][o["weights"]]
    for row in o["identity_chain"].values():
        assert hashlib.sha256((REPO / row["path"]).read_bytes()).hexdigest() == row["sha256"]
    assert o["retention"].startswith("logs/stages/stage-1/depth_margin_selection/storage/")
    assert o["record"] == "logs/maintenance/storage/relocation_ufl_init_20261223.json"
    assert "基线模型本身继续保留" in o["decision"]
