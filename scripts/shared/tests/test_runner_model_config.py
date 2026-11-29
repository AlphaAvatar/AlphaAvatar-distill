"""The evaluation runners read a custom model family's config before vLLM loads its plugins (2026-11-29).

`uncapped_eval` and `run_battery` read the model's config before constructing the vLLM engine, and vLLM registers the
repository's families (its general plugins) only when the engine is built (vllm 0.27.1: EngineArgs.__post_init__).
`uncapped_eval.model_config` registers them first. Checked in a FRESH interpreter, since registration is
process-global; a stock Qwen3 config reads as before.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests/models"))


def _fresh(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=300,
                          env={"PYTHONPATH": f"{REPO / 'src'}:{REPO / 'scripts'}", "PATH": "/usr/bin:/bin"})


def test_the_runners_config_reader_takes_a_recurrent_checkpoint_and_a_stock_one(tmp_path):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from test_recurrent_depth import GEOM, SCHED, recurrent
    rec, stock = tmp_path / "recurrent", tmp_path / "stock"
    recurrent(sched=SCHED).save_pretrained(rec)
    Qwen3ForCausalLM(Qwen3Config(num_hidden_layers=2, **GEOM)).save_pretrained(stock)
    got = _fresh("from shared.evaluation.uncapped_eval import model_config; "
                 f"print(model_config({str(rec)!r}).model_type, model_config({str(stock)!r}).model_type)")
    assert got.returncode == 0, got.stderr[-800:]
    assert got.stdout.split() == ["aad_recurrent_depth", "qwen3"]
    #: both runners use it, and neither reads the config through AutoConfig directly any more
    for f in ("scripts/shared/evaluation/uncapped_eval.py", "scripts/stages/stage-0/calibration_volume/run_battery.py"):
        text = (REPO / f).read_text()
        assert "cfg = model_config(args.model, **rev)" in text and "AutoConfig.from_pretrained(args.model" not in text, f
