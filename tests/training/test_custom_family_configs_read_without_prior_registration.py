"""A custom model family's config reads where nothing registered it first (2026-11-29, V2-D attempt 2).

The pre-training admission (`aadistill.training.lineage.effective_config`) ran before the trainer registered the
recurrent family and failed with "model type `aad_recurrent_depth` ... not recognize[d]". The registration is
process-global, so each check runs in a FRESH interpreter: there, plain AutoConfig refuses the checkpoint (the test
can see the defect), and `effective_config` reads it.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests/models"))


def _tiny(tmp_path: Path) -> Path:
    from test_recurrent_depth import SCHED, recurrent
    d = tmp_path / "recurrent"
    recurrent(sched=SCHED).save_pretrained(d)
    return d


def _fresh(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=300,
                          env={"PYTHONPATH": f"{REPO / 'src'}:{REPO / 'scripts'}", "PATH": "/usr/bin:/bin"})


def test_effective_config_reads_a_custom_family_in_a_fresh_process(tmp_path):
    d = _tiny(tmp_path)
    plain = _fresh(f"from transformers import AutoConfig; AutoConfig.from_pretrained({str(d)!r})")
    assert plain.returncode != 0 and "aad_recurrent_depth" in plain.stderr          #: the defect is visible here
    got = _fresh("from aadistill.training.lineage import effective_config; "
                 f"c = effective_config({str(d)!r}); print(c['model_type'], c['num_hidden_layers'])")
    assert got.returncode == 0, got.stderr[-800:]
    assert got.stdout.split() == ["aad_recurrent_depth", "7"]
