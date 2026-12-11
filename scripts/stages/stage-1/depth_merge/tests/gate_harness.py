"""The runner's teardown gate (`reasoning_inheritance.launch.products_secured`) run for real on a driver's real output,
on the dev box: the pod is a local directory standing for ``/workspace`` and the transport is a local copy.

Only the two pod-bound seams are replaced -- the shell the gate runs on the pod (``ctx.target.run``) and the copy
(``study_engineering._scp``); every path the gate derives (``launch.status()``, ``study_engineering.evidence_dir``),
its listing, its pull, its unpacking, its final hash check and its required files are the production code's. A test
runs the driver with ``out = pod_path(evidence_dir)`` and ``status = pod_path(launch.status())`` and then calls
`teardown_gate`. Added 2026-12-11 after the margin diagnostic's gate held a pod over a report path no test had read
(logs/experiences/stage-1/records/a-gate-on-a-file-is-tested-on-its-writer-s-output.md).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

POD = "/workspace"


class LocalPod:
    """``ctx.target``: runs the gate's pod commands in bash with ``/workspace`` mapped to ``root``."""

    port = 0

    def __init__(self, root: Path):
        self.root = Path(root)

    def map(self, text: str) -> str:
        return text.replace(POD + "/", f"{self.root}/").replace(POD + " ", f"{self.root} ")

    def run(self, cmd: str, timeout=None):
        return subprocess.run(["bash", "-c", self.map(cmd)], capture_output=True, text=True, timeout=timeout)


def pod_path(pod: LocalPod, path: str) -> Path:
    """Where a pod path lives in the local pod."""
    return Path(pod.map(str(path)))


def teardown_gate(monkeypatch, launch, run_id: str, pod: LocalPod, scr: Path):
    """``products_secured(launch)(ctx)`` against the local pod: ``(ok, why, ctx)``."""
    from shared import study_engineering as SE
    from stages.reasoning_inheritance import launch as RIL

    def scp(_ctx, remote, dest, *, limit_s=900):
        try:
            shutil.copyfile(pod.map(str(remote)), dest)
            return 0
        except OSError:
            return 1

    monkeypatch.setattr(SE, "_scp", scp)
    ctx = SimpleNamespace(target=pod, host="localhost", args=SimpleNamespace(run_id=run_id, scr=str(scr)),
                          evidence={})
    ok, why = RIL.products_secured(launch)(ctx)
    return ok, why, ctx
