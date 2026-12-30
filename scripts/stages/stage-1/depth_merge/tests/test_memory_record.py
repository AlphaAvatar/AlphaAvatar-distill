"""The training driver's record of the container's memory (`depth_merge.train_driver`: `memory_phase`,
`start_memory_record`, the `mark` hook and the terminal path): through the real driver (`depth_recurrence`'s harness:
the trainer, the engines and the relay stood in for), a cgroup that cannot be read and a monitor that cannot start
change nothing in the session -- it completes, exits 0 and writes its record -- and training, the final's securing and
each evaluation mode are phases of their own."""
from __future__ import annotations

import json
import re
import threading
from collections import Counter
from pathlib import Path

from stages.depth_merge import train_driver as TDR

REPO = Path(__file__).resolve().parents[5]


def test_memory_phase_names_the_markers_that_open_a_phase():
    assert TDR.memory_phase("CONTRACT_OK") == "prepare"
    assert TDR.memory_phase("TRAIN_START:u1") == "train:u1"
    assert TDR.memory_phase("TRAINED:u1") == "persist_final:u1"
    assert TDR.memory_phase("EVAL_START:u1:thinking") == "eval:u1:thinking"
    assert TDR.memory_phase("EVAL_DONE:u1:thinking") == "after_eval:u1:thinking"
    for m in ("RELAY_DEFERRED:u1:step_000010", "EVAL_GENERATE:t:thinking:g1", "READY:u1", "ALL_DONE", "RUN_FAILED"):
        assert TDR.memory_phase(m) is None, m


def test_every_phase_marker_is_one_the_chain_emits():
    """A renamed marker would silently stop opening its phase: each key is a marker the driver or SOB1's
    `run_unit` writes."""
    src = "".join((REPO / p).read_text() for p in ("scripts/stages/stage-1/depth_merge/train_driver.py",
                                                     "scripts/stages/stage-1/single_operator_budget/train_driver.py"))
    emitted = set(re.findall(r'mark\(f?"([A-Z_]+)', src))
    assert set(TDR.MEMORY_PHASES) <= emitted, set(TDR.MEMORY_PHASES) - emitted


def _session(tmp_path, monkeypatch):
    from stages.depth_recurrence.tests import test_depth_recurrence as DRT
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization.tests.test_takeover import FakeRelay
    DRT._eval_set_or_skip()
    monkeypatch.setattr(R, "run_online", FakeRelay())
    DRT._plan_for(tmp_path, "depth_merge", monkeypatch)
    out = tmp_path / "attempt1/store/out"
    return DRT._run(tmp_path, monkeypatch, "depth_merge", out), out


def test_an_unreadable_cgroup_changes_nothing_and_each_stage_is_its_own_phase(tmp_path, monkeypatch):
    import shared.pod.container_memory as CM
    monkeypatch.setattr(CM, "CGROUP_ROOT", tmp_path / "no_cgroup")
    monkeypatch.setattr(CM, "SELF_CGROUP", tmp_path / "no_self_cgroup")
    got, out = _session(tmp_path, monkeypatch)
    assert got["rc"] == 0 and got["units"]["terminal"] == "ALL_DONE", got["units"].get("error")
    rec = got["units"]["container_memory"]
    assert rec["file"] == "container_memory.json" and rec["stopped_utc"] and rec["errors"] == 0
    assert rec["cgroup"]["status"] == "unavailable" and rec["max_current"]["status"] == "unavailable"
    doc = json.loads((out / "container_memory.json").read_text())
    assert doc["attempt"] == "dmr1_depth_merge_t1" and doc["stopped_utc"]
    units = list(got["units"]["units"])
    assert len(units) == 2
    modes = list(dict.fromkeys(m.split(":")[-1] for m in doc["phase_order"] if m.startswith("eval:")))
    assert len(modes) == 2, doc["phase_order"]
    #: training, the final's securing and each evaluation mode of each unit, in the order the markers give them
    assert doc["phase_order"] == ["prepare"] + [p for u in units for p in (
        f"train:{u}", f"persist_final:{u}", f"final_durable:{u}",
        *[x for m in modes for x in (f"eval:{u}:{m}", f"after_eval:{u}:{m}")], f"after_unit:{u}")] + ["closeout"]
    for label, p in doc["phases"].items():
        assert p["max_current"]["bytes"] is None and p["max_current"]["status"] == "unavailable", label
        assert p["limit"]["status"] == "unavailable" and p["peak_at_end"]["status"] == "unavailable"
    #: every marker the status file holds after the contract has its reading, the terminal one last
    status = (tmp_path / "status_depth_merge.log").read_text()
    written = re.findall(r"MARKER:(\S+)", status)
    marked = [m["marker"] for m in doc["marks"]]
    assert marked[-1] == "ALL_DONE" and written[-1] == "ALL_DONE"
    #: as a multiset: a marker from a background thread (a save point's alert) may interleave with the main thread's
    assert Counter(marked[:-1]) == Counter(written[written.index("CONTRACT_OK"):-1])
    #: the host's MemAvailable is never in the container's place
    assert all(m["current_bytes"] is None for m in doc["marks"])
    assert "HOST" in doc["last"]["host"]["scope"]
    #: the observer is closed in the terminal path
    assert not [t for t in threading.enumerate() if t.name == "container-memory" and t.is_alive()]


def test_a_monitor_that_cannot_start_changes_nothing(tmp_path, monkeypatch):
    import shared.pod.container_memory as CM

    def broken(self):
        raise RuntimeError("the monitor broke")
    monkeypatch.setattr(CM.Sampler, "start", broken)
    got, out = _session(tmp_path, monkeypatch)
    assert got["rc"] == 0 and got["units"]["terminal"] == "ALL_DONE", got["units"].get("error")
    assert got["units"]["container_memory"] == {"file": None, "started": False,
                                                "error": "RuntimeError: the monitor broke"}
    assert not (out / "container_memory.json").exists()
