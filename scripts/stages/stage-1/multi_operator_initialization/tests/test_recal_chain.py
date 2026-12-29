"""The robust recalibration's chain (maintainer brief 2026-12-29, the three review findings), at $0:

1. the pod's contract reads the ISSUED tree only: the real entry point (``recal_driver.py --check-only``) runs in an
   isolated copy of the tracked files with every read under the dev-box checkout and the artifact store refused, and
   refuses a missing, a tampered and a mismatched record; the dev box's own check (raw records re-hashed) is the
   issuer's;
2. ``--resume`` takes the launcher's real ``.tgz`` (and a directory) through moi_prep's mechanism, now one module
   (`takeover`), held to `prep_driver.take_over` by parity; foreign, tampered, corrupt and inconsistent sources refuse;
   only valid batch records of THIS identity from the verified chain are reused; the old completion never is;
3. the readout checks each pass's supervision terms for SET EQUALITY with what the config and layout derive, the
   registered batches exactly once, the KD rows, finite Gram entries recomputed (not the ``nonfinite_tensors`` field),
   positive norms, unchanged parameters and the reuse identity of the sealed full readings -- never a ratio threshold.
"""
from __future__ import annotations

import copy
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1", "scripts/stages/stage-0/calibration_volume"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402
from stages.multi_operator_initialization import prep_driver as PD  # noqa: E402
from stages.multi_operator_initialization import recal_analysis as RA  # noqa: E402
from stages.multi_operator_initialization import recal_driver as RD  # noqa: E402
from stages.multi_operator_initialization import robust_calibration as RC  # noqa: E402
from stages.multi_operator_initialization import takeover as T  # noqa: E402

HYBRID = C.hybrid_arm()
RECAL = C.recal_session()["kind"]
DRIVER = "scripts/stages/stage-1/multi_operator_initialization/recal_driver.py"


def _stores_here() -> bool:
    return all(Path(s["store"]).is_dir() for s in RC.sources().values())


STORES = pytest.mark.skipif(not _stores_here(), reason="the sealed calibration stores are on the dev box only")


# ==== 1. the pod's contract on the issued files alone =============================================================

#: run a script as the pod does, with an audit hook that refuses every open / listing under the forbidden roots (the
#: dev-box checkout this copy came from, the out-of-tree artifact store); the interpreter's own environment is allowed
HOOK = r'''
import os, runpy, sys
forbidden = [os.path.realpath(p) for p in sys.argv[1].split(os.pathsep) if p]
allowed = [os.path.realpath(p) for p in sys.argv[2].split(os.pathsep) if p]
def _path(a):
    if a and isinstance(a[0], (str, bytes, os.PathLike)):
        return os.path.realpath(os.fsdecode(a[0]))
def hook(event, args):
    if event in ("open", "os.listdir", "os.scandir", "glob.glob"):
        p = _path(args)
        if p is None or any(p == x or p.startswith(x + os.sep) for x in allowed):
            return
        if any(p == x or p.startswith(x + os.sep) for x in forbidden):
            raise PermissionError(f"ISOLATION: {p} is outside the issued tree")
sys.addaudithook(hook)
script = sys.argv[3]
sys.argv = sys.argv[3:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
'''


def _forbidden() -> list[str]:
    return [str(REPO), str(C.local_store().parent)]


@pytest.fixture(scope="module")
def issued(tmp_path_factory):
    """The files the issuance provides -- the tracked tree (the session commit's bundle is a clone of it, and no local
    asset is sent) -- copied out of the dev-box checkout, with the isolation hook beside it."""
    root = tmp_path_factory.mktemp("issued") / "aad"
    files = subprocess.run(["git", "ls-files", "-z"], cwd=REPO, capture_output=True, check=True).stdout.split(b"\0")
    for f in files:
        if not f:
            continue
        src = REPO / os.fsdecode(f)
        if src.is_file() and not src.is_symlink():
            dst = root / os.fsdecode(f)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    hook = root.parent / "isolate.py"
    hook.write_text(HOOK)
    return root


def _pod(root: Path, *args: str, script: str = DRIVER) -> subprocess.CompletedProcess:
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(root.parent), "HF_HUB_OFFLINE": "1",
           "PYTHONPATH": "src:scripts:scripts/stages/stage-1:scripts/stages/stage-0/calibration_volume"}
    allowed = os.pathsep.join([str(REPO / ".venv"), str(root.parent)])
    return subprocess.run([sys.executable, str(root.parent / "isolate.py"), os.pathsep.join(_forbidden()), allowed,
                           script, *args], cwd=root, env=env, capture_output=True, text=True, timeout=600)


def _check_only(root: Path, tmp: Path, name: str) -> tuple[int, dict, str]:
    out = tmp / name
    r = _pod(root, "--run-id", f"moi_recal_{name}", "--out", str(out), "--work", str(tmp / f"w_{name}"),
             "--status", str(tmp / f"s_{name}"), "--device", "cpu", "--check-only")
    rep = json.loads((out / "report.json").read_text()) if (out / "report.json").is_file() else {}
    return r.returncode, rep, r.stdout + r.stderr


def test_the_real_entry_passes_its_contract_on_the_issued_files_alone(issued, tmp_path):
    rc, rep, log = _check_only(issued, tmp_path, "ok")
    assert rc == 0 and rep["status"] == "CHECK_ONLY", (rep.get("error"), log[-2000:])
    con = rep["contract"]
    assert con["excluded_terms"] == RD.excluded_terms() and con["analysis_sha256"] == C.sha256_file(
        C.REPO / C.rel(RC.RESULT))
    #: the term sets the contract derives are the frozen record's retained counts -- derived, never typed
    kept = C.read_json(C.REPO / C.rel(RC.FROZEN))["sets"]["hybrid"]["retained_counts"]
    n = {k: len(v) for k, v in con["expected_terms"].items()}
    assert n == {"base": 0, "attention": kept["attention"], "ffn": kept["ffn"],
                 "aux": kept["attention"] + kept["ffn"]}
    assert "ISOLATION" not in log


def test_the_old_contract_could_not_run_on_a_pod(issued, tmp_path):
    """Non-vacuity: the dev box's raw re-hash (what the contract called before) reads the store's absolute paths --
    in the isolated tree it is refused, so a dev-box pass never showed the pod could check."""
    probe = issued.parent / "old_contract.py"
    probe.write_text("from stages.multi_operator_initialization import robust_calibration as RC\n"
                     "print('PROBLEMS', RC.check())\n")
    r = _pod(issued, script=str(probe))
    assert "ISOLATION" in (r.stdout + r.stderr) or "missing" in r.stdout, (r.stdout + r.stderr)[-1500:]


def test_the_setup_rederives_the_bound_conditions_from_the_issued_files(issued):
    """The setup's re-derivation (`depth_merge.session.kind_conditions`) on the pod's tree equals the dev box's: every
    record the contract reads is bound by sha256."""
    probe = issued.parent / "conditions.py"
    probe.write_text("import json\nfrom stages.multi_operator_initialization import launch as L\n"
                     "print('COND' + json.dumps(L.kind_conditions(L.RECAL), sort_keys=True))\n")
    r = _pod(issued, script=str(probe))
    line = next((x for x in r.stdout.splitlines() if x.startswith("COND")), None)
    assert line is not None, (r.stdout + r.stderr)[-1500:]
    from stages.multi_operator_initialization import launch as L
    got, want = json.loads(line[4:]), L.kind_conditions(L.RECAL)
    assert got == want
    for k in ("robust_analysis_sha256", "robust_exclusion_sha256", "robust_design_sha256", "sealed_calibration_sha256",
              "recurrent_compat_sha256", "init_record_sha256"):
        assert k in got


def _tamper_analysis(root: Path, *, repoint: bool) -> None:
    """The hybrid's analysis edited so the rule flags ANOTHER position with the same count: FFN position 3's errors
    swapped with an unflagged position's in every batch (the retained counts stay, the set does not); ``repoint`` also
    re-points the frozen exclusion at the edited analysis, so only the re-derivation of the set can see it."""
    p = root / C.rel(RC.RESULT)
    doc = json.loads(p.read_text())
    for row in doc["models"]["hybrid"]["per_batch"]:
        e = row["ffn"]["errors"]
        e["3"], e["20"] = e["20"], e["3"]
    C.write_json(p, doc)
    if repoint:
        f = root / C.rel(RC.FROZEN)
        fz = json.loads(f.read_text())
        fz["analysis_sha256"] = C.sha256_file(p)
        C.write_json(f, fz)


def _edit(rel: str, fn):
    def go(root: Path):
        p = root / rel
        p.write_bytes(fn(p.read_bytes()))
    return go


CASES = {
    "the frozen exclusion missing": (lambda r: (r / C.rel(RC.FROZEN)).unlink(), "not in this tree"),
    "the analysis missing": (lambda r: (r / C.rel(RC.RESULT)).unlink(), "not in this tree"),
    "the analysis tampered": (lambda r: _tamper_analysis(r, repoint=False), "names analysis"),
    "the analysis tampered and re-pointed": (lambda r: _tamper_analysis(r, repoint=True), "do not re-derive"),
    "the rule's code changed": (_edit("src/aadistill/training/module_outliers.py", lambda b: b + b"\n# x\n"),
                                "not the bytes the analysis"),
    "the design changed": (_edit(C.rel(RC.DESIGN), lambda b: b.replace(b"3.5", b"3.6", 1)), "one design"),
    "the init record of another init": (
        _edit("logs/stages/stage-1/multi_operator_initialization/inits/moi_ffn4864_q24_u28/init_record.json",
              lambda b: b.replace(b"761ba4aae19d18de", b"0000000000000000")), "not the one the sealed"),
    "the calibration code changed": (_edit("src/aadistill/training/train.py", lambda b: b + b"\n# x\n"),
                                     "is not the sealed calibration"),
}


@pytest.mark.parametrize("what", sorted(CASES))
def test_the_pod_contract_refuses_a_missing_tampered_or_mismatched_record(issued, tmp_path, what):
    change, match = CASES[what]
    keep = {}
    for rel in (C.rel(RC.FROZEN), C.rel(RC.RESULT), C.rel(RC.DESIGN), "src/aadistill/training/module_outliers.py",
                "src/aadistill/training/train.py",
                "logs/stages/stage-1/multi_operator_initialization/inits/moi_ffn4864_q24_u28/init_record.json"):
        keep[rel] = (issued / rel).read_bytes()
    try:
        change(issued)
        rc, rep, log = _check_only(issued, tmp_path, "bad")
    finally:
        for rel, b in keep.items():
            (issued / rel).write_bytes(b)
    assert rc == 3 and rep["status"] == "FAILED", log[-1500:]
    assert match in rep["error"]["error"], rep["error"]["error"][:1500]


# ==== 2. the takeover =============================================================================================

def _secured(tmp_path, name: str) -> Path:
    out = tmp_path / name / "store" / "out"
    out.mkdir(parents=True)
    return out


def _attempt(out: Path, run: str, *, chain=(), report=True, restored=None, records=(0, 1212)) -> None:
    for s in records:
        C.write_json(RD.step_path(out, s), {"schema": RD.STEP_SCHEMA, "run_id": run, "step": s})
    if report:
        C.write_json(out / "report.json", {"schema": RD.REPORT_SCHEMA, "run_id": run, "status": "FAILED",
                                           "attempt_chain": list(chain)})
    if restored is not None:
        C.write_json(out / "restored.json", restored)


def _archive(tmp_path, out: Path, run: str, name: str, *, kind: str = RECAL, after=None, edit=None) -> Path:
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    from stages.teacher_parent_initialization import launch as TL
    man = S.resume_manifest(L.VARIANT, kind, None, out, run)
    if edit is not None:
        man = edit(man)
    if after is not None:
        after(out)
    return TL.resume_archive(out.parent.parent, tmp_path / f"{name}.tgz", out=out, manifest=man)


def _main(tmp_path, run: str, resume: Path, name: str) -> tuple[int, dict, Path]:
    out = tmp_path / name
    rc = RD.main(["--run-id", run, "--out", str(out), "--work", str(tmp_path / "w"), "--status",
                  str(tmp_path / "s"), "--device", "cpu", "--resume", str(resume), "--check-only"])
    return rc, C.read_json(out / "report.json"), out


def test_the_launchers_real_archive_is_taken_over_without_the_old_completion(tmp_path):
    a = _secured(tmp_path, "a")
    _attempt(a, "moi_recal_A")
    C.write_json(a / "report.json", {"schema": RD.REPORT_SCHEMA, "run_id": "moi_recal_A", "status": "COMPLETE",
                                     "attempt_chain": []})
    tgz = _archive(tmp_path, a, "moi_recal_A", "a")
    rc, rep, out = _main(tmp_path, "moi_recal_B", tgz, "b")
    assert rc == 0 and rep["status"] == "CHECK_ONLY" and rep["attempt_chain"] == ["moi_recal_A"]
    assert rep["resumed_from"]["archive_sha256"] == C.sha256_file(tgz)
    assert RD.step_path(out, 0).is_file() and RD.step_path(out, 1212).is_file()
    r = C.read_json(out / "restored.json")
    assert r["schema"] == RD.RESTORED_SCHEMA and r["run_id"] == "moi_recal_B" and r["problems"] == []
    assert "report.json" in r["left_behind"]
    #: a directory source (the earlier session's directory) the same way
    got = RD.take_over(a.parent.parent, tmp_path / "from_dir", "moi_recal_C")
    assert got["source_runs"] == ["moi_recal_A"] and got["reusable"]


def test_a_lawful_a_b_c_chain_stands_also_without_the_middle_attempts_report(tmp_path):
    a = _secured(tmp_path, "a")
    _attempt(a, "moi_recal_A")
    tgz_a = _archive(tmp_path, a, "moi_recal_A", "a")
    for with_report in (True, False):
        rc, _rep, b = _main(tmp_path, "moi_recal_B", tgz_a, f"b_{with_report}")
        assert rc == 0
        if not with_report:
            (b / "report.json").unlink()
        sb = _secured(tmp_path, f"sb_{with_report}")
        shutil.copytree(b, sb, dirs_exist_ok=True)
        tgz_b = _archive(tmp_path, sb, "moi_recal_B", f"b_{with_report}")
        rc, rep, _c = _main(tmp_path, "moi_recal_C", tgz_b, f"c_{with_report}")
        assert rc == 0 and rep["attempt_chain"] == ["moi_recal_B", "moi_recal_A"], with_report


def _refusal_cases(tmp_path) -> dict:
    def build(name, *, run="moi_recal_A", kind=RECAL, after=None, edit=None, **kw):
        out = _secured(tmp_path, name)
        _attempt(out, kw.pop("report_run", run), **kw)
        return _archive(tmp_path, out, run, name, kind=kind, after=after, edit=edit)

    good = build("good")
    trunc = tmp_path / "truncated.tgz"
    trunc.write_bytes(good.read_bytes()[: len(good.read_bytes()) // 2])
    junk = tmp_path / "junk.tgz"
    junk.write_bytes(b"not a tar at all")

    def tamper(o):
        C.write_json(RD.step_path(o, 0), {"schema": RD.STEP_SCHEMA, "run_id": "moi_recal_A", "step": 0, "x": 1})

    def widen(o):
        r = C.read_json(o / "report.json")
        r["attempt_chain"] = ["moi_recal_FOREIGN"]
        C.write_json(o / "report.json", r)

    def other_schema(man):
        return {**man, "schema": "x/v9"}

    def foreign_report(o):
        C.write_json(o / "report.json", {"schema": PD.REPORT_SCHEMA, "run_id": "moi_recal_A", "attempt_chain": []})
    prep_out = _secured(tmp_path, "prep_dir")
    _attempt(prep_out, "moi_recal_A", report=False)
    foreign_report(prep_out)
    empty = _secured(tmp_path, "empty")
    C.write_json(empty / "unrelated.json", {"x": 1})
    return {
        "missing": (tmp_path / "nowhere.tgz", "no such archive"),
        "not an archive": (junk, "not an archive"),
        "truncated": (trunc, "unreadable archive"),
        "another kind's archive": (build("prep", kind=C.kinds()["prep"]), "not moi_recal's"),
        "a file that is not its manifest's": (build("tampered", after=tamper), "not the bytes"),
        "a report widened after the manifest": (build("widened", after=widen), "not the bytes"),
        "a report of another run": (build("other_run", report_run="moi_recal_X"), "report.json is run"),
        "a takeover record of another run": (
            build("other_restored", report=False, restored={"schema": RD.RESTORED_SCHEMA, "run_id": "moi_recal_X",
                                                            "source_runs": [], "problems": []}), "restored.json is run"),
        "another driver's takeover record": (
            build("prep_restored", report=False, restored={"schema": PD.RESTORED_SCHEMA, "run_id": "moi_recal_A",
                                                           "source_runs": [], "problems": []}), "not a takeover record"),
        "another driver's report (a directory)": (prep_out.parent.parent, "not this driver's"),
        "a manifest of another schema": (build("schema", edit=other_schema), "manifest is 'x/v9'"),
        "no evidence of this driver": (_archive(tmp_path, empty, "moi_recal_E", "empty"), "holds none"),
    }


def test_a_missing_corrupt_foreign_tampered_or_inconsistent_source_is_refused(tmp_path):
    for what, (src, match) in _refusal_cases(tmp_path).items():
        dest = tmp_path / f"dest_{what.replace(' ', '_')}"
        with pytest.raises(RD.DriverError, match=match):
            RD.take_over(src, dest, "moi_recal_B")
        #: a refused source leaves none of its files: at most the refusal's own takeover record
        left = sorted(q.relative_to(dest).as_posix() for q in dest.rglob("*") if q.is_file()) if dest.exists() else []
        assert left in ([], ["restored.json"]), (what, left)
        if left:
            assert C.read_json(dest / "restored.json")["problems"], what


def _prep_attempt(out: Path, run: str) -> None:
    for rel, doc in ((f"{HYBRID}/init_record.json", {"run_id": run, "status": "COMPLETE"}),
                     ("calibration/records/step_00000.json", {"run_id": run, "step": 0}),
                     ("report.json", {"run_id": run, "status": "COMPLETE", "attempt_chain": []}),
                     ("calibration/engineering.json", {"run_id": run, "cases": {}})):
        C.write_json(out / rel, doc)


def test_the_common_takeover_decides_every_prep_case_as_prep_driver_does(tmp_path):
    """Parity: `takeover.take_over` under moi_prep's spec and `prep_driver.take_over` (its frozen copy) take the same
    files, record the same chain and refuse the same sources."""
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    from stages.teacher_parent_initialization import launch as TL

    def arch(name, run, *, kind=C.kinds()["prep"], after=None, prior=True, restored=None):
        out = _secured(tmp_path, name)
        if prior:
            _prep_attempt(out, run)
        else:
            C.write_json(out / "unrelated.json", {"x": 1})
        if restored is not None:
            C.write_json(out / "restored.json", restored)
        man = S.resume_manifest(L.VARIANT, kind, None, out, run)
        if after:
            after(out)
        return TL.resume_archive(out.parent.parent, tmp_path / f"p_{name}.tgz", out=out, manifest=man)

    def tamper(o):
        C.write_json(o / f"{HYBRID}/init_record.json", {"status": "TAMPERED"})
    sources = {"lawful": arch("lawful", "moi_prep_A"), "other kind": arch("kind", "x", kind="mos_diag"),
               "tampered": arch("tampered", "moi_prep_A", after=tamper), "empty": arch("empty", "e", prior=False),
               "other run's record": arch("rec", "moi_prep_B", restored={"schema": PD.RESTORED_SCHEMA,
                                                                         "run_id": "moi_prep_C", "source_runs": [],
                                                                         "problems": []})}
    sources["directory"] = sources["lawful"].parent / "scr_dir"
    shutil.copytree(_secured(tmp_path, "dir_src").parent.parent, sources["directory"])
    _prep_attempt(sources["directory"] / "store" / "out", "moi_prep_A")

    def run(fn, src, dest):
        try:
            doc = fn(src, dest)
        except (PD.Stop, T.Refused) as exc:
            doc = {"refused": True, **C.read_json(dest / "restored.json")} if (dest / "restored.json").is_file() \
                else {"refused": str(exc)[:30]}
        files = sorted(q.relative_to(dest).as_posix() for q in dest.rglob("*") if q.is_file()) if dest.exists() else []
        return {k: v for k, v in doc.items() if k not in ("utc", "from", "root")}, files
    for what, src in sources.items():
        a = run(lambda s, d: PD.take_over(s, d, "moi_prep_Z"), src, tmp_path / f"pd_{what}")
        b = run(lambda s, d: T.take_over(s, d, "moi_prep_Z", T.prep_spec(), error=T.Refused), src,
                tmp_path / f"t_{what}")
        assert a == b, what


# ---- the reuse of batch records, through the real calibrate loop with the passes faked ----------------------------

def _con() -> dict:
    return RD.contract()


def _sealed_docs() -> list[dict]:
    recs, bad = RC.read_records(RC.sources()["hybrid"])
    assert not bad
    return [r["doc"] for r in recs]


def _robust_parts(doc: dict, con: dict) -> dict:
    """What `gradient_passes` returns for the robust objective on ``doc``'s batch: the excluded terms not built, each
    pass's module sum re-averaged over the retained terms; the Gram's FFN and whole-term entries replaced by finite
    positive values (descriptive numbers, invented here)."""
    keep = {k: set(v) for k, v in con["expected_terms"].items()}
    pts = con["layout"]["points"]
    n_p = {p: sum(1 for t in keep["aux"] if t.endswith(":" + p)) for p in pts}
    passes = copy.deepcopy(doc["passes"])
    for k, p in passes.items():
        p["module_by_term"] = {t: v for t, v in p["module_by_term"].items() if t in keep[k]}
        if keep[k]:
            p["module_sum"] = sum(float(v) / (len(pts) * n_p[t.split(":")[1]]) for t, v in p["module_by_term"].items())
    gram = copy.deepcopy(doc["gram"])
    w = gram["whole"]
    w["ff"], w["xx"] = w["ff"] * 1e-4, w["aa"] + w["ff"] * 1e-4
    return {"passes": passes, "gram": gram, "nonfinite_tensors": []}


class _Layout:
    def __init__(self, con):
        lay = con["layout"]
        self.points, self.layers, self.schedule = tuple(lay["points"]), tuple(range(lay["logical_layers"])), \
            tuple(lay["schedule"])
        self.excluded = {p: frozenset(con["excluded_terms"].get(p, ())) for p in lay["points"]}
        self.terms = [(l, p) for l in self.layers for p in self.points if l not in self.excluded[p]]


def _env(con):
    return SimpleNamespace(student=object(), trainer=SimpleNamespace(module_layout=_Layout(con)))


class _Status:
    def __init__(self):
        self.marks = []

    def mark(self, m):
        self.marks.append(m)


def _fake_passes(monkeypatch, con, docs):
    from stages.module_output_supervision import driver as MD
    by = {d["step"]: d for d in docs}
    calls = []
    monkeypatch.setattr(MD, "fingerprint", lambda m: "fp0")
    monkeypatch.setattr(MD, "_batch", lambda tr, s: (by[s]["batch"]["block_indices"], by[s]["batch"]["kd_total"], None))
    monkeypatch.setattr(MD, "named_trainable", lambda tr: [])

    def passes(tr, s, dev):
        calls.append(s)
        return _robust_parts(by[s], con)
    monkeypatch.setattr(MD, "gradient_passes", passes)
    return calls


def _ident(con, docs) -> dict:
    return RD.run_identity(dict(docs[0]["identity"]["inputs"]), con)


@STORES
def test_only_valid_records_of_this_identity_from_the_verified_chain_are_reused(tmp_path, monkeypatch):
    con, docs = _con(), _sealed_docs()
    calls = _fake_passes(monkeypatch, con, docs)
    ident = _ident(con, docs)
    out = tmp_path / "out"
    lay = RD.trainer_layout(_env(con).trainer)
    steps = [d["step"] for d in docs]

    def prior(s, run="moi_recal_A", **change):
        rec = {"schema": RD.STEP_SCHEMA, "run_id": run, "step": s, "identity": copy.deepcopy(ident),
               "batch": dict(next(d for d in docs if d["step"] == s)["batch"]), "layout": copy.deepcopy(lay),
               "parameters": {"before": "fp0", "after": "fp0", "unchanged": True},
               **_robust_parts(next(d for d in docs if d["step"] == s), con)}
        w = rec["gram"]["whole"]
        rec["rho"] = math.sqrt(w["xx"]) / math.sqrt(w["bb"])
        for k, v in change.items():
            v(rec)
        C.write_json(RD.step_path(out, s), rec)
    prior(steps[0])                                                           #: valid, the chain's: reused
    prior(steps[1], run="moi_recal_FOREIGN")                                  #: another run
    prior(steps[2], drop=lambda r: r["passes"]["attention"]["module_by_term"].pop("0:attention"))
    prior(steps[3], ident=lambda r: r["identity"]["inputs"].update(init_model_safetensors_sha256="x"))
    prior(steps[4], params=lambda r: r["parameters"].update(after="fp1"))
    prior(steps[5], nan=lambda r: r["gram"]["whole"].update(ff=float("nan")))
    got = RD.calibrate(_env(con), out, "cpu", "moi_recal_B", _Status(), ident, None, allowed={"moi_recal_B",
                                                                                            "moi_recal_A"},
                       contract_doc=con)
    assert {s for s, d in got["batches"].items() if d["reused"]} == {steps[0]}
    assert sorted(calls) == sorted(steps[1:])
    assert set(got["reuse_refused"]) == set(steps[1:6])
    for s in steps[1:]:
        r = C.read_json(RD.step_path(out, s))
        assert r["run_id"] == "moi_recal_B" and r["parameters"]["unchanged"] is True and r["layout"] == lay


@STORES
def test_a_batch_whose_parameters_change_stops_the_run(tmp_path, monkeypatch):
    from stages.module_output_supervision import driver as MD
    con, docs = _con(), _sealed_docs()
    _fake_passes(monkeypatch, con, docs)
    seq = iter(["fp0", "fp0", "fp1"])
    monkeypatch.setattr(MD, "fingerprint", lambda m: next(seq))
    with pytest.raises(RD.DriverError, match="parameters changed"):
        RD.calibrate(_env(con), tmp_path / "out", "cpu", "moi_recal_B", _Status(), _ident(con, docs), None,
                     allowed={"moi_recal_B"}, contract_doc=con)


# ==== 3. the readout ==============================================================================================

def _session(con, docs) -> tuple[list[dict], dict]:
    ident = _ident(con, docs)
    lay = RD.trainer_layout(_env(con).trainer)
    robust = []
    for d in docs:
        rec = {"schema": RD.STEP_SCHEMA, "run_id": "moi_recal_B", "step": d["step"], "identity": copy.deepcopy(ident),
               "batch": dict(d["batch"]), "layout": copy.deepcopy(lay),
               "parameters": {"before": "fp0", "after": "fp0", "unchanged": True}, **_robust_parts(d, con)}
        w = rec["gram"]["whole"]
        rec["rho"] = math.sqrt(w["xx"]) / math.sqrt(w["bb"])
        robust.append(rec)
    report = {"schema": RD.REPORT_SCHEMA, "run_id": "moi_recal_B", "attempt_chain": ["moi_recal_A"],
              "status": "COMPLETE", "identity": ident, "contract": con,
              "calibration": {"parameters_unchanged": True, "fingerprint_before": "fp0", "fingerprint_after": "fp0",
                              "refused_optimizer_steps": 0}}
    return robust, report


def _readout(robust, docs, report, **kw):
    return RA.readout(robust, docs, kw.pop("frozen", C.read_json(C.REPO / C.rel(RC.FROZEN))), report,
                      batches=PD.mos_diagnostic()["batches"]["block_indices"], lay=kw.pop("lay", RD.layout()),
                      sealed_identity=RD.sealed_calibration()["identity"])


@STORES
def test_a_lawful_session_reads_out_lambda_and_every_descriptive_figure():
    con, docs = _con(), _sealed_docs()
    robust, report = _session(con, docs)
    out = _readout(robust, docs, report)
    assert out["problems"] == []
    med = sorted(math.sqrt(r["gram"]["whole"]["xx"] / r["gram"]["whole"]["bb"]) for r in robust)
    from stages.module_output_supervision import diagnostic as MD
    assert out["coefficient"]["raw"] == pytest.approx(0.25 / ((med[3] + med[4]) / 2))
    assert out["coefficient"]["value"] == MD.round_sig(out["coefficient"]["raw"]) and out["coefficient"]["frozen"] is False
    row = out["per_batch"][0]
    sealed_w = docs[0]["gram"]["whole"]
    assert row["rho_full"] == pytest.approx(math.sqrt(sealed_w["xx"] / sealed_w["bb"]))
    assert row["weighted"]["lambda_robust_x_rho_full"] == pytest.approx(out["coefficient"]["value"] * row["rho_full"])
    assert row["reproduction"]["base_relative_difference"] == pytest.approx(0.0)
    kept = C.read_json(C.REPO / C.rel(RC.FROZEN))["sets"]["hybrid"]["retained_counts"]
    assert out["supervision"]["expected_terms_robust"] == {"base": 0, "attention": kept["attention"],
                                                           "ffn": kept["ffn"], "aux": kept["attention"] + kept["ffn"]}
    for k in ("norm_base", "norm_attention", "norm_ffn_full", "norm_ffn_robust", "norm_joint_full",
              "norm_joint_robust"):
        assert set(out["norms"][k]) == {"median", "min", "max"}


READOUT_CASES = {
    "a retained term missing": (lambda r, s, rep: r[2]["passes"]["attention"]["module_by_term"].pop("5:attention"),
                                "not the 36 derived"),
    "an excluded term built": (lambda r, s, rep: r[0]["passes"]["aux"]["module_by_term"].update({"3:ffn": 1.0}),
                               "extra ['3:ffn']"),
    "a batch twice": (lambda r, s, rep: r.__setitem__(7, copy.deepcopy(r[6])), "once each"),
    "a batch missing": (lambda r, s, rep: r.pop(), "once each"),
    "another batch's rows": (lambda r, s, rep: r[1]["batch"].update(kd_total=1), "is not the registered"),
    "a pass's KD rows": (lambda r, s, rep: r[3]["passes"]["ffn"].update(kd_total=7), "KD rows"),
    "a non-finite Gram entry the field missed": (lambda r, s, rep: r[4]["gram"]["whole"].update(aa=float("inf")),
                                                 "not finite"),
    "a non-finite sum": (lambda r, s, rep: r[4]["passes"]["aux"].update(module_sum=float("nan")), "finite"),
    "a zero base norm": (lambda r, s, rep: r[5]["gram"]["whole"].update(bb=0.0), "not positive"),
    "a negative norm": (lambda r, s, rep: r[5]["gram"]["whole"].update(ff=-1.0), "not positive"),
    "the parameters changed": (lambda r, s, rep: r[6]["parameters"].update(after="fp1"), "fingerprint"),
    "a module sum off its terms": (lambda r, s, rep: r[0]["passes"]["ffn"].update(
        module_sum=r[0]["passes"]["ffn"]["module_sum"] * 1.01), "configured weights"),
    "another identity": (lambda r, s, rep: r[1]["identity"]["robust"].update(rule_sha256="x"), "another identity"),
    "the inputs not the sealed ones": (lambda r, s, rep: [x["identity"]["inputs"].update(
        init_model_safetensors_sha256="x") for x in [*r, rep]], "inputs"),
    "the implementation not the sealed one": (lambda r, s, rep: [x["identity"]["implementation"]["files_sha256"].update(
        {"src/aadistill/training/train.py": "x"}) for x in [*r, rep]], "not reusable"),
    "a sealed record off the sealed identity": (lambda r, s, rep: s[2]["identity"].update(design_sha256="x"),
                                                "sealed step"),
    "an optimizer step attempted": (lambda r, s, rep: rep["calibration"].update(refused_optimizer_steps=1),
                                    "optimizer steps"),
}


@STORES
@pytest.mark.parametrize("what", sorted(READOUT_CASES))
def test_the_readout_refuses_an_incomplete_or_invalid_measurement(what):
    con, docs = _con(), _sealed_docs()
    robust, report = _session(con, docs)
    docs = copy.deepcopy(docs)
    change, match = READOUT_CASES[what]
    change(robust, docs, report)
    out = _readout(robust, docs, report)
    assert any(match in p for p in out["problems"]), out["problems"][:6]
    assert "coefficient" not in out


@STORES
def test_the_term_sets_follow_the_layout_not_a_count():
    """Another layout (fewer logical layers) derives other term sets, so the same records no longer read out."""
    con, docs = _con(), _sealed_docs()
    robust, report = _session(con, docs)
    lay = {**RD.layout(), "logical_layers": RD.layout()["logical_layers"] - 2}
    out = _readout(robust, docs, report, lay=lay)
    assert any("derived" in p for p in out["problems"])


# ---- the completion the launcher reads ----------------------------------------------------------------------------

@STORES
def test_the_completion_needs_every_batch_valid_under_the_reports_identity(tmp_path):
    from stages.multi_operator_initialization import launch as L
    con, docs = _con(), _sealed_docs()
    robust, report = _session(con, docs)
    C.write_json(tmp_path / "report.json", report)
    for i, r in enumerate(robust):
        if i % 2:
            r["run_id"] = "moi_recal_A"
        C.write_json(RD.step_path(tmp_path, r["step"]), r)
    assert L.recal_completion(tmp_path) == {}
    bad = copy.deepcopy(robust[3])
    bad["passes"]["ffn"]["module_by_term"].pop("0:ffn")
    C.write_json(RD.step_path(tmp_path, bad["step"]), bad)
    assert list(L.recal_completion(tmp_path)) == [f"batch:{bad['step']}"]
    C.write_json(tmp_path / "report.json", {**report, "status": "FAILED"})
    assert "report" in L.recal_completion(tmp_path)
