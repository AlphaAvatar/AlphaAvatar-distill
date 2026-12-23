#!/usr/bin/env python3
"""FAA's pre-issue checks (the issuer runs them: ``launch.VARIANT.issue_checks``), and the commands of the round.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/ffn_attention_allocation/readiness.py check [--live]     # both kinds, $0
    ... readiness.py commands                                                          # the round's commands

``faa_build``: the round's records are their derivations (design, selection, structures, expected plans), the
recorded attention table is reusable, the arms are not built yet (an adopted init is never rebuilt), no pod or
volume, the dev box keeps its 2 GiB after the build's evidence.

``faa_train``: each arm's formal plan exists, is the derivation from its adopted init record and differs from its
expected plan in the initialization's identity alone (`plans.formal_problems`); each adopted init stands
(`inits.record_problems`); the central comparator is reusable (`baseline.check`); no pod or volume; the dev box keeps
its 2 GiB after the pair's evidence. An EXPECTED plan is never issued. The relay room is the launch gate's
(`session.relay_room`, on the formal plans), the funding the issuer's (`SE.funding_problems`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.ffn_attention_allocation import common as C  # noqa: E402

GIB = 2 ** 30
DEV_BOX_RESERVE_BYTES = 2 * GIB


def _account(pos: dict) -> list[str]:
    if not pos:
        return ["no live position read"]

    def n(x) -> int:
        return len(x) if isinstance(x, (list, tuple)) else int(x or 0)
    bad = []
    if n(pos.get("account_pods")):
        bad.append(f"the account holds pod(s) {pos.get('account_pods')}: reconcile before any session")
    if n(pos.get("account_volumes")):
        bad.append(f"the account holds network volume(s) {pos.get('account_volumes')}")
    return bad


def _dev_box(kind: str, dev: dict | None) -> list[str]:
    from stages.depth_merge import session as S
    from stages.ffn_attention_allocation import launch as L
    if dev is None:
        from stages.depth_merge import storage as ST
        dev = ST.dev_box_live()
    need = int(S.evidence_bound_gib(kind, L.VARIANT) * GIB) + DEV_BOX_RESERVE_BYTES
    return [] if int(dev["free_bytes"]) >= need else [
        f"the dev box has {dev['free_gib']} GiB free, less than the session's evidence bound and the 2 GiB reserve "
        f"({need / GIB:.2f} GiB)"]


def records_problems(root: Path = REPO) -> list[str]:
    """The round's records are their derivations ($0)."""
    from stages.ffn_attention_allocation import build_driver as BD
    from stages.ffn_attention_allocation import plans as PLN
    bad = []
    try:
        c = BD.contract()
        if c.get("selection_is_derivation") is False:
            bad.append("selection.json is not the derivation")
    except BD.DriverError as exc:
        bad.append(str(exc))
    bad += PLN.check_expected(root)
    return bad


def build_ready(arm: str | None, request: dict, root: Path = REPO, *, dev: dict | None = None) -> dict:
    from stages.ffn_attention_allocation import inits as I
    if arm is not None:
        return {"ok": False, "problems": ["faa_build builds both arms; it takes no --arm"], "checks": {}}
    checks = {"records": records_problems(root),
              "not_built": [f"{a} is already built and adopted ({I.adopted_path(a)}): never rebuilt"
                            for a in C.arm_names(root) if (Path(root) / I.adopted_path(a)).is_file()],
              "account": _account(request.get("position") or {}),
              "dev_box": _dev_box(C.kinds(root)["build"], dev)}
    problems = [f"{k}: {x}" for k, v in checks.items() for x in v]
    return {"schema": "aadistill.stage1.ffn_attention_allocation.readiness/v1", "kind": C.kinds(root)["build"],
            "checked_utc": C.utc(), "ok": not problems, "problems": problems, "checks": checks}


def train_ready(arm: str | None, request: dict, root: Path = REPO, *, dev: dict | None = None,
                central: dict | None = None) -> dict:
    from stages.ffn_attention_allocation import baseline as B
    from stages.ffn_attention_allocation import inits as I
    from stages.ffn_attention_allocation import plans as PLN
    arms = C.arm_names(root) if arm is None else (arm,)
    if arm is not None and arm not in C.arm_names(root):
        return {"ok": False, "problems": [f"{arm} is not an arm of this round"], "checks": {}}
    checks = {"formal_plans": [f"{a}: {b}" for a in arms for b in PLN.formal_problems(a, root)],
              "inits": [f"{a}: {b}" for a in arms for b in (
                  I.record_problems(a, C.read_json(Path(root) / I.adopted_path(a)), root)
                  if (Path(root) / I.adopted_path(a)).is_file() else ["not built and adopted"])]}
    try:
        c = central if central is not None else B.check(root)
        checks["central"] = list(c.get("material_incompatibilities") or [])
    except Exception as exc:  # noqa: BLE001 -- an unreadable central check is a refusal
        checks["central"] = [f"the central reuse check could not run: {type(exc).__name__}: {exc}"]
    checks["account"] = _account(request.get("position") or {})
    checks["dev_box"] = _dev_box(C.kinds(root)["train"], dev)
    problems = [f"{k}: {x}" for k, v in checks.items() for x in v]
    return {"schema": "aadistill.stage1.ffn_attention_allocation.readiness/v1", "kind": C.kinds(root)["train"],
            "arm": arm, "checked_utc": C.utc(), "ok": not problems, "problems": problems, "checks": checks}


ENV = {"PYTHONPATH": "src:scripts:scripts/stages/stage-1"}
PY = ".venv/bin/python"
LAUNCHER = "scripts/stages/stage-1/ffn_attention_allocation/launch.py"
CREATE_ATTEMPTS = 144                  #: 12 h of capacity retries at 300 s (the FL rounds' window)
CREATE_RETRY_SECONDS = 300


def commands(root: Path = REPO, *, session_commit: str = "<SESSION_COMMIT>") -> dict:
    """The round's commands, in order, each with its gate. Nothing here runs; every paid step waits for its grant."""
    from stages.ffn_attention_allocation import launch as L
    kb, kt = C.kinds(root)["build"], C.kinds(root)["train"]
    run_b, run_t = f"{kb}_<UTC>", f"{kt}_<UTC>"
    d = "scripts/stages/stage-1/ffn_attention_allocation"
    tr = C.round_doc(root)["gpu"]["container_disk_gb"]
    store = C.round_doc(root)["storage"]["local_store"]
    per_gpu = float(C.round_doc(root)["gpu"]["price_bound_usd_per_hour"])
    c8 = session_commit[:8] if not session_commit.startswith("<") else "<C8>"

    def launch(kind: str, run: str, gpus: int, disk: int, extra: list[str] = ()) -> list[str]:
        #: --max-price is the WHOLE POD's hourly price (study_engineering's parser): one L40S = the per-GPU bound, the
        #: pair's pod = two of them
        return [PY, LAUNCHER, "launch", "--kind", kind, *extra, "--run-id", run, "--session-commit", session_commit,
                "--bundle", f"aad_autoinit_{c8}.bundle", "--scr", f"{store}/{run}",
                "--max-price", f"{per_gpu * gpus:.2f}",
                "--gpu-count", str(gpus), "--disk-gb", str(disk), "--create-attempts", str(CREATE_ATTEMPTS),
                "--create-retry-seconds", str(CREATE_RETRY_SECONDS)]
    cmd = lambda *a: {"env": ENV, "argv": [PY, *a]}  # noqa: E731
    return {
        "0_prepare_check": {**cmd(f"{d}/readiness.py", "check", "--live"), "gate": "$0: records, quote, readiness"},
        "1_grant_build": {**cmd(LAUNCHER, "grant", "--kind", kb, "--decision", "<the maintainer's decision>",
                                "--granted-by", "maintainer", "--project-cap-usd", "<the decision's cap>"),
                          "gate": "the maintainer's decision (and a top-up when the funding needs one)"},
        "2_issue_build": {**cmd(LAUNCHER, "issue", "--kind", kb, "--run-id", run_b, "--expected-usd", "<proposal>",
                                "--hard-cap-usd", "<the grant's per-session cap, unrounded>"),
                          "gate": "build_ready (records, not built, no pod, dev box); readiness.json beside it. The "
                                  "kind has no attempt rule: its fixed driver minutes price to the cap at the price "
                                  "bound, so a cap rounded down is refused by the launch's all-in check (2026-12-23)"},
        "3_session_commit_and_bundle": {"shell": f"git add -A logs/stages/stage-1/ffn_attention_allocation/runs/{run_b} "
                                                 "&& git commit && git push origin HEAD:research/reasoning-inheritance",
                                        "python": "from stages.phase_c1 import bundle as B; B.stage_bundle(Path('.'), "
                                                  f"SESSION_COMMIT, workdir=Path('{store}/{run_b}/bundle_stage'))"},
        "4_launch_build": {"env": ENV, "argv": launch(kb, run_b, 1, int(tr["build"])), "stdin": "/dev/null",
                           "gate": "the issued artifact, the session commit, the relay room for both inits; in a "
                                   "uniquely named tmux session"},
        "5_closeout_build": {**cmd(LAUNCHER, "closeout", "--kind", kb, "--run-id", run_b, "--scr", f"{store}/{run_b}"),
                             "gate": "the provider confirms the pod gone"},
        "6_adopt_inits": {**cmd(f"{d}/inits.py", "adopt", "--run-id", run_b),
                          "gate": "every init record legal (inits.record_problems: gates, heads, smoke check)"},
        "7_formal_plans": {**cmd("scripts/stages/stage-1/depth_merge/plan.py", "--arm", "<arm>", "--init-record",
                                 "logs/stages/stage-1/ffn_attention_allocation/inits/<arm>/init_record.json", "--write"),
                           "then": cmd(f"{d}/plans.py", "formal-check"),
                           "gate": "each formal plan differs from its expected plan in the initialization's identity "
                                   "alone"},
        "8_quote_and_storage": {**cmd(f"{d}/quote.py", "--live", "--write"),
                                "gate": "the relay room for the pair (the storage decision applied first)"},
        "9_grant_train": {**cmd(LAUNCHER, "grant", "--kind", kt, "--decision", "<the maintainer's decision>",
                                "--granted-by", "maintainer", "--project-cap-usd", "<the decision's cap>"),
                          "gate": "the maintainer's decision; a pair kind is granted WITHOUT --arms (--arms rewrites "
                                  "the caps)"},
        "10_issue_train": {**cmd(LAUNCHER, "issue", "--kind", kt, "--run-id", run_t, "--expected-usd", "<proposal>",
                                 "--hard-cap-usd", "<what the ceiling leaves, rounded down>"),
                           "gate": "train_ready (formal plans, inits, central, no pod, dev box) and the attempt's terms"},
        "11_launch_train": {"env": ENV, "argv": launch(kt, run_t, 2, int(tr["train_pair"])), "stdin": "/dev/null",
                            "gate": "two L40S on ONE pod (the pair gate); both arms released together by the barrier"},
        "12_closeout_train": {**cmd(LAUNCHER, "closeout", "--kind", kt, "--run-id", run_t, "--scr", f"{store}/{run_t}"),
                              "gate": "the pair's report (pair.json and each arm's report) and every arm's sets"},
        "resume_one_arm": {"stage": cmd(LAUNCHER, "stage-resume", "--kind", kt, "--arm", "<arm>", "--run-id",
                                        f"{kt}_<UTC>", "--from", "<the failed attempt's scr>"),
                           "issue": cmd(LAUNCHER, "issue", "--kind", kt, "--arm", "<arm>", "--run-id", f"{kt}_<UTC>",
                                        "--resume-from", "<staged archive>@<sha256>", "--expected-usd", "<terms>",
                                        "--hard-cap-usd", "<what the ceiling leaves>"),
                           "launch": {"env": ENV, "argv": launch(kt, f"{kt}_<UTC>", 1, int(tr["train_one_arm"]),
                                                                 ["--arm", "<arm>", "--resume-from",
                                                                  "<staged archive>@<sha256>"])},
                           "gate": "failure recovery only: the pair released this arm earlier (session."
                                   "single_arm_problems); only its own save points; never the other arm's or the "
                                   "central arm's"},
        "variant": {"kinds": list(L.VARIANT.kinds), "pair_kinds": {k: list(v) for k, v in L.VARIANT.pair_kinds.items()},
                    "pair_disk_gb": L.VARIANT.pair_disk_gb}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("check", "commands"))
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "commands":
        print(json.dumps(commands(), indent=1))
        return 0
    pos = {}
    if a.live:
        from stages.ffn_attention_allocation import quote as Q
        pos = Q.live_readings()["position"]
    doc = {"build": build_ready(None, {"position": pos}), "train": train_ready(None, {"position": pos})}
    if a.write:
        (C.RESULTS / "faa_readiness.json").write_text(C.dumps(doc))
    print(json.dumps({k: {"ok": v["ok"], "problems": v["problems"][:8]} for k, v in doc.items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
