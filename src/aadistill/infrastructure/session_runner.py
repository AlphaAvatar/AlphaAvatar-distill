"""One runner for every paid pod session. It consumes a spec and nothing else.

This is `scripts/pod/autoinit_preflight_launch.py`'s `Preflight` **transformed**,
not rewritten. The flow that has been verified on hardware — detached start with
a durable descriptor, an independent provider-side watchdog, continuous log
relay, four budget thresholds, the artifact gate, provider-confirmed teardown —
survives here in substance, step for step. What changed is where the *session's*
facts come from: they arrive in a :class:`~aadistill.infrastructure.session.SessionSpec`
instead of in a subclass's overrides plus a mutated module global.

The runner is never subclassed and never mutates a module global. Those two
sentences are the whole point: three paid pods were lost to a session inheriting
a requirement it never declared, and a contract that cannot be inherited cannot
be inherited silently.

Four budget layers, in the order they are trusted, unchanged:

1. the **authorization artifact** — loaded before a pod exists, bound to the
   session's plan hash, and consulted before every priced decision;
2. the **soft stop** inside the driver — it refuses to start a stage it cannot
   finish before the artifact reserve;
3. this runner's teardown at the success marker or at any blocking failure,
   through the artifact gate;
4. the **independent watchdog**, which polls the provider, terminates at the hard
   threshold and verifies the pod is gone.

`--terminate-after` is set and never trusted; it has never been observed to fire.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from aadistill.governance.authorization import AuthorizationError
from .artifact_gate import ArtifactManifest, evaluate_teardown, verify_extracted
from .log_relay import LogRelay, RelaySpec
from .provider import GONE_STATUSES, RunPodProvider, read_api_key, reconcile_account
from .remote import JobSpec, SSHTarget, probe, start_detached
from .session import (
    SessionContext, SessionSpec, SessionSpecError, missing_arguments,
)

#: The pod's workspace and checkout roots are NOT here. They were `WS` and
#: `REPO` module constants, consumed by nineteen f-strings that build remote
#: commands, so supporting a second image meant patching this module's globals.
#: They come from `ExecutionCommands` now and are read through `self.ws` and
#: `self.repo`, which every one of those f-strings uses.

PROBE_COMMAND = (
    "echo \"SETUP_DONE=$(grep -c 'MARKER:SETUP_DONE' {status} 2>/dev/null | tail -1)\"; "
    "echo \"HOST_COLD=$(grep -c 'HOST_COLD' {status} 2>/dev/null | tail -1)\"; "
    "echo \"SETUP_RC=$(grep -o 'SETUP_RC=[0-9]*' {log} 2>/dev/null | tail -1 | cut -d= -f2)\"; "
    "echo \"TAIL=$(tail -1 {log} 2>/dev/null)\""
)


#: The provider's own answer that it has no machine for the request: retried on
#: the acquisition window. Matched case-insensitively against the create's whole
#: output; RunPod answers ``{"error":"There are no longer any instances available
#: with the requested specifications. ..."}``.
CAPACITY_REFUSAL = re.compile(
    r"no longer any instances|\bno instances\b|no capacity|not enough capacity|"
    r"insufficient capacity|out of stock", re.I)


def answer_pod(stdout: str, text: str) -> tuple[str, object]:
    """``(pod id, returned costPerHr)`` from a create's answer; ``("", None)`` when it names no pod."""
    try:
        body = json.loads(stdout)
        if isinstance(body, dict) and body.get("id"):
            #: `costPerHr` in the CLI's create output; `cost` on a REST v2 pod
            return str(body["id"]), body.get("costPerHr", body.get("cost"))
    except ValueError:
        pass
    m = re.search(r'"id"\s*:\s*"([^"]+)"', text)
    return (m.group(1), None) if m else ("", None)


def provider_cli_facts(cli: str) -> dict:
    """The provider CLI's own version and whether its ``pod create`` takes
    ``--terminate-after``, read from the binary at $0. RunPod never enforced that
    deadline and runpodctl 2.12 removed the flag; a CLI that still has it gets
    it, one that does not is not handed a flag it would refuse. Either way the
    independent watchdog is the deadline that acts."""
    facts = {"path": cli, "version": None, "pod_create_terminate_after": False}
    try:
        v = subprocess.run([cli, "version"], capture_output=True, text=True, timeout=60)
        facts["version"] = (v.stdout or v.stderr).strip()[:120] or None
        h = subprocess.run([cli, "pod", "create", "--help"], capture_output=True, text=True, timeout=60)
        facts["pod_create_terminate_after"] = "--terminate-after" in (h.stdout + h.stderr)
    except (OSError, subprocess.SubprocessError) as exc:
        facts["error"] = f"{type(exc).__name__}: {exc}"
    return facts


def data_center_groups(value) -> list[str]:
    """``"A,B;C"`` -> ``["A,B", "C"]``: the datacenter groups a launcher rotates through."""
    groups = []
    for g in str(value or "").split(";"):
        ids = [d.strip() for d in g.split(",") if d.strip()]
        if ids:
            groups.append(",".join(ids))
    return groups


class ImageIdentityUnavailable(RuntimeError):
    """The provider would not confirm what image the pod is running.

    Raised, not defaulted. Every artifact this project produces records the
    image it was produced under; continuing with the image we *asked for*, when
    the control plane will not say what is actually running, would put an
    unverified identity into a reproducibility record. The session tears down
    before the driver starts instead.
    """


def parse_setup_probe(stdout: str) -> dict:
    """Read the probe by LABEL, never by line position; a positional read has
    misreported a setup probe and cost a paid session."""
    out = {"setup_done": "0", "host_cold": "0", "setup_rc": "", "tail": ""}
    for line in stdout.splitlines():
        key, _, value = line.partition("=")
        if key.strip().lower() in out:
            out[key.strip().lower()] = value.strip()
    return out


def _first_existing(paths) -> str | None:
    for candidate in paths:
        if Path(candidate).is_file():
            return candidate
    return None


def watchdog_journal_name(pod_id: str | None, suffix: str = "jsonl") -> str:
    """The watchdog journal for ONE provider resource, named by its pod id.

    Every resource writes its own path from the backstop's first tick. There is
    no shared `watchdog.jsonl` and nothing is renamed: the previous scheme wrote
    a fixed path and moved it aside when a new draw started, which isolates
    nothing, because `Journal.write` reopens by path on every event. A watchdog
    that had not yet exited recreated the shared path and wrote its final poll
    and `watchdog_end` into the NEXT resource's journal, while its own archive
    was left without an ending.

    Named by pod id rather than by draw number so a cost on an invoice can be
    traced to the backstop that watched it, and so `record_draw` and the
    watchdog itself derive the same name at different moments without having to
    agree on when `self.pod_id` changed.
    """
    return f"watchdog_{pod_id}.{suffix}"


def streams_at_risk(manifest: ArtifactManifest | None,
                    declared_streams) -> tuple[str, ...] | None:
    """What may be mid-truncation at teardown, from the two sources that know.

    `evaluate_teardown`'s emergency path must be able to tell a TRUNCATED
    append-only stream from an artifact that was simply never written, and it
    refuses to guess: give it no evidence (`None`) and it demands that the
    caller name the streams it is truncating.

    The manifest is that evidence when it exists. When it does not -- the
    collector failed, or the transfer did -- the SPEC still settles the question
    for one case: a session that declares no append-only streams has none to
    truncate, whatever became of the manifest. That is evidence, not an
    assumption, and it decides between the gate's clean recorded-loss route and
    an `ArtifactError` raised in the middle of teardown.

    C2 attempt 3 took the second route. Its failure spec was unloadable, so
    `manifest` was `None`; it declares no event streams, so it could never
    satisfy "name the streams you are truncating"; and the launcher aborted
    after the pod was already gone. Reported as a launcher error, the actual
    failure -- an empty calibration registry in stage A -- was one layer down.

    `None`, the strict rule, is kept for the only genuinely uninformed case:
    streams ARE declared and the manifest that would say whether they settled
    is gone.
    """
    if manifest is not None:
        return (tuple(manifest.completion_marker_failures)
                + tuple(manifest.still_being_written))
    return () if not tuple(declared_streams) else None


def poll_lifetime(args, hard_terminate_minutes: float) -> tuple[bool, str]:
    """How long the launcher polls (`--poll-limit-min`), against how long the session's pod may run.

    The poll loop ends at its limit and the launcher then collects and tears the pod down, whatever the driver is
    doing. A limit shorter than the plan's hard bound therefore ends a session the plan funds: a launcher's 600 min
    default once ended a training session at 605 of its 3,420 planned minutes, one seed mid-training.
    So the limit is derived from the plan, not inherited: ``None`` resolves (on ``args``) to the hard bound plus two
    poll intervals -- the watchdog ends the pod at the hard bound, and the next poll sees it gone. A value given
    below that is refused before any provider resource exists. Polling past the hard bound costs nothing: the
    pod is gone by then, and the loop ends on the first poll that sees it.
    """
    step = float(getattr(args, "poll_seconds", 60.0) or 60.0) / 60.0
    floor = float(hard_terminate_minutes) + 2 * step
    given = getattr(args, "poll_limit_min", None)
    if given is None:
        args.poll_limit_min = math.ceil(floor * 10) / 10
        return True, (f"polling {args.poll_limit_min:.1f} min: the plan's {hard_terminate_minutes:.1f} min hard bound "
                      f"plus two {step * 60:.0f} s polls (derived)")
    if float(given) < floor:
        return False, (f"--poll-limit-min {float(given):.1f} ends polling before the pod's {hard_terminate_minutes:.1f} "
                       f"min hard bound (+ two polls = {floor:.1f}): the launcher would tear the session down while its "
                       "driver still runs. Leave it unset to derive it from the plan.")
    return True, f"polling {float(given):.1f} min against a {hard_terminate_minutes:.1f} min hard bound"


#: What a poll saw, as distinct from WHY. `not state.billing` is one condition
#: with several causes, and the launcher used to report all of them as "the pod
#: is gone -- the watchdog acted".
STOP_BY_WATCHDOG = "watchdog_hard_termination"
STOP_BY_PROVIDER = "provider_stopped_or_terminated"
STOP_STOPPED_NOT_GONE = "provider_stopped_pod_still_exists"
STOP_UNKNOWN = "unknown_pod_not_billing"


def observed_stop_cause(state: "PodState", *,
                        watchdog_journal: Path | str | None,
                        elapsed_minutes: float,
                        hard_terminate_minutes: float) -> dict:
    """Why did this pod stop billing? Classified from evidence, never asserted.

    A session has stopped well short of its hard threshold because the PROVIDER
    ACCOUNT BALANCE ran out, and both the launcher log and the emergency
    closeout recorded that the watchdog had terminated the pod at that
    threshold -- while the watchdog's own journal showed no action taken and
    `over_hard_limit` false on every tick. Two records asserting a cause neither
    had checked.

    The journal is the evidence and it is on disk, so this reads it. The three
    causes are genuinely different: a watchdog termination means the budget
    boundary worked, a provider stop means something outside this project
    happened, and a pod that STILL EXISTS but is not billing may hold a
    recoverable workdir -- which `not state.billing` alone cannot tell you.
    """
    acted = False
    ticks = 0
    #: COERCED, because a `str` here raised `AttributeError: 'str' object has
    #: no attribute 'is_file'` -- and the one place this runs is the emergency
    #: closeout, where an exception costs money rather than time. The
    #: production caller passes a `Path`, so this never fired; a journal path
    #: that reaches a session as a string from a config or a record would have
    #: turned "classify why the pod stopped" into "lose the closeout", which is
    #: the failure this whole function exists to stop making.
    journal = Path(watchdog_journal) if watchdog_journal is not None else None
    if journal is not None and journal.is_file():
        for line in journal.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("event") == "poll":
                ticks += 1
                if row.get("action") not in (None, "", "none"):
                    acted = True
            if row.get("event") == "watchdog_end" and row.get("reason") in (
                    "terminated", "over_hard_limit"):
                acted = True
    over = elapsed_minutes >= hard_terminate_minutes
    if acted or over:
        cause = STOP_BY_WATCHDOG
    elif state.exists:
        cause = STOP_STOPPED_NOT_GONE
    elif journal is None or not journal.is_file():
        cause = STOP_UNKNOWN
    else:
        cause = STOP_BY_PROVIDER
    return {
        "cause": cause,
        "pod_exists": bool(state.exists),
        "desired_status": state.desired_status,
        "watchdog_took_an_action": acted,
        "watchdog_ticks": ticks,
        "elapsed_minutes": round(elapsed_minutes, 2),
        "hard_terminate_minutes": round(hard_terminate_minutes, 2),
        "over_hard_limit": bool(over),
        "_rule": (
            "a pod that stops billing short of its own hard threshold, with a "
            "watchdog journal showing no action, was NOT stopped by this "
            "project. Causes outside it include an exhausted provider account "
            "balance, a host failure and an operator action."),
    }


#: How long a billing pod's driver may go unanswered before the session ends.
#: `probe` reads UNKNOWN when nothing answers -- an ssh outage included -- and its
#: contract is that on a pod still billing that is a reason to keep looking. The
#: loop ended on the first one: dose_d2_20261019_135821 lost a running search to
#: about 30 s of ssh failure while the provider reported the pod RUNNING. A crash
#: still ends the session at once, because a dead driver reads EXITED:n.
UNANSWERED_DRIVER_GRACE_S = 900.0


def driver_terminal(live: str, unanswered_since: float | None, now: float,
                    grace_s: float = UNANSWERED_DRIVER_GRACE_S
                    ) -> tuple[str | None, float | None]:
    """(terminal or None, when the current unanswered streak began)."""
    if live == "ALIVE":
        return None, None
    if live != "UNKNOWN":
        return f"DRIVER_{live}", unanswered_since
    since = now if unanswered_since is None else unanswered_since
    return (f"DRIVER_{live}" if now - since >= grace_s else None), since


def marker_terminal(status_line: str, markers) -> str | None:
    """The terminal a status line carries: the success marker, the first
    failure marker it names, or None."""
    if f"MARKER:{markers.success}" in status_line:
        return markers.success
    hit = [m for m in markers.failure if f"MARKER:{m}" in status_line]
    return hit[0] if hit else None


class SessionRunner:
    """Runs one `SessionSpec`. Not a base class; there is nothing to override."""

    #: Which acquisition draw is in flight. A CLASS attribute, so `create()`
    #: can name it however the instance was built: `run()` assigns the real
    #: draw, and a caller that drives `create()` directly -- the ownership
    #: tests do, and so does any future entry point that acquires one resource
    #: without the draw loop -- gets draw 1 rather than an AttributeError
    #: raised while a provider call is in flight.
    draw = 1

    def __init__(self, spec: SessionSpec, args, repo_root: Path):
        self.spec = spec.validate()
        self.a = args
        self.repo_root = Path(repo_root)

        # The argument contract, checked before anything is priced. A paid
        # session has died because the machinery read three attributes its
        # parser had never defined, and nothing looked until a pod existed.
        missing = missing_arguments(args)
        if missing:
            raise AuthorizationError(
                f"{spec.session_id}: the argument namespace is missing "
                f"{missing}, which this runner reads. A session that cannot "
                "supply the runner's arguments must not create a pod.")

        self.scr = Path(args.scr)
        self.scr.mkdir(parents=True, exist_ok=True)
        self.auth = spec.authorization_loader(self.repo_root / spec.authorization_path)
        self.auth.require_plan(spec.plan_hash)
        # Before a pod can exist: the harness on disk must be the one this
        # authorization was granted against. An edited launcher, driver, setup
        # script or watchdog is an unrehearsed harness, and a paid run that
        # produces permanent artifacts must not be executed by one.
        self.harness = self.auth.require_harness(self.repo_root)
        self.key = os.environ.get("RUNPOD_API_KEY") or read_api_key(args.runpod_config)
        self.provider = RunPodProvider(self.key)
        #: The first candidate that exists, from the list the SESSION supplied.
        #: This used to call `shutil.which("runpodctl")` and then read a config
        #: file under `configs/` -- so reusable infrastructure knew one
        #: provider's binary name and this repository's directory layout.
        #: The image layout this SESSION declares. Read once, used by every
        #: remote command below -- setup, driver launch, working directories,
        #: PYTHONPATH, relay and artifact paths, collection and cleanup.
        self.ws = self.spec.commands.workspace_root
        self.repo = self.spec.commands.checkout_root
        self.cli = _first_existing(self.spec.commands.provider_cli_candidates)
        if not self.cli or not Path(self.cli).is_file():
            raise SystemExit(
                "no provider CLI found among the candidates this session "
                f"declared: {list(self.spec.commands.provider_cli_candidates)}")

        #: what the resolved binary actually is (P4), and whether it takes the
        #: provider-side deadline flag at all
        self.cli_facts = provider_cli_facts(self.cli)
        self.ev: dict = {
            "schema": spec.schema,
            "provider_cli": self.cli_facts,
            "session_id": spec.session_id,
            # The RESOLVED CLI, not just the candidates: which binary actually
            # existed on the launching machine is part of what a reader needs to
            # reproduce this, and it is knowable only here.
            "session_spec": spec.as_dict(selected_provider_cli=self.cli),
            "timeline": [], "stages": {},
            "authorization": self.auth.as_dict(),
            "session_plan_hash": spec.plan_hash,
            "harness_source_digest": self.harness["digest"],
            "harness_source_files": [f["path"] for f in self.harness["files"]],
        }
        self.ev.update(dict(spec.evidence_fields))
        self.pod_id = ""
        self.draw = 1
        self.start_epoch = 0.0
        #: The provider resource the detached watchdog already owns, so a second
        #: call cannot start a second backstop against the same pod.
        self._watchdog_for = ""
        self._watchdog_pid = 0
        self.price = None
        self.plan = None
        self.endpoint = ("", "")
        self.image_digest = ""

    # -- helpers ----------------------------------------------------------
    def say(self, msg: str) -> None:
        line = f"[{datetime.now(timezone.utc):%H:%M:%S}] {msg}"
        print(line, flush=True)
        with open(self.scr / "launch.log", "a") as f:
            f.write(line + "\n")
        self.ev["timeline"].append(
            {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "elapsed_min": round(self.elapsed(), 2), "msg": msg})

    def elapsed(self) -> float:
        return (time.time() - self.start_epoch) / 60 if self.start_epoch else 0.0

    def usd(self) -> float:
        return self.elapsed() / 60 * (self.price or self.a.max_price)

    def save(self) -> None:
        """Write the session record. THE DIRECTORY IS CREATED, not assumed.

        `save()` is the only thing that puts the session record on the dev box,
        and it is called on every path: immediately after `create()` registers a
        pod id, after each draw, at the dry-run stop, from `teardown_now`, and
        from `run_session`'s closeout. A missing parent directory therefore does
        not fail where it is configured -- it raises a `FileNotFoundError` out
        of the first `save()` after a pod starts billing, which is the one
        moment the record matters most.

        It held only because every launcher so far passed an `--out` whose
        parent happened to exist. A session that files its record in its own run
        directory -- `runs/<run_id>/runtime/session.json`, which is where the
        shared run layout puts it -- has no such directory until something
        creates it, and nothing did.
        """
        out = self.repo_root / self.a.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.ev, indent=2, default=str) + "\n")

    def context(self, **over) -> SessionContext:
        """What a spec callable may see. Never the runner itself."""
        host, port = self.endpoint
        ctx = SessionContext(
            scr=self.scr, args=self.a, auth=self.auth, evidence=self.ev,
            say=self.say, host=host,
            target=SSHTarget(host, port) if host else None,
            scp=(("scp", "-P", port, "-o", "StrictHostKeyChecking=no",
                  "-o", "UserKnownHostsFile=/dev/null") if host else ()),
            plan=self.plan, price=self.price, image_digest=self.image_digest,
            elapsed_minutes=self.elapsed(), spent_usd=self.usd())
        for k, v in over.items():
            setattr(ctx, k, v)
        return ctx

    # -- 1. plan and price -------------------------------------------------
    def make_plan(self) -> bool:
        try:
            self.plan = self.spec.budget.plan(
                price_per_hour=self.a.max_price,
                authorized_usd=self.auth.hard_cap_usd)
        except Exception as exc:                                  # noqa: BLE001
            self.say(f"ABORT: {type(exc).__name__}: {exc}")
            return False
        self.ev["budget_plan"] = self.plan.as_dict()
        ok, why = poll_lifetime(self.a, self.plan.hard_terminate_minutes)
        self.ev["poll_lifetime"] = {"ok": ok, "message": why,
                                    "poll_limit_min": getattr(self.a, "poll_limit_min", None)}
        if not ok:
            self.say(f"ABORT at $0: {why}")
            return False
        self.say(why)
        try:
            self.auth.require_within_cap(self.plan.hard_terminate_usd,
                                         what="planned hard threshold")
            if hasattr(self.auth, "require_within_launch_limit"):
                self.auth.require_within_launch_limit(
                    self.plan.hard_terminate_usd, what="planned hard threshold")
        except AuthorizationError as exc:
            self.say(f"ABORT: {exc}")
            return False
        self.say(f"budget: expected {self.plan.expected_minutes:.0f} min "
                 f"${self.plan.expected_usd:.2f} · soft "
                 f"${self.plan.soft_stop_usd:.2f} · hard "
                 f"${self.plan.hard_terminate_usd:.2f} "
                 f"(authorized ${self.auth.hard_cap_usd:.2f})")
        return self.check_gpu_offered()

    def gpu_count(self) -> int:
        """GPUs on the one pod (``--gpu-count``, default 1). Several are still ONE provider resource."""
        n = int(getattr(self.a, "gpu_count", 1) or 1)
        if n < 1:
            raise SessionSpecError(f"--gpu-count {n}: a pod has at least one GPU")
        return n

    def check_gpu_offered(self) -> bool:
        """Is the GPU offered at or below the priced rate?

        Entirely at `$0`: this runs before `create()`, so every outcome here is
        free and **no outcome may create a pod**. A transient control-plane
        failure used to propagate out of `_gql` and through the launcher; it now
        retries on the launcher's existing pod-acquisition budget
        (`--create-attempts` × `--create-retry-seconds`, the knobs that already
        govern "keep trying to get a pod") and then aborts cleanly.

        Aborting is safe precisely because nothing is billing yet. The one thing
        that must not happen is proceeding to `create()` on an unpriced GPU.
        """
        obs = None
        n = self.gpu_count()
        for attempt in range(1, self.a.create_attempts + 1):
            obs = self.provider.observe(
                'query { gpuTypes(input:{id:"%s"}) { id securePrice '
                'lowestPrice(input:{gpuCount:%d}) { stockStatus } } }' % (self.a.gpu, n))
            if obs.ok:
                break
            self.ev.setdefault("control_plane_retries", []).append(
                {"where": "check_gpu_offered", "attempt": attempt,
                 "error": obs.error, "billing": False})
            self.say(f"  price query failed ({obs.error}) — attempt "
                     f"{attempt}/{self.a.create_attempts}, still at $0")
            if attempt < self.a.create_attempts:
                time.sleep(self.a.create_retry_seconds)
        if obs is None or not obs.ok:
            # Unknown, not "not offered". Either way no pod exists and none is
            # created; the launcher stops here rather than guessing a price.
            self.say(f"ABORT: cannot price {self.a.gpu} — the control plane did "
                     f"not answer ({obs.error if obs else 'no attempt'}). "
                     "No pod was created.")
            return False
        rows = (obs.data or {}).get("gpuTypes") or []
        if not rows:
            self.say(f"ABORT: {self.a.gpu} not offered")
            return False
        #: the POD's price: --max-price and every cost bound are per pod, all its GPUs together
        per_gpu = rows[0].get("securePrice")
        self.price = None if per_gpu is None else per_gpu * n
        self.ev["quoted_price_per_hour"] = self.price
        self.ev["gpu_count"] = n
        self.ev["stock_status"] = (rows[0].get("lowestPrice") or {}).get("stockStatus")
        self.say(f"{self.a.gpu} ${self.price}/h, stock {self.ev['stock_status']}")
        if self.price is None or self.price > self.a.max_price:
            self.say(f"ABORT: ${self.price}/h above the priced ${self.a.max_price}/h")
            return False
        return True

    def check_account_funds(self) -> bool:
        """Can the PROVIDER ACCOUNT fund this session to its authorized bound?

        THE GATE THAT WAS MISSING. A formal session passed every internal gate
        -- identity, contract, staged inputs, readiness, commit lineage, bundle
        -- and was stopped by its provider part-way through its authorized
        bound because the ACCOUNT had run out of money. The spend was real and
        bought no endpoint. Every gate in this project asked whether the
        experiment was PERMITTED to spend; none asked whether the provider would
        still be paid.

        Entirely at `$0`, before `create()`, like `check_gpu_offered`.

        The requirement comes from the SPEC, not from here: a per-campaign
        dollar figure in reusable core would be the same defect as a hardcoded
        experiment id. A session that declares no requirement is not gated, so
        every existing launcher keeps behaving exactly as before.
        """
        #: `getattr` for the same reason `run()` reads `dry_run` that way: not
        #: every caller builds a full `SessionSpec`. A real one always carries a
        #: `BudgetSpec` -- it is a required field of a frozen dataclass, and the
        #: field below has a default -- so the tolerance only ever applies to a
        #: hand-built double, and the alternative is a gate that breaks every
        #: test that drives `run()` with one.
        budget = getattr(self.spec, "budget", None)
        required = getattr(budget, "account_balance_required_usd", None)
        if required is None:
            return True
        need = float(required(self.plan) if callable(required) else required)
        balance = self.provider.account_balance()
        ok, why = balance.covers(need)
        self.ev["account_balance"] = {
            **balance.as_dict(), "required_usd": round(need, 4),
            "ok": bool(ok), "why": why,
            "_rule": ("the provider account and this repository's allowances are "
                      "different things and both must be sufficient; this is the "
                      "provider half"),
        }
        self.say(("account funds OK: " if ok else "ABORT: ") + why)
        return bool(ok)

    def check_account_resources(self) -> bool:
        """Does the provider ACCOUNT hold anything this session's records do
        not account for?

        Every allowance in this project is computed from records, so a pod or
        network volume no record names bills at `$0/h` in every book while the
        provider charges for it. On 2026-10-21 the project total itself was
        found reading `$108` short because 28 closed runs were missing from the
        run index; a resource missing from the records entirely is the same
        failure with no closeout to find it later. So before anything is
        created, the account's live resources must be exactly the ones the
        session declared (`BudgetSpec.accounted_provider_resources`); anything
        else, or a listing that cannot be read, refuses at $0.

        ON BY DEFAULT, unlike the funds gate: the empty default declares that
        nothing else should exist. The check itself is
        `provider.reconcile_account`, shared with the pod scripts that create
        outside this runner.
        """
        declared = getattr(getattr(self.spec, "budget", None),
                           "accounted_provider_resources", ())
        #: `getattr` as in `check_account_funds`: a hand-built runner may carry
        #: no provider at all, and then there is nothing to list.
        rec = reconcile_account(getattr(self, "provider", None),
                                declared() if callable(declared) else declared)
        self.ev["account_resources"] = rec
        ok, why = rec["ok"], rec["why"]
        self.say(("account resources OK: " if ok else "ABORT: ") + why)
        return bool(ok)

    # -- 2. precheck: everything this session reads, checked at $0 ---------
    def run_prechecks(self) -> bool:
        """The session's own gates, then the manifest's declared inputs.

        Every input a session reads is declared, so this is one loop rather than
        an overridden method per session — which is what stopped the continuation
        discovering an unstaged control after setup had been paid for.
        """
        ctx = self.context()
        for check in self.spec.precheck:
            ok, message = check(ctx)
            self.ev.setdefault("prechecks", []).append(
                {"check": getattr(check, "__name__", str(check)),
                 "ok": bool(ok), "message": message})
            if not ok:
                self.say(f"ABORT at $0: {message}")
                self.save()
                return False
            if message:
                self.say(message)

        # Grouped BY REPOSITORY, because a session may declare inputs in more
        # than one. Checking every path against a single repo would report the
        # transport leaves as missing, or — worse, if the ids were ever swapped —
        # report a path as present because some *other* repo happens to hold it.
        by_repo: dict[str, list[str]] = {}
        for r in self.spec.setup.relay_inputs:
            by_repo.setdefault(r.repo, []).append(r.path)
        need = [r.path for r in self.spec.setup.relay_inputs]
        missing: list[str] = []
        listed: dict[str, int] = {}
        for repo, paths in sorted(by_repo.items()):
            try:
                from huggingface_hub import HfApi              # noqa: PLC0415
                present = set(HfApi().list_repo_files(repo, repo_type="model"))
            except Exception as exc:                           # noqa: BLE001
                self.say(f"ABORT: cannot list {repo}: {exc!r}"[:200])
                return False
            listed[repo] = len(present)
            missing += [f"{repo}:{f}" for f in paths if f not in present]
        local = [a.repo_path for a in self.spec.setup.local_assets]
        local_missing = [p for p in local if not (self.repo_root / p).exists()]
        self.ev["precheck"] = {"relay_needed": need, "relay_missing": missing,
                               "relay_repos": {r: len(p) for r, p in by_repo.items()},
                               "relay_repo_files_listed": listed,
                               "local_assets": local,
                               "local_missing": local_missing}
        if missing or local_missing:
            self.say(f"ABORT at $0: relay missing {missing}, "
                     f"local missing {local_missing}")
            self.save()
            return False
        repos = ", ".join(f"{len(p)} from {r}" for r, p in sorted(by_repo.items()))
        self.say(f"precheck OK: {len(need)} relay inputs ({repos}), "
                 f"{len(local)} local assets")
        return True

    # -- 3. create ---------------------------------------------------------
    def placement(self, attempt: int = 1) -> tuple[str, ...]:
        """Provider flags constraining WHERE a pod is drawn, or nothing.

        OPTIONAL BY CONSTRUCTION, read with `getattr` like `attached_volume`:
        a launcher that declares no `--country-code` produces exactly the
        command it produced before. A session whose host admission requires
        one exact image identity (image AND host driver) may ask the provider
        to draw where such hosts are, instead of paying a startup per refused
        host elsewhere. It narrows the draw only: admission still decides what
        is accepted, so a wrong constraint costs capacity, never identity.

        The datacenter is a separate constraint from the GPU model. Without an
        attached volume, `--data-center-ids` is the set of datacenters the
        session may be drawn in: ``A,B`` lets the provider choose among both in
        one create, and ``A,B;C`` ROTATES the groups across create attempts
        (attempt 1 asks A or B, attempt 2 C, attempt 3 A or B again). With a
        volume, the volume's datacenter is the only one (`attached_volume`).
        """
        country = str(getattr(self.a, "country_code", "") or "").strip()
        flags = ("--country-code", country) if country else ()
        if str(getattr(self.a, "network_volume_id", "") or "").strip():
            return flags
        groups = data_center_groups(getattr(self.a, "data_center_ids", ""))
        if groups:
            flags += ("--data-center-ids", groups[(attempt - 1) % len(groups)])
        return flags

    def attached_volume(self) -> tuple[str, ...]:
        """Provider flags for a pre-existing network volume, or nothing.

        A session may bring bytes that were put in place while nothing
        expensive was billing — a campaign's completed probes, a large frozen
        asset — by attaching a volume the provider already holds instead of
        transferring them onto the pod's own disk on the meter.

        OPTIONAL BY CONSTRUCTION. A launcher that defines no
        `--network-volume-id` attaches nothing and produces exactly the command
        line it produced before, which is why this is read with `getattr`:
        "this session attaches no volume" is the status quo for every existing
        launcher and must not become a required declaration for all of them.

        The mount path is REQUIRED once a volume is named, and deliberately has
        no default here. Providers default it to the same directory a session
        typically checks out into, which for this project is
        `ExecutionCommands.workspace_root` — silently mounting a shared volume
        over that would put a session's working tree on network storage and let
        two sessions share it. A launcher that wants a volume says where it
        goes, and the refusal below names the workspace this deployment
        actually declares rather than a path guessed here.

        `--volume-in-gb` is omitted when a volume is attached: the pod's own
        ephemeral volume and an attached network volume are alternatives, and
        asking for both invites the provider to arbitrate between them.
        """
        volume = str(getattr(self.a, "network_volume_id", "") or "").strip()
        if not volume:
            return ("--volume-in-gb", "0")
        mount = str(getattr(self.a, "volume_mount_path", "") or "").strip()
        if not mount:
            raise SessionSpecError(
                "a network volume was named but no --volume-mount-path. The "
                f"provider would default it to this session's workspace root "
                f"({self.ws}), and mounting shared storage over a checkout is "
                "not a thing to discover from a running pod.")
        #: A volume exists in ONE datacenter and a pod can only attach it from
        #: there, so the draw must be constrained to that datacenter or the
        #: create silently succeeds somewhere the volume is not.
        centre = str(getattr(self.a, "data_center_ids", "") or "").strip()
        return ("--network-volume-id", volume,
                "--volume-mount-path", mount,
                *(("--data-center-ids", centre) if centre else ()))

    def pod_name(self, request: str = "") -> str:
        """``aadistill-<session id>``, and per create request a unique suffix:
        the identity reconciliation matches, so a pod one request made is never
        taken for another's."""
        return f"aadistill-{self.spec.session_id}" + (f"-{request}" if request else "")

    def session_pods(self, res) -> list[dict]:
        """The live pods on the account that one of THIS session's create
        requests made, by their unique names."""
        names = set(getattr(self, "_requests", {}))
        return [p for p in res.pods if p.get("name") in names
                and str(p.get("desiredStatus") or "").upper() not in GONE_STATUSES]

    def reconcile_create(self, window_seconds: float | None = None) -> tuple[bool, list[dict]]:
        """Does a pod of this session's requests exist although no create named it?

        ``(known, pods)``. A timeout, a transport error, ``create_uncertain`` or
        an unparseable answer is not evidence that nothing was created, and
        neither is ONE empty listing: a pod can appear after its create
        returned. The account is read every 20 s for ``window_seconds``
        (``--reconcile-window-seconds``, default 180); any pod named by one of
        this session's requests ends it at once. Nothing is known unless at
        least two listings were read and every one was empty, the last one
        included (unreadable listings in between settle nothing) -- until
        then no other create is made.
        """
        lister = getattr(getattr(self, "provider", None), "account_resources", None)
        if lister is None:
            return False, []
        window = float(window_seconds if window_seconds is not None
                       else getattr(self.a, "reconcile_window_seconds", 180.0) or 180.0)
        t0, empty, last_known = time.time(), 0, False
        while True:
            res = lister()
            last_known = bool(res.known)
            if res.known:
                mine = self.session_pods(res)
                if mine:
                    return True, mine
                empty += 1
            if time.time() - t0 >= window and (empty >= 2 or window == 0):
                return (last_known and (empty >= 2 or window == 0)), []
            if time.time() - t0 >= 3 * max(window, 60.0):
                return False, []
            time.sleep(20)

    def own(self, pid: str, *, request: dict, returned=None) -> None:
        """Register one provider resource of this session: its id, price,
        start, the provider's own record and its independent watchdog, SAVED
        before anything can reject it. The start is the provider's verifiable
        ``createdAt`` when it reads one inside the request's window, else the
        request's own start (the earlier, so cost, deadline and watchdog never
        count from a later instant than the bill)."""
        rec = None
        getter = getattr(getattr(self, "provider", None), "pod_record", None)
        if getter is not None:
            try:
                rec = getter(pid)
            except Exception:                                      # noqa: BLE001
                rec = None
        try:
            price = returned if returned is not None else (rec or {}).get("costPerHr", (rec or {}).get("cost"))
            if price is not None:
                self.price = float(price)
        except (TypeError, ValueError):
            pass
        created = None
        if rec and rec.get("createdAt"):
            try:
                created = datetime.fromisoformat(str(rec["createdAt"]).replace("Z", "+00:00")).timestamp()
            except ValueError:
                created = None
        start = created if created is not None and request["epoch"] - 300 <= created <= time.time() + 60 \
            else request["epoch"]
        if not self.start_epoch:
            self.start_epoch = start
            (self.scr / "pod_start_epoch").write_text(str(self.start_epoch))
        self.pod_id = pid
        (self.scr / "pod_id").write_text(pid)
        self.ev["pod_id"] = pid
        self.ev["actual_price_per_hour"] = self.price
        self.ev["pod_record"] = {k: (rec or {}).get(k) for k in
                                 ("dataCenterId", "createdAt", "costPerHr", "cost", "machineId", "name")} \
            if rec else {"read": False}
        self.ev["start"] = {"basis": "provider createdAt" if start == created else "request start",
                            "request_utc": datetime.fromtimestamp(request["epoch"], timezone.utc).isoformat(timespec="seconds"),
                            "provider_created_utc": (rec or {}).get("createdAt"), "start_epoch": self.start_epoch}
        self.ev["provider_resource_created"] = True
        self.ev["one_use_grant_consumed"] = True
        #: The independent backstop starts HERE, not after `create()`
        #: returns success. A pod rejected on its returned price is
        #: still a billing pod, and the watchdog is the only thing that
        #: survives this process dying mid-teardown.
        self.launch_watchdog()
        self.save()

    def release_extra(self, pod: dict) -> bool:
        """A further live pod of this session's requests (a create that named no
        id, then a second create): registered with its request, released with
        the provider's confirmation and billed from its request start. False
        when its release cannot be confirmed."""
        req = getattr(self, "_requests", {}).get(pod.get("name"), {})
        start = req.get("epoch", time.time())
        released = self.release_and_confirm(str(pod["id"]), "a further resource of this session's requests")
        price = float(pod.get("costPerHr") or self.price or self.a.max_price)
        minutes = (time.time() - start) / 60
        entry = {"pod_id": pod["id"], "name": pod.get("name"), "request": req.get("request"),
                 "request_utc": datetime.fromtimestamp(start, timezone.utc).isoformat(timespec="seconds"),
                 "price_per_hour": price, "minutes": round(minutes, 2), "usd": round(minutes / 60 * price, 4),
                 **released}
        self.ev.setdefault("extra_resources", []).append(entry)
        self.save()
        return bool(released["confirmed_not_billing"])

    def create(self) -> bool:
        """One provider resource, or none, inside the acquisition window.

        Three budgets, kept apart:

        * the ACQUISITION window, at $0: ``create_attempts`` creates,
          ``create_retry_seconds`` apart, waiting for capacity;
        * the BILLED run window: from this session's first resource
          (`own`: the provider's ``createdAt``, else the request's start) to
          the plan's hard deadline. The provider's ``--terminate-after`` (only
          for a CLI that takes it) is computed at EACH create from it, so
          queueing never comes off a late pod's run;
        * the cost cap, which neither window extends: the plan and the
          independent watchdog bound it from the moment a resource exists.

        Each request carries a unique name (`pod_name`) and its start time.
        An id is a resource. The provider's capacity refusal
        (`CAPACITY_REFUSAL`) is retried on the window, on the next datacenter
        group when the launcher declared several (`placement`). Anything else
        -- a timeout, a transport error, ``create_uncertain``, an answer with no
        id -- is settled by reading the account over a window
        (`reconcile_create`): a pod of this session's requests is owned; an
        unreadable account, or one never read empty twice, stops everything;
        the same non-capacity refusal twice in a row stops it as deterministic.
        Before each further create, and after a pod is owned, the account is
        read again: a pod an earlier request made late is owned (no second
        create), and every further one is released with confirmation and
        billed (`release_extra`).
        """
        if not hasattr(self, "ev"):          #: a hand-built runner; `__init__` always sets it
            self.ev = {}
        self.__dict__.setdefault("_requests", {})
        self.__dict__.setdefault("start_epoch", 0.0)
        acq = self.ev.setdefault("acquisition", {
            "create_attempts": self.a.create_attempts,
            "create_retry_seconds": self.a.create_retry_seconds,
            "attempts": []})
        last_refusal = None
        uncertain = False
        for attempt in range(1, self.a.create_attempts + 1):
            if uncertain:
                known, late = self.reconcile_create(window_seconds=0)
                if not known:
                    self.ev["provider_state_unknown"] = True
                    self.say("ABORT: the account cannot be read before a further create; "
                             "an earlier request's outcome is unknown")
                    return False
                if late:
                    return self._take(late, None, None, acq, attempt, [], "adopted late")
            request = f"d{self.draw}a{attempt}{uuid.uuid4().hex[:6]}"
            name = self.pod_name(request)
            t_req = time.time()
            self._requests[name] = {"request": request, "epoch": t_req, "draw": self.draw, "attempt": attempt}
            deadline = (datetime.fromtimestamp(self.start_epoch or t_req, timezone.utc)
                        + timedelta(minutes=self.plan.hard_terminate_minutes))
            where = self.placement(attempt)
            try:
                raw = subprocess.run(
                    [self.cli, "pod", "create", "--image", self.a.image,
                     "--gpu-id", self.a.gpu, "--gpu-count", str(self.gpu_count()),
                     "--container-disk-in-gb", str(self.a.disk_gb),
                     *self.attached_volume(),
                     *where,
                     *(("--min-cuda-version", self.spec.commands.min_cuda_version)
                       if self.spec.commands.min_cuda_version else ()),
                     "--ports", "22/tcp",
                     "--name", name,
                     *(("--terminate-after", deadline.strftime("%Y-%m-%dT%H:%M:%SZ"))
                       if getattr(self, "cli_facts", {}).get("pod_create_terminate_after", True) else ())],
                    capture_output=True, text=True, timeout=300)
                stdout, text = raw.stdout or "", (raw.stdout or "") + (raw.stderr or "")
            except (subprocess.TimeoutExpired, OSError) as exc:
                stdout, text = "", f"{type(exc).__name__}: {exc}"
            #: Named by DRAW and attempt. `attempt` restarts at 1 inside every
            #: draw, so a second draw's first create overwrote the first
            #: draw's raw provider response -- the only record of what the
            #: provider actually said, including the refusal text when no pod
            #: id came back at all.
            (self.scr / f"create_raw_d{self.draw}_a{attempt}.txt").write_text(text)
            pid, returned = answer_pod(stdout, text)
            outcome = ("created" if pid else
                       "capacity" if CAPACITY_REFUSAL.search(text) else "unknown")
            entry = {"draw": self.draw, "attempt": attempt, "request": request, "placement": list(where),
                     "request_utc": datetime.fromtimestamp(t_req, timezone.utc).isoformat(timespec="seconds"),
                     "terminate_after_utc": deadline.strftime("%Y-%m-%dT%H:%M:%SZ")}
            found: list[dict] = []
            if outcome == "unknown":
                uncertain = True
                known, found = self.reconcile_create()
                if not known:
                    acq["attempts"].append({**entry, "outcome": "unknown"})
                    self.ev["provider_state_unknown"] = True
                    self.say("ABORT: the create's answer named no pod and the account "
                             "was not read empty twice across the reconcile window; nothing "
                             f"else is created until it is reconciled — {text.strip()[:200]}")
                    return False
                outcome = "adopted" if found else "refused"
            if pid or found:
                return self._take(found, pid, returned, acq, attempt, [entry], outcome)
            acq["attempts"].append({**entry, "outcome": outcome})
            self.say(f"attempt {attempt} ({' '.join(where) or 'any datacenter'}): "
                     f"{outcome} — {text.strip()[:200]}")
            if outcome == "refused":
                refusal = re.sub(r"\s+", " ", text.strip())[:300]
                if refusal == last_refusal:
                    self.say("ABORT: the same non-capacity refusal twice, with no pod on the "
                             "account: deterministic, not retried unchanged")
                    return False
                last_refusal = refusal
            if attempt < self.a.create_attempts:
                time.sleep(self.a.create_retry_seconds)
        self.say("ABORT: could not create a pod")
        return False

    def _take(self, found: list[dict], pid: str, returned, acq: dict, attempt: int,
              entries: list[dict], outcome: str) -> bool:
        """Own one resource -- the returned id, else the earliest request's pod
        found -- and release every further pod of this session's requests,
        each with confirmation. False (and torn down) when a release cannot be
        confirmed or the resource is above the price."""
        reqs = self._requests
        if not pid:
            found = sorted(found, key=lambda p: reqs.get(p.get("name"), {}).get("epoch", 0.0))
            pid, returned = str(found[0]["id"]), found[0].get("costPerHr")
        name = next((p.get("name") for p in found if str(p.get("id")) == pid), None)
        request = reqs.get(name) or max(reqs.values(), key=lambda r: r["epoch"])
        for e in entries:
            acq["attempts"].append({**e, "outcome": outcome, "pod_id": pid})
        if not entries:
            acq["attempts"].append({"draw": self.draw, "attempt": attempt, "outcome": outcome, "pod_id": pid})
        #: THE PROVIDER BOUNDARY IS THE ID, NOT THE PRICE CHECK. A non-empty id
        #: means a resource EXISTS and is billing, so registration comes first,
        #: unconditionally, and is SAVED before anything can reject it.
        self.own(pid, request=request, returned=returned)
        deadline = (datetime.fromtimestamp(self.start_epoch, timezone.utc)
                    + timedelta(minutes=self.plan.hard_terminate_minutes))
        #: the billed window's end, from the first resource: the watchdog's
        #: deadline; `terminate_after_utc` only when the CLI passed it on
        self.ev["billed_window_deadline_utc"] = deadline.strftime("%Y-%m-%dT%H:%M:%SZ")
        self.ev["terminate_after_utc"] = (
            deadline.strftime("%Y-%m-%dT%H:%M:%SZ")
            if getattr(self, "cli_facts", {}).get("pod_create_terminate_after", True) else None)
        #: every further pod of this session's requests (one listed beside the
        #: owned one, or one an uncertain request made late) is released
        others = [p for p in found if str(p.get("id")) != pid]
        lister = getattr(getattr(self, "provider", None), "account_resources", None)
        if lister is not None and len(reqs) > 1:
            res = lister()
            if res.known:
                others += [p for p in self.session_pods(res)
                           if str(p.get("id")) != pid and p.get("id") not in {o.get("id") for o in others}]
            else:
                self.ev["provider_state_unknown"] = True
        for extra in others:
            if not self.release_extra(extra):
                self.ev["provider_state_unknown"] = True
                self.say(f"ABORT: a further resource {extra.get('id')} of this session's requests "
                         "could not be confirmed released; tearing down the owned one")
                self.teardown_now("a further resource could not be confirmed released")
                return False
        if self.price > self.a.max_price:
            #: A POST-PROVIDER abort. Not a price refusal — the refusal
            #: that costs nothing happens in `check_gpu_offered`, before
            #: `create` is called at all. Here the money has started.
            self.say(f"ABORT: provisioned at ${self.price}/h, above the "
                     f"${self.a.max_price}/h ceiling — a provider "
                     f"resource EXISTS ({pid}) and the one-use grant is "
                     "CONSUMED. Tearing down with confirmation.")
            self.ev["post_provider_abort"] = {
                "reason": "returned costPerHr above max_price",
                "returned_price_per_hour": self.price,
                "max_price_per_hour": self.a.max_price,
                "provider_resource_created": True,
                "one_use_grant_consumed": True,
                "is_zero_dollar_pre_provider_refusal": False,
                "setup_started": False,
                "driver_started": False,
                "retried": False,
                "replaced": False,
                "note": ("the pod id is retained after termination: an "
                         "abort that deletes its own evidence cannot be "
                         "ledgered, and this one has a real cost."),
            }
            self.teardown_now(
                f"provisioned at ${self.price}/h above ${self.a.max_price}/h")
            return False
        self.say(f"{'created' if outcome == 'created' else 'found (no create named it)'} "
                 f"{pid} at ${self.price}/h in {self.ev.get('pod_record', {}).get('dataCenterId') or 'an unread datacenter'}")
        return True

    def launch_watchdog(self) -> Path:
        """Independent of the driver and of this runner, by construction.

        IDEMPOTENT per provider resource. `create()` starts the backstop the
        moment a pod id exists, because that is when billing starts; `run()`
        used to start it afterwards. Two call sites for one resource would mean
        two detached processes racing to terminate the same pod, so the second
        call returns the journal it already owns. A genuine redraw gets a new
        pod id and therefore a new watchdog.

        **Each resource writes its own path from the first tick.** Both names
        were fixed and the previous one was RENAMED aside when a new draw
        started, which does not isolate anything: `Journal.write` reopens by
        path on every event, so an old watchdog that had not yet exited
        recreated the shared path and wrote its final poll and `watchdog_end`
        into the NEW resource's journal -- while its own archive was left
        without an ending. Reproduced with two real processes on a real
        filesystem. Renaming a path a writer still holds is not isolation; a
        distinct path per pod is.
        """
        journal = self.scr / self._watchdog_journal_name(self.pod_id)
        if self._watchdog_for and self._watchdog_for == self.pod_id:
            return journal
        cmd = [sys.executable,
               str(self.repo_root / self.spec.commands.watchdog),
               "--pod-id", self.pod_id,
               "--session-start-epoch", str(self.start_epoch),
               "--price-per-hour", str(self.price),
               "--hard-minutes", str(self.plan.hard_terminate_minutes),
               "--authorized-usd", str(self.auth.hard_cap_usd),
               "--journal", str(journal), "--poll-seconds", "60"]
        out = open(self.scr / self._watchdog_journal_name(self.pod_id, "out"), "w")
        proc = subprocess.Popen(
            cmd, stdout=out, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, cwd=self.repo_root,
            env={**os.environ, "PYTHONPATH": str(self.repo_root / "src")},
            start_new_session=True)
        #: KEPT, so ownership can be VERIFIED rather than asserted. The blocked
        #: teardown path used to say "the watchdog remains the backstop" without
        #: checking; if the watchdog had died, that sentence was the only thing
        #: standing between a blocked gate and an unbounded bill.
        #:
        #: Read DEFENSIVELY. The pid is evidence about a backstop, not part of
        #: acquiring the resource, and this line runs immediately after a pod
        #: starts billing: a spawn object without a readable pid must degrade
        #: to "ownership cannot be established" -- which tears the pod down --
        #: and never raise here, because raising at this point abandons a
        #: billing resource in exactly the way this repair exists to prevent.
        self._watchdog_pid = int(getattr(proc, "pid", 0) or 0)
        self._watchdog_for = self.pod_id
        self.ev.setdefault("watchdog_journals", []).append(str(journal))
        self.ev["watchdog_owns_pod"] = self.pod_id
        self.say(f"watchdog detached — hard {self.plan.hard_terminate_minutes:.0f} min "
                 f"= ${self.plan.hard_terminate_usd:.2f}")
        return journal

    def wait_endpoint(self, deadline: float | None = None):
        """Poll for SSH until the startup deadline. **The pod is billing here.**

        A failed observation is **unknown state**, not evidence that the pod has
        no ports and certainly not that it is gone. Recovery-continuation
        attempt 1 died on the first such blip, 27 s into a billing pod, against
        a control plane measured at 25% transport failure — where surviving even
        five of these polls is ~24% likely.

        The deadline is the caller's when given, so one `startup_limit_min`
        bounds every startup observation rather than each getting a fresh copy
        of it.
        """
        if deadline is None:
            deadline = time.time() + self.a.startup_limit_min * 60
        i = 0
        transient = 0
        while time.time() < deadline:
            obs = self.provider.observe(
                'query { pod(input:{podId:"%s"}) { runtime { ports '
                '{ ip publicPort privatePort type } } } }' % self.pod_id)
            if not obs.ok:
                transient += 1
                self.ev.setdefault("control_plane_retries", []).append(
                    {"where": "wait_endpoint", "attempt": transient,
                     "error": obs.error, "billing": True})
                if transient in (1, 10) or transient % 30 == 0:
                    self.say(f"  control plane did not answer ({obs.error}) — "
                             f"{transient} so far, still waiting for SSH")
                time.sleep(10)
                continue
            rt = ((obs.data or {}).get("pod") or {}).get("runtime")
            for p in (rt or {}).get("ports") or []:
                if p.get("privatePort") == 22 and p.get("type") == "tcp":
                    self.say(f"TCP 22 at {p['ip']}:{p['publicPort']} after "
                             f"{self.elapsed():.1f} min")
                    return str(p["ip"]), str(p["publicPort"])
            i += 1
            if i % 6 == 0:
                self.say(f"  starting ({i * 10}s) — ${self.usd():.2f}")
            time.sleep(10)
        return None

    def read_image_digest(self, target: SSHTarget,
                          deadline: float | None = None) -> str:
        """The image the pod is really running, from the provider, not the arg.

        **The pod is billing here too**, which is why this needed the same
        tolerance as the endpoint poll: the blip that killed attempt 1 in
        `wait_endpoint` would otherwise have killed the next session one step
        later, after SSH was already up.

        It retries under the caller's startup deadline and then **fails closed**.
        It used to fall back to `self.a.image` — the argument — which is exactly
        the unverified identity this method's own docstring says it is not. An
        image the provider will not confirm is not an image identity, and the
        driver must not start against one.
        """
        if deadline is None:
            deadline = time.time() + self.a.startup_limit_min * 60
        obs = None
        attempt = 0
        while time.time() < deadline:
            obs = self.provider.observe(
                'query { pod(input:{podId:"%s"}) { imageName machine '
                '{ podHostId } } }' % self.pod_id)
            if obs.ok:
                break
            attempt += 1
            self.ev.setdefault("control_plane_retries", []).append(
                {"where": "read_image_digest", "attempt": attempt,
                 "error": obs.error, "billing": True})
            if attempt in (1, 10) or attempt % 30 == 0:
                self.say(f"  control plane did not answer for the image "
                         f"identity ({obs.error}) — {attempt} so far")
            time.sleep(10)
        if obs is None or not obs.ok:
            raise ImageIdentityUnavailable(
                f"the control plane never confirmed the image for {self.pod_id} "
                f"within the startup bound ({obs.error if obs else 'no attempt'})")
        pod = ((obs.data or {}).get("pod") or {})
        name = pod.get("imageName")
        if not name:
            raise ImageIdentityUnavailable(
                f"the provider reports no imageName for {self.pod_id}; the "
                "requested --image is what we asked for, not what is running, "
                "and cannot stand in for it")
        rc = target.run(
            "cat /etc/podinfo/image_digest 2>/dev/null || "
            "nvidia-smi --query-gpu=driver_version --format=csv,noheader", timeout=60)
        extra = (rc.stdout or "").strip().splitlines()[:1]
        digest = f"{name}@{extra[0]}" if extra else name
        self.ev["image_identity"] = {"image_name": name, "observed": extra,
                                     "digest": digest}
        return digest

    # -- 4. setup ----------------------------------------------------------
    def setup_on_draw(self, draw: int) -> str:
        # ONE startup bound for every control-plane observation this draw makes.
        # `wait_endpoint` and `read_image_digest` both poll a billing pod, and
        # giving each its own fresh `startup_limit_min` would silently double
        # the window the operator configured.
        startup_deadline = time.time() + self.a.startup_limit_min * 60
        ep = self.wait_endpoint(startup_deadline)
        if not ep:
            return "no_endpoint"
        host, port = ep
        self.endpoint = (host, port)
        target = SSHTarget(host, port)
        for _ in range(30):
            if target.run("true", timeout=30).returncode == 0:
                break
            time.sleep(10)
        scp = ["scp", "-P", port, "-o", "StrictHostKeyChecking=no",
               "-o", "UserKnownHostsFile=/dev/null"]
        self.say(f"draw {draw}: ssh reachable — ${self.usd():.2f}")

        token = Path(self.a.token_src)
        if not token.is_file() or token.stat().st_size == 0:
            return "no_hf_token"
        target.run(f"mkdir -p {self.ws}/hf {self.ws}/assets && chmod 700 {self.ws}/hf", timeout=60)
        subprocess.run(scp + [str(token), f"root@{host}:{self.ws}/hf/token"],
                       capture_output=True, timeout=180)
        if target.run(f"test -s {self.ws}/hf/token", timeout=60).returncode != 0:
            return "empty_hf_token"
        # Only what the manifest declares. The uplink is 0.72 MB/s, so the
        # frozen search assets are ~3 s and need no relay round trip — but a
        # session that declares none now sends none, and setup copies none.
        for asset in self.spec.setup.local_assets:
            subprocess.run(scp + ["-r", str(self.repo_root / asset.repo_path),
                                  f"root@{host}:{self.ws}/assets/{asset.dest_name}"],
                           capture_output=True, timeout=600)
        setup_script = self.repo_root / self.spec.commands.setup_script
        subprocess.run(scp + [str(setup_script), f"root@{host}:{self.ws}/"],
                       capture_output=True, timeout=180)

        try:
            self.image_digest = self.read_image_digest(target, startup_deadline)
        except ImageIdentityUnavailable as exc:
            # Fail closed BEFORE setup runs, so no driver ever starts against an
            # image nobody can name. Deliberately not a redrawable outcome: the
            # control plane, not this host, is what did not answer.
            self.ev["image_identity_error"] = str(exc)
            self.say(f"draw {draw}: {exc}")
            return "no_image_identity"
        self.say(f"draw {draw}: image identity {self.image_digest}")
        #: MAY THIS SESSION RUN ON THIS HOST? Asked before setup, so a host
        #: whose properties make the result incomparable costs one ssh round
        #: trip instead of a full chain. A refusal is redrawable, like a cold
        #: host. See `docs/maintenance/core-provenance.md` for what prompted it.
        admit = getattr(self.spec, "host_admission", None)
        if admit is not None:
            try:
                ok, why = admit(self.image_digest)
            except Exception as exc:                          # noqa: BLE001
                ok, why = False, (f"the host admission check raised "
                                  f"{type(exc).__name__}: {exc}")
            self.ev.setdefault("host_admission", []).append(
                {"draw": draw, "image_digest": self.image_digest,
                 "admitted": bool(ok), "reason": why})
            if not ok:
                self.say(f"draw {draw}: host NOT admitted — {why}")
                return "host_not_admitted"
            self.say(f"draw {draw}: host admitted — {why}")
        self.say(f"draw {draw}: running setup")
        env = self.spec.setup_environment(session_commit=self.a.session_commit,
                                          bundle=self.a.bundle)
        #: The uploaded script keeps its basename on the pod, so the name the
        #: session declared is the name that runs.
        setup_name = Path(self.spec.commands.setup_script).name
        self.ev["setup_environment"] = {k: v for k, v in sorted(env.items())}
        rendered = " ".join(f"{k}={_shell_quote(v)}" for k, v in sorted(env.items()))
        target.run(
            f"cd {self.ws} && {rendered} "
            f"bash {self.ws}/{setup_name} > {self.ws}/setup.log 2>&1; "
            f"echo SETUP_RC=$? >> {self.ws}/setup.log",
            timeout=self.a.setup_timeout_s)
        result = parse_setup_probe(target.run(
            PROBE_COMMAND.format(status=self.spec.status_path,
                                 log=f"{self.ws}/setup.log"),
            timeout=120).stdout)
        self.ev["stages"].setdefault("setup", []).append({"draw": draw, **result})
        if result["host_cold"] not in ("", "0") or result["setup_rc"] == "90":
            return "cold"
        if result["setup_done"] in ("", "0"):
            tail = target.run(f"tail -40 {self.ws}/setup.log", timeout=120).stdout
            self.say(f"setup did not reach SETUP_DONE:\n{tail[-2000:]}")
            self._collect_setup_failure_evidence(target, draw)
            return "setup_failed"
        self.say(f"draw {draw}: setup complete — ${self.usd():.2f}")
        return "ok"

    def _collect_setup_failure_evidence(self, target, draw: int) -> None:
        """Pull the session's declared setup-failure files before teardown.

        A setup abort deletes the pod from the setup branch and never reaches
        artifact collection, and the launcher's own window is `tail -40`. C1
        attempt 5's complete skip list did not fit in that window, so a
        sweep/pod divergence it would have named is still unexplained.

        Never raises: this runs while a pod bills, on a path that is already
        failing, and losing the evidence must not also lose the teardown.
        """
        wanted = getattr(self.spec, "setup_failure_files", ())
        if not wanted:
            return
        got: dict[str, str] = {}
        for remote in wanted:
            try:
                out = target.run(f"cat {remote} 2>/dev/null || true",
                                 timeout=120).stdout
            except Exception as exc:                      # noqa: BLE001
                got[remote] = f"<unreadable: {type(exc).__name__}: {exc}>"
                continue
            got[remote] = out[:400_000] if out.strip() else "<absent or empty>"
        self.ev.setdefault("setup_failure_evidence", []).append(
            {"draw": draw, "files": got})
        named = ", ".join(sorted(wanted))
        self.say(f"  preserved setup-failure evidence off-pod: {named}")

    # -- 5. run ------------------------------------------------------------
    def run(self) -> bool:
        #: `check_account_funds` sits with the other $0 gates and BEFORE the
        #: dry-run stop, so a dry run reports the same answer a launch would get.
        if (not self.make_plan() or not self.check_account_funds()
                or not self.check_account_resources()
                or not self.run_prechecks()):
            return False

        #: `--dry-run` MEANS something. Several launchers have advertised the
        #: flag as "run every $0 gate and stop before provider creation" and
        #: nothing consulted it: the runner went straight from the prechecks to
        #: `create()`, so a dry run whose gates all passed created a real pod
        #: and billed for it. The flag was only ever "safe" because a gate
        #: happened to refuse first.
        #:
        #: `getattr` because not every caller's namespace declares it, and a
        #: launcher without the flag must keep behaving exactly as before.
        if getattr(self.a, "dry_run", False):
            self.ev["dry_run"] = True
            self.ev["provider_resource_created"] = False
            self.ev["terminal"] = "DRY_RUN_GATES_PASSED"
            self.ev["_dry_run_is_not_a_pass"] = (
                "every pre-provider gate passed and nothing was created. That "
                "is evidence the chain is launchable, not evidence the session "
                "succeeded: no pod existed, no stage ran and nothing was "
                "measured.")
            self.say("DRY RUN: every pre-provider gate passed; stopping before "
                     "provider creation. Nothing was created and nothing bills.")
            self.save()
            return False

        for draw in range(1, self.a.host_draws + 1):
            self.draw = draw
            if not self.create():
                #: A create that returned no id created nothing and billed
                #: nothing -- but it is still a draw that happened, and the
                #: provider's refusal is the only evidence of why. Recorded with
                #: no pod id rather than left out of `draws` entirely.
                unknown = bool(self.ev.get("provider_state_unknown"))
                created = bool(self.ev.get("provider_resource_created"))
                if unknown:
                    self.ev["abort_reason"] = "provider_state_unknown"
                self.record_draw(draw, "create_failed" if not created else "created_then_aborted", {
                    "pod_id": self.pod_id or None, "why": "create_failed" if not created else
                    "a resource was owned and torn down before setup",
                    #: unknown when a create named no pod and the account could
                    #: not be read: never recorded as confirmed
                    "confirmed_not_billing": (not unknown) and (not created or bool(self.ev.get("provider_confirms_gone"))),
                    "provider_resource_created": None if unknown and not created else created,
                    #: Every attempt this draw made, not a guessed name:
                    #: `create_attempts` may be more than one, and the refusal
                    #: worth reading is usually the LAST one.
                    "raw_responses": sorted(
                        q.name for q in self.scr.glob(f"create_raw_d{draw}_a*.txt")),
                    "rule": ("no id was returned, so no resource exists and "
                             "nothing is billing; the raw provider response is "
                             "kept beside this record" if not created else
                             "a resource was owned, then torn down with the "
                             "provider's confirmation before setup (its cost is "
                             "in this session's record)"),
                })
                self.save()
                return False
            #: The watchdog is NOT started here any more. `create()` starts it
            #: at the moment the provider returns an id, so a resource rejected
            #: after creation is still under an independent hard-cap backstop.
            self.save()
            outcome = self.setup_on_draw(draw)
            if outcome == "ok":
                break
            if (outcome in ("cold", "no_endpoint", "host_not_admitted")
                    and draw < self.a.host_draws):
                self.say(f"{outcome.upper()} on draw {draw} — abandoning "
                         f"{self.pod_id} and redrawing")
                #: RELEASE IS CONFIRMED BEFORE THE NEXT RESOURCE EXISTS.
                #:
                #: This used to fire `remove pod` without reading its result,
                #: set `self.pod_id = ""` and continue straight into `create()`.
                #: Three different things were being treated as proof that a
                #: resource had stopped billing: a subprocess returning, a local
                #: variable being cleared, and the loop moving on. None of them
                #: is. A `remove` that silently failed would have left the first
                #: pod billing while the second was created — two billing
                #: resources at once, which no session here is permitted to
                #: have, and the second watchdog would not have been watching
                #: the first pod.
                released = self.release_and_confirm(self.pod_id, outcome)
                self.record_draw(draw, outcome, released)
                if not released["confirmed_not_billing"]:
                    self.say(
                        f"ABORT: cannot confirm {self.pod_id} stopped billing "
                        "— refusing to create a second resource while the "
                        "first may still be running. Reconcile it by hand.")
                    self.ev["abort_reason"] = "unconfirmed_release"
                    self.save()
                    return False
                self.pod_id = ""
                self.save()
                continue
            self.say(f"ABORT after draw {draw}: {outcome}")
            if self.pod_id:
                self.teardown_now(f"setup {outcome}")
            return False
        else:
            self.say(f"ABORT: {self.a.host_draws} consecutive unusable draws")
            return False

        host, port = self.endpoint
        target = SSHTarget(host, port)
        scp = ["scp", "-P", port, "-o", "StrictHostKeyChecking=no",
               "-o", "UserKnownHostsFile=/dev/null"]

        # Inputs the driver needs but does not fetch itself.
        if not self.spec.materialize_inputs(self.context()):
            self.teardown_now("inputs did not materialize")
            return False

        job = start_detached(target, JobSpec(
            #: `self.repo`, i.e. `spec.commands.checkout_root`. This read
            #: `REPO` -- a module constant deleted when the image layout moved
            #: into `ExecutionCommands` -- three lines above an `env` that was
            #: converted correctly. The removal was checked against the
            #: f-strings that build remote commands, and a keyword argument is
            #: not one, so it survived: a `NameError` raised only after the pod
            #: was created, setup had completed and the inputs had
            #: materialized.
            job_id=self.spec.driver_job_id, workdir=self.repo,
            command=self.spec.driver_command(self.context(), self.plan),
            job_dir=f"{self.ws}/jobs", log_path=self.spec.run_log_path,
            status_path=self.spec.status_path,
            env={"PYTHONPATH": f"{self.repo}/src"}),
            start_timeout=120, verify_timeout=60)
        self.ev["driver_job"] = job.as_dict()
        self.say(f"driver detached, pid {job.pid}, confirmed by {job.confirmed_by} "
                 f"— ${self.usd():.2f}")
        self.save()

        specs = [
            RelaySpec(self.spec.run_log_path,
                      Path(self.spec.run_log_path).name, required=False),
            RelaySpec(self.spec.status_path,
                      Path(self.spec.status_path).name, required=False),
            #: `whole_file`: the evidence document is REWRITTEN on every state
            #: change, not appended to, so relaying it by byte offset splices a
            #: new document's tail onto an old document's head — right size,
            #: unparseable, no error anywhere. The run log and the status file
            #: above really are append-only. See `docs/maintenance/core-provenance.md`.
            RelaySpec(f"{self.repo}/artifacts/audit/{self.spec.artifacts.audit_dirname}/"
                      f"{self.spec.artifacts.evidence_filename}",
                      self.spec.artifacts.evidence_filename, required=False,
                      whole_file=True),
        ]
        specs += [RelaySpec(remote, local, required=False) for remote, local
                  in self.spec.artifacts.extra_relay_streams(self.context())]
        relay = LogRelay(target, tuple(specs), self.scr / "relay")

        last, terminal, unanswered_since = "", "", None
        deadline = time.time() + self.a.poll_limit_min * 60
        while time.time() < deadline:
            time.sleep(self.a.poll_seconds)
            r = relay.sync_once()
            if r.errors:
                self.say(f"  relay errors: {list(r.errors)[:2]}")
            st = target.run(f"tail -1 {self.spec.status_path} 2>/dev/null",
                            timeout=60).stdout.strip()
            if st and st != last:
                last = st
                self.say(f"  {st} — ${self.usd():.2f}")
            terminal = marker_terminal(st, self.spec.markers) or ""
            if terminal:
                if terminal != self.spec.markers.success:
                    self.say(self.spec.markers.failure_note)
                break
            #: Secure anything that has FINISHED, now, rather than at
            #: closeout. Never allowed to disturb the run: a durability
            #: convenience that can kill a paid session is worse than none.
            hook = self.spec.artifacts.on_poll
            if hook is not None:
                try:
                    hook(self.context())
                except Exception as exc:                          # noqa: BLE001
                    self.ev.setdefault("on_poll_errors", []).append(
                        f"{type(exc).__name__}: {exc}")

            state = self.provider.get(self.pod_id)
            if state.billing:
                #: the latest moment the provider still showed this resource billing (or could not be read: unknown
                #: counts as billing): the lower bound of its end, kept beside the upper bound `settle_cost` uses
                self._last_billing_epoch = time.time()
            if not state.billing:
                terminal = "POD_GONE"
                self.ev["pod_gone_observed"] = {
                    "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "epoch": time.time(),
                    "exists": state.exists, "desired_status": state.desired_status,
                    "last_billing_seen_epoch": getattr(self, "_last_billing_epoch", None)}
                #: CLASSIFIED, not asserted. This said "the watchdog acted"
                #: unconditionally; see `observed_stop_cause`.
                self.ev["stop_cause"] = observed_stop_cause(
                    state,
                    watchdog_journal=(
                        self.scr / self._watchdog_journal_name(self.pod_id)),
                    elapsed_minutes=self.elapsed(),
                    hard_terminate_minutes=self.plan.hard_terminate_minutes)
                self.say(
                    f"the pod stopped billing — {self.ev['stop_cause']['cause']}"
                    f" (exists={state.exists}, "
                    f"status={state.desired_status}, "
                    f"{self.elapsed():.0f} of "
                    f"{self.plan.hard_terminate_minutes:.0f} min)")
                break
            live, _ = probe(target, job)
            stop, unanswered_since = driver_terminal(live, unanswered_since, time.time())
            if stop:
                #: A driver can write its marker and exit between this poll's
                #: status read and the probe (the poll hook runs in between):
                #: h1p2b_20261023_205037 wrote ALL_DONE 20 s before the probe
                #: and was recorded DRIVER_EXITED:0. Read the status once more.
                again = target.run(f"tail -1 {self.spec.status_path} 2>/dev/null",
                                   timeout=60).stdout.strip()
                terminal = marker_terminal(again, self.spec.markers) or stop
                if terminal != stop:
                    self.say(f"  {again} — ${self.usd():.2f} (written as the driver exited)")
                else:
                    self.say(f"driver no longer running: {live}")
                break
            if unanswered_since is not None:
                self.say(f"  driver unanswered for {time.time() - unanswered_since:.0f} s "
                         "on a billing pod; still looking")
        self.ev["terminal"] = terminal or "POLL_LIMIT"
        self.say(f"polling ended: {self.ev['terminal']} — ${self.usd():.2f}")
        relay.sync_once()
        self.save()

        if terminal == "POD_GONE":
            self.finish_emergency()
            return False
        return self.collect_and_teardown(target, host, scp, terminal)

    # -- 6. collect --------------------------------------------------------
    def collect_and_teardown(self, target, host, scp, terminal: str) -> bool:
        art = self.spec.artifacts
        success = self.spec.markers.success
        cc = (f"cd {self.repo} && PYTHONPATH={self.repo}/src "
              f"{self.spec.commands.remote_python} "
              f"{self.spec.commands.artifact_collector}")
        audit = f"{self.repo}/artifacts/audit/{art.audit_dirname}"
        target.run(f"mkdir -p {audit}/session && "
                   f"cp {self.spec.run_log_path} {self.spec.status_path} "
                   f"{self.ws}/setup.log {audit}/session/ 2>/dev/null "
                   "|| true", timeout=120)
        # A blocking failure has a smaller required set: the products do not
        # exist, and demanding them would block teardown on artifacts the run
        # correctly refused to produce.
        spec_path = art.spec_failed if terminal != success else art.spec_success
        man, arc = f"{self.ws}/manifest.json", f"{self.ws}/{art.archive_basename}"
        r_man = target.run(
            f"{cc} manifest --root {self.repo}/artifacts --spec {self.repo}/{spec_path} "
            f"--out {man} --settle-seconds {self.a.settle_seconds}", timeout=900)
        self.say(f"  manifest rc={r_man.returncode}\n{r_man.stdout.strip()[-900:]}")
        r_arc = target.run(f"{cc} archive --manifest {man} --out {arc}", timeout=1800)
        r_ver = target.run(f"{cc} verify-archive --manifest {man} --archive {arc}",
                           timeout=900)
        store = self.scr / "store"
        store.mkdir(exist_ok=True)
        for remote, local in ((man, store / "manifest.json"),
                              (arc, store / art.archive_basename)):
            subprocess.run(scp + [f"root@{host}:{remote}", str(local)],
                           capture_output=True, timeout=1800)

        local_ok, manifest = False, None
        if (store / "manifest.json").is_file():
            import tarfile
            extract = store / "extracted"
            extract.mkdir(exist_ok=True)
            try:
                with tarfile.open(store / art.archive_basename) as tar:
                    tar.extractall(extract, filter="data")
                manifest = ArtifactManifest.load(store / "manifest.json")
                problems = verify_extracted(extract, manifest)
                local_ok = not problems
                self.ev["local_hash_problems"] = problems
            except Exception as exc:                              # noqa: BLE001
                self.ev["local_verify_error"] = f"{type(exc).__name__}: {exc}"

        # Products are fetched whenever they EXIST, which is whenever the
        # blocking stages passed — not only when the whole session succeeded.
        # This was `if terminal == "ALL_DONE"` once, and it destroyed both
        # controls of a completed paid session.
        eligible = self.spec.markers.products_are_eligible(
            terminal, self.ev.get("driver_stages") or {})
        # The reports are fetched BEFORE the products: a session's
        # `fetch_products` may read a report to decide which artifacts come
        # home.
        for name in art.report_names:
            subprocess.run(scp + [f"root@{host}:{audit}/{name}", str(store / name)],
                           capture_output=True, timeout=600)
            if (store / name).is_file():
                self.ev.setdefault("fetched_reports", []).append(name)
        fetched = art.fetch_products(
            self.context(host=host, target=target, scp=tuple(scp),
                         products_eligible=eligible))
        self.ev["checkpoints_fetched"] = fetched
        # Did this session secure what it OWES off-pod? Asked separately from
        # `checkpoint_hashes_matched`, which is `all([])` and therefore vacuously
        # true when the fetch returned nothing at all.
        secured_ok, secured_why = art.products_secured(
            self.context(host=host, target=target, scp=tuple(scp),
                         products_eligible=eligible), fetched)
        self.ev["required_products_secured"] = {"ok": bool(secured_ok),
                                                "why": secured_why}
        if not secured_ok:
            self.say(f"  PRODUCTS NOT SECURED: {secured_why}")
            # An EXPLICIT terminal condition, recorded before the pod is deleted.
            #
            # Deliberately not a block. Holding the most expensive pod in the
            # project open until a transfer succeeds is an unbounded bill, and the
            # fetch above already ran inside the teardown envelope. What was
            # missing is that the session reported a clean teardown while its own
            # secured gate said "deleting the pod now would destroy exactly the
            # science it paid for" — attempt 5, verbatim. It is now on the record
            # and in the terminal state, so no reader has to reconstruct it from a
            # log line.
            self.ev["artifact_loss_risk"] = {
                "condition": "PRODUCTS_UNSECURED / ARTIFACT_LOSS_RISK",
                "why": secured_why,
                "fetched": len(fetched),
                "note": ("the bounded fetch ran and did not secure what this "
                         "session owes off-pod; the pod is deleted anyway because "
                         "an unbounded hold is a worse failure, and this record "
                         "is what makes the risk visible"),
            }
            self.say("  RECORDED: PRODUCTS_UNSECURED / ARTIFACT_LOSS_RISK")

        done = terminal == success
        state = {
            "training_complete": done,
            "evaluation_complete": done,
            "artifact_manifest_created": (store / "manifest.json").is_file(),
            "required_files_present": bool(manifest and manifest.ok),
            "final_streams_quiescent": bool(manifest and manifest.final_streams_quiescent),
            "archive_created": r_arc.returncode == 0,
            "archive_contents_verified": r_ver.returncode == 0,
            "transfer_complete": (store / art.archive_basename).is_file(),
            "local_hashes_verified": local_ok,
            "checkpoint_hashes_matched": all(
                self.spec.artifacts.fetch_result_ok(f) for f in fetched),
            "report_inputs_verified": local_ok,
            "required_products_secured": bool(secured_ok),
        }
        declared_streams = art.event_streams(self.context())
        at_risk = streams_at_risk(manifest, declared_streams)
        decision = evaluate_teardown(
            state,
            emergency_budget=not done,
            emergency_reason=(
                "" if done else
                f"a blocking stage failed ({terminal}); the products of the "
                "stages that did not run do not exist and must not be demanded. "
                "Evidence is collected under the reduced spec and the pod is "
                "torn down."),
            incomplete_event_streams=() if done else declared_streams,
            # The evidence about WHY quiescence failed, so the gate can tell a
            # truncated stream from an artifact that was never written. A
            # session declaring no streams and missing its one report is the
            # second, and must not be asked to name streams it has none of.
            streams_at_risk=at_risk)
        self.ev["teardown_gate"] = decision.as_dict()
        self.ev["manifest_summary"] = (
            {"ok": manifest.ok, "entries": len(manifest.entries),
             "missing": manifest.missing,
             "still_being_written": manifest.still_being_written}
            if manifest else None)
        risk = " · PRODUCTS_UNSECURED/ARTIFACT_LOSS_RISK" if not secured_ok else ""
        self.say(f"teardown gate: allowed={decision.allowed} "
                 f"failed={decision.failed_check}{risk}")
        self.save()
        if not decision.allowed:
            #: THE INVARIANT: every created billing resource has an owner until
            #: the provider confirms it gone. Preserving a pod whose required
            #: artifact is only on it is right, and it is only right while
            #: something will still terminate it -- so ownership is verified
            #: here instead of asserted.
            owner = self.verify_watchdog_owns_pod()
            self.ev["blocked_teardown_ownership"] = owner
            self.save()
            if owner["owned"]:
                self.say(
                    f"GATE BLOCKED — pod retained for evidence; ownership "
                    f"VERIFIED: watchdog pid {owner['pid']} is live and holds "
                    f"{self.pod_id} to a {self.plan.hard_terminate_minutes:.0f} "
                    f"min hard cap")
                return False
            #: No live owner. Artifact preservation cannot outrank leaving a
            #: resource billing with nobody to stop it: the evidence that could
            #: be collected already was, under the reduced spec above.
            self.say(
                f"GATE BLOCKED and NO LIVE OWNER ({owner['why']}) — tearing "
                "down rather than leaving an ownerless billing resource. What "
                "was collectable has been collected; what was not is recorded "
                "as lost in the manifest above.")
            self.teardown_now("gate blocked with no live watchdog owner")
            return False
        # Never "clean" when the secured gate said otherwise: the reason a pod is
        # being deleted must carry the fact that its products are not off-pod.
        reason = "gate passed" if done else f"gate passed after {terminal}"
        if not secured_ok:
            reason += " with PRODUCTS_UNSECURED / ARTIFACT_LOSS_RISK"
        self.teardown_now(reason)
        return done and bool(secured_ok)

    def finish_emergency(self) -> None:
        streams = self.spec.artifacts.event_streams(self.context())
        events = {}
        for remote in streams:
            name = Path(remote).parent.name
            p = self.scr / "relay" / f"{name}.train_log.jsonl"
            events[name] = sum(1 for _ in p.open()) if p.is_file() else 0
        #: `streams_at_risk` EXISTS FOR THIS, and this call site did not use it.
        #:
        #: `evaluate_teardown` defaults `streams_at_risk` to `None`, its
        #: deliberately strict "the caller gave no evidence" value, which makes
        #: `truncating` true; a session that declares NO event streams then has
        #: an empty `incomplete`, and the gate raises
        #:
        #:     an emergency teardown over a non-quiescent event stream must name
        #:     the streams it is truncating
        #:
        #: which is impossible to satisfy — there is no stream to name. The
        #: helper settles exactly that case from the SPEC rather than from a
        #: manifest, its docstring names C2 attempt 3 as the precedent, and it
        #: was wired into `collect_and_teardown` and not into here. So the one
        #: path taken when a pod disappears mid-run — the path where an orderly
        #: closeout matters most — threw instead of recording its loss, and a
        #: formal session has already lost its closeout to it after hours of
        #: paid runtime.
        #:
        #: `None` is passed for the manifest because there is none on this path:
        #: nothing was collected, which is the whole reason it is an emergency.
        cause = self.ev.get("stop_cause") or {}
        decision = evaluate_teardown(
            {"training_complete": False, "evaluation_complete": False,
             "artifact_manifest_created": False, "required_files_present": False,
             "final_streams_quiescent": False},
            emergency_budget=True,
            #: OBSERVED, not assumed. This asserted a watchdog hard-threshold
            #: termination on every path out, including a stop well short of
            #: the threshold whose own watchdog journal recorded no action at
            #: all.
            emergency_reason=(
                f"the pod stopped billing at {self.elapsed():.0f} min of "
                f"{self.plan.hard_terminate_minutes:.0f} "
                f"(${self.plan.hard_terminate_usd:.2f}); observed cause "
                f"{cause.get('cause', STOP_UNKNOWN)}"
                + (", so the budget boundary acted as designed"
                   if cause.get("cause") == STOP_BY_WATCHDOG else
                   ", which this project did not cause")),
            streams_at_risk=streams_at_risk(None, streams),
            incomplete_event_streams=streams)
        self.ev["teardown_gate"] = decision.as_dict()
        self.ev["relayed_events"] = events
        self.say(f"EMERGENCY: only relayed snapshots survive — {events}")
        self.save()
        self.close_gone_resource()

    def close_gone_resource(self) -> None:
        """The resource stopped billing without this runner deleting it (an operator's deletion, the provider's
        reclaim, the watchdog, an exhausted balance): it still enters the closeout's money. A pod the provider still
        LISTS (stopped, not deleted) is released and confirmed like any teardown (`teardown_now`); one it no longer
        lists is confirmed gone by a fresh read (a failed read is unknown, never gone) and its cost settled from the
        runner's own clock to the moment the stop was observed (`settle_cost`: the conservative bound until the
        provider posts its bill)."""
        if not self.pod_id:
            return
        seen = self.ev.get("pod_gone_observed") or {}
        if seen.get("exists"):
            self.teardown_now("the pod stopped billing but is still listed: released and confirmed")
            return
        st = None
        for i in range(3):
            st = self.provider.get(self.pod_id)
            if st.error is None:
                break
            time.sleep(10 * (i + 1))
        confirmed = bool(st is not None and st.error is None and not st.billing)
        if st is not None and st.error is None and st.exists:
            self.teardown_now("the pod stopped billing but is still listed: released and confirmed")
            return
        self.ev["final_pod_state"] = {"exists": None if st is None else st.exists,
                                      "desired_status": None if st is None else st.desired_status,
                                      "billing": None if st is None else st.billing,
                                      "read_error": None if st is None else st.error}
        self.ev["provider_confirms_gone"] = confirmed
        self.settle_cost("pod_gone_observed", end_epoch=seen.get("epoch"),
                         lower_end_epoch=seen.get("last_billing_seen_epoch"))
        self.say(f"pod gone without a teardown — {self.ev['cost']['elapsed_minutes']} min, "
                 f"${self.ev['cost']['actual_usd']:.2f} ({self.ev['cost']['status']}); provider confirms gone: "
                 f"{confirmed}")
        self.save()

    def settle_cost(self, basis: str, *, end_epoch: float | None = None,
                    lower_end_epoch: float | None = None) -> dict:
        """The session's cost (``ev["cost"]``), settled ONCE for every path out of a session that had a resource:
        an orderly teardown (``basis`` ``teardown``), a resource gone without one (``pod_gone_observed``), a launcher
        error's teardown. A repeated closeout returns the settled record unchanged (its call is noted), so no path
        and no repetition counts a session twice.

        The figure is the conservative one the provider's bill later replaces: the resource's start (the provider's
        ``createdAt`` when read, else the request's start, `own`) to ``end_epoch`` (the confirmed release, or the
        first poll that saw the resource not billing -- an upper bound of its end; ``lower_end_epoch``, the last poll
        that saw it billing, is kept as the lower bound), at the quoted price (the priced ceiling when none was read),
        plus the session's further resources. ``status`` says it is the runner's estimate until the provider posts;
        the posting is reconciled by the existing rule (`mixed_governance.position`: per pod, the larger of the
        posted bill and this record inside the posting window, the bill after it). With no start the runtime is
        UNKNOWN: the record is the authorization's hard cap over the plan's hard window -- never zero, so an unknown
        cost never widens a budget."""
        now = time.time()
        prior = self.ev.get("cost")
        if isinstance(prior, dict) and prior.get("settled"):
            prior.setdefault("repeated_settlements", []).append(
                {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "basis": basis})
            return prior
        end = now if end_epoch is None else float(end_epoch)
        extra = sum(float(e.get("usd") or 0.0) for e in self.ev.get("extra_resources") or [])
        cap = float(self.auth.hard_cap_usd)
        price = self.price if self.price is not None else self.a.max_price

        def utc(e):
            return None if not e else datetime.fromtimestamp(float(e), timezone.utc).isoformat(timespec="seconds")
        if self.start_epoch:
            minutes = max(0.0, (end - self.start_epoch) / 60)
            total = minutes / 60 * float(price) + extra
            status = "PROVISIONAL_UNTIL_POSTED"
            rule = ("the runner's clock from the resource's start to its end at the quoted price (the priced ceiling "
                    "when none was read): the conservative figure until the provider posts")
        else:
            minutes = float(self.plan.hard_terminate_minutes) if self.plan is not None else 0.0
            total = max(cap, extra)
            status = "UNKNOWN_RUNTIME_BOUNDED_BY_CAP"
            rule = ("no start was recorded for a created resource: its runtime is unknown, so the record is the "
                    "authorization's hard cap (what the watchdog bounds it to), never zero")
        self.ev["cost"] = {"price_per_hour": self.price, "price_basis": "quoted" if self.price is not None else
                           "the priced ceiling (no price was read)",
                           "elapsed_minutes": round(minutes, 2), "actual_usd": round(total, 4),
                           "extra_resources_usd": round(extra, 4), "authorized_usd": self.auth.hard_cap_usd,
                           "within_authorization": total <= cap, "settled": True, "basis": basis,
                           "status": status, "start_utc": utc(self.start_epoch), "end_utc": utc(end),
                           "end_bounds": {"lower_utc": utc(lower_end_epoch), "upper_utc": utc(end)},
                           "settled_utc": utc(now), "rule": rule,
                           "reconciliation": ("mixed_governance.position: per pod the larger of the provider's posted "
                                              "rows and this record inside the posting window, the posted bill after "
                                              "it; this record is never edited")}
        return self.ev["cost"]

    #: Module-level, so a launcher that detaches its own backstop rather than
    #: going through `SessionRunner` names the journal the same way. Two
    #: spellings of one convention is how a collector comes to glob for a file
    #: nothing writes.
    _watchdog_journal_name = staticmethod(watchdog_journal_name)

    def release_and_confirm(self, pod_id: str, why: str) -> dict:
        """Delete a resource and WAIT for the provider to say it stopped billing.

        The only evidence of release this project accepts. A `remove` returning
        zero, a `runtime` of `null`, a query that failed, and a locally cleared
        `pod_id` are each a statement about *this process*, not about whether a
        resource is still costing money. Only the provider reporting the pod not
        billing is.

        Returns the record rather than storing it, because two callers need it
        for different reasons: an abandoned draw must prove release before the
        next resource may exist, and a final teardown must ledger it.
        """
        rm = subprocess.run([self.cli, "remove", "pod", pod_id],
                            capture_output=True, text=True, timeout=180)
        st = None
        if self.spec.teardown.require_provider_confirmation:
            for _ in range(18):
                time.sleep(10)
                st = self.provider.get(pod_id)
                if not st.billing:
                    break
        return {
            "pod_id": pod_id,
            "why": why,
            "remove_returncode": rm.returncode,
            "exists": st.exists if st else None,
            "desired_status": st.desired_status if st else None,
            "billing": st.billing if st else None,
            "confirmed_not_billing": bool(st and not st.billing),
            "confirmation_required": self.spec.teardown.require_provider_confirmation,
            "rule": ("a zero returncode, a null runtime, a failed query or a "
                     "cleared local pod_id are NOT evidence of release; only "
                     "the provider reporting this resource not billing is"),
        }

    def record_draw(self, draw: int, outcome: str, released: dict) -> None:
        """One entry per provider resource, appended and never overwritten.

        `ev["pod_id"]`, `actual_price_per_hour` and `final_pod_state` describe
        the CURRENT resource and are rewritten by the next `create()`. With one
        resource per session that was the whole story; with redraws it stops
        being one, and an abandoned pod that left no record is a cost nobody can
        reconcile.
        """
        self.ev.setdefault("draws", []).append({
            "draw": draw,
            "pod_id": released.get("pod_id"),
            "outcome": outcome,
            "price_per_hour": self.price,
            "elapsed_minutes_at_release": round(self.elapsed(), 2),
            "cumulative_usd_at_release": round(self.usd(), 4),
            "watchdog_journal": (self._watchdog_journal_name(released["pod_id"])
                                 if released.get("pod_id") else None),
            "release": released,
        })

    def verify_watchdog_owns_pod(self) -> dict[str, Any]:
        """Is a live watchdog still holding THIS pod to a hard cap? `$0`.

        Asked instead of assumed. The blocked-teardown path preserves a pod so
        a required artifact that exists only on it is not destroyed, and that
        is only defensible while something will still terminate the pod. When
        this returns `owned=False` the caller tears down rather than returning
        with a resource nobody owns.

        Liveness alone is not ownership: pids are reused, so the process must
        also still name this pod on its command line. A signal-0 check that
        passed on a recycled pid would report ownership that does not exist --
        which is the same class of error as the sentence this replaces.
        """
        pid = int(getattr(self, "_watchdog_pid", 0) or 0)
        out: dict[str, Any] = {"pod_id": self.pod_id, "pid": pid,
                               "owned": False, "why": ""}
        if not self.pod_id:
            out["why"] = "no pod id; nothing was created"
            out["owned"] = True     # nothing to own
            return out
        if not pid:
            out["why"] = "no watchdog was launched for this resource"
            return out
        if self._watchdog_for != self.pod_id:
            out["why"] = (f"the watchdog was launched for {self._watchdog_for!r}, "
                          f"not {self.pod_id!r}")
            return out
        try:
            os.kill(pid, 0)
        except (ProcessLookupError, PermissionError) as exc:
            out["why"] = f"pid {pid} is not running ({type(exc).__name__})"
            return out
        except OSError as exc:                                  # noqa: BLE001
            out["why"] = f"pid {pid} liveness unreadable ({exc})"
            return out
        #: Pid reuse: confirm it is still OUR watchdog for THIS pod.
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().decode(
                "utf-8", "replace")
        except OSError as exc:                                  # noqa: BLE001
            out["why"] = f"pid {pid} is live but its cmdline is unreadable ({exc})"
            return out
        if self.pod_id not in cmdline or "watchdog" not in cmdline:
            out["why"] = (f"pid {pid} is live but is not this pod's watchdog; "
                          "the pid was reused")
            return out
        out["owned"] = True
        out["why"] = f"watchdog pid {pid} is live and names {self.pod_id}"
        out["hard_minutes"] = float(self.plan.hard_terminate_minutes)
        return out

    def teardown_now(self, why: str) -> None:
        self.say(f"deleting pod ({why})")
        released = self.release_and_confirm(self.pod_id, why)
        self.ev["final_pod_state"] = {
            "exists": released["exists"],
            "desired_status": released["desired_status"],
            "billing": released["billing"]}
        self.ev["provider_confirms_gone"] = released["confirmed_not_billing"]
        #: a further resource of this session's requests, released at once, is billed too (from its request
        #: start to its confirmed release); settled once, whichever path reaches here first (`settle_cost`)
        cost = self.settle_cost("teardown", lower_end_epoch=getattr(self, "_last_billing_epoch", None))
        self.say(f"pod deleted — {cost['elapsed_minutes']:.1f} min, ${cost['actual_usd']:.2f}; "
                 f"provider confirms gone: {self.ev['provider_confirms_gone']}")
        self.save()


def _shell_quote(value: str) -> str:
    """Quote a setup environment value. A manifest value is data, not source."""
    if value == "" or re.search(r"[^\w@%+=:,./-]", value):
        return "'" + value.replace("'", "'\"'\"'") + "'"
    return value


def run_session(spec: SessionSpec, args, repo_root: Path, *,
                summary: str = "") -> int:
    """Construct, run and record one session. The launcher's whole `main`.

    Identical in shape to every launcher's `main`, so no session can forget to
    record `passed`, to write the record, or to tear down after a runner error.
    """
    runner = SessionRunner(spec, args, repo_root)
    ok = False
    try:
        ok = runner.run()
    except Exception as exc:                                      # noqa: BLE001
        runner.ev["launcher_error"] = f"{type(exc).__name__}: {exc}"
        runner.say(f"LAUNCHER ERROR: {type(exc).__name__}: {exc}")
        if runner.pod_id:
            runner.teardown_now("launcher error")
    runner.ev["passed"] = bool(ok)
    runner.ev["cleanup_is_not_success"] = (
        "artifacts are collected and the pod is torn down on every path; the "
        "session outcome is decided by the driver's terminal marker alone")
    runner.ev["finished_utc"] = datetime.now(timezone.utc).isoformat(
        timespec="seconds")
    runner.save()
    print(f"\n{spec.session_id} {'COMPLETE' if ok else 'INCOMPLETE'} — "
          f"{repo_root / args.out}. {summary}")
    return 0 if ok else 11
