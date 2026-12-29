"""The real-CUDA-validated execution surface is byte-identical, and the rest of
the core changed only in prose.

The review that accepted execution SHA `7027a8f4` named a surface that must not
move — `attention_activation`, the attention statistics, `stats_to`/device
behaviour, the adapters the validation used, fixed-path/suffix execution,
treatment-record generation, and the two geometries — and said in as many words:
do not silently claim that SHA validates different code.

"I did not change those files" is a claim about intent. This is the check.
Two things are asserted, both read from git rather than argued:

1. every file on the declared surface is byte-identical to the reviewed tip;
2. every OTHER core file that did change is prose-only — its AST, with
   docstrings stripped, is identical to what it was.

(2) matters as much as (1). A docstring sweep across 44 modules is exactly the
shape of change that could carry one edited expression through review unnoticed,
and reading 44 diffs by eye is how that gets missed.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

#: One entry per independent review round on this branch, oldest first: the tip
#: that round was reviewed at, and the core files that round deliberately
#: changed the BEHAVIOUR of. Everything else it touched must be prose-only.
#:
#: A list rather than one constant because each round is bound to its own
#: reviewed tip. Collapsing them would either lose the earlier round's
#: declaration or measure this round's changes from the wrong base, and both
#: weaken the check that catches an undeclared edit riding along with a
#: docstring sweep.
ROUNDS: tuple[tuple[str, str, dict[str, str]], ...] = (
    ("573d6cfc92497c176afe4645335df1a2534f93df",
     "post-CUDA evidence and reproducibility closure",
     {
        "src/aadistill/infrastructure/session.py":
            "ExecutionCommands: interpreter default removed, canonical "
            "DeploymentBinding added",
        "src/aadistill/infrastructure/session_runner.py":
            "records the resolved provider CLI in the session record",
     }),
    ("b2ecdff83ee0a7653eea7872b5af6739a4de4381",
     "readiness wire-contract core/application separation",
     {
        "src/aadistill/runtime/pod_environment.py":
            "RecordContract: the schema string, the harness field name, the "
            "harness digest callable and the record path are the CALLER's; the "
            "success summary is derived from the record instead of naming two "
            "of one experiment's groups. THIS IS A DECLARED SEMANTIC CHANGE to "
            "readiness verification and is deliberately not described as prose.",
     }),
    ("0103467384ca0013ddc0caa9dc18c92aadfa5c78",
     "undefined REPO in the shared runner, and run/output ownership",
     {
        "src/aadistill/infrastructure/session_runner.py":
            "run(): the driver JobSpec's `workdir` reads `self.repo` "
            "(spec.commands.checkout_root) instead of `REPO`, a module constant "
            "deleted when the image layout moved into ExecutionCommands. THIS IS "
            "A DECLARED SEMANTIC CHANGE -- the expression evaluated is different "
            "-- and is deliberately not described as prose, even though the "
            "previous expression could only ever raise NameError. It is the same "
            "value the same call already passed as PYTHONPATH.",
     }),
    ("fe27dfdc488ae0ee3bd50f04ceb14f901bf8b1f6",
     "confirmed release on redraw, and a whole-file write that cannot truncate",
     {
        "src/aadistill/infrastructure/session_runner.py":
            "the acquisition loop's redraw branch. It fired `remove pod`, ignored "
            "the result, cleared `self.pod_id` and created the next resource, so "
            "a subprocess returning and a local assignment were being treated as "
            "evidence that a pod had stopped billing. It now calls "
            "`release_and_confirm`, which deletes and then WAITS for the provider "
            "to report the resource not billing, and ABORTS the session rather "
            "than create a second one when that cannot be confirmed. "
            "`record_draw` appends one entry per resource -- pod id, outcome, "
            "cumulative cost, its own watchdog journal -- because `ev['pod_id']` "
            "describes only the current pod, and watchdog journals rotate to "
            "`watchdog_<pod_id>` so a redraw cannot truncate the previous "
            "backstop's evidence. THIS IS A DECLARED SEMANTIC CHANGE to provider "
            "acquisition, reachable by every session that draws more than once, "
            "and deliberately not described as prose.",
        "src/aadistill/infrastructure/manifest.py":
            "`write_text_atomic`: a whole-file write goes to a sibling temp, is "
            "fsynced, then `os.replace`d, and `write_manifest` routes through it. "
            "`Path.write_text` truncates first and writes second; when the "
            "filesystem filled on 2026-09-11 two tracked files became zero bytes "
            "in that gap. THIS IS A DECLARED SEMANTIC CHANGE to durability -- "
            "identical on every path that succeeds, different on one that fails, "
            "where the previous file now survives.",
     }),
    ("0aab945dd276f8231cdb070246c5c9bec8940759",
     "per-resource watchdog isolation and failed-draw evidence",
     {
        "src/aadistill/infrastructure/session_runner.py":
            "the watchdog journal is derived from the pod id at LAUNCH and the "
            "rename is gone. The previous round moved the shared path aside "
            "when a draw started, which isolates nothing: `Journal.write` "
            "reopens by path per event, so a watchdog that had not yet exited "
            "recreated the shared path and wrote its final poll and "
            "`watchdog_end` into the NEXT resource's journal while its own "
            "archive was left unterminated. Reproduced with two real "
            "processes. `create()` names its raw provider response by DRAW and "
            "attempt, because `attempt` restarts at 1 in each draw and a "
            "second draw's first create overwrote the first draw's -- the only "
            "record of what the provider said, including a refusal carrying no "
            "pod id. `run()` records a `create_failed` draw, with no pod id and "
            "the raw responses it actually wrote, so a draw that created "
            "nothing is still in `ev['draws']`. THIS IS A DECLARED SEMANTIC "
            "CHANGE to acquisition evidence, reachable by any session that "
            "draws more than once or is refused, and deliberately not "
            "described as prose.",
     }),
    ("8a6bbcaafa761ffca0b2697c5f68182798a2709d",
     "a caller-supplied segment between the experiment and the run",
     {
        "src/aadistill/runtime/run_layout.py":
            "`RunLayout` gained `runs_subdir`, a path segment between the "
            "experiment and the run supplied by the CALLER's convention, and "
            "`rel_root`/`root` compose it. It defaults to the empty string, so "
            "every layout that existed before composes to the same path, byte "
            "for byte. `verify_run_manifest` then stopped reconstructing "
            "`experiment/run` and reads the manifest's own stated `root` "
            "instead, deriving the subdir from it: the verifier that assumed a "
            "composition rejected every manifest written under a convention "
            "that keeps runs in a child directory, which is a statement about "
            "the verifier and not about the manifest. THIS IS A DECLARED "
            "SEMANTIC CHANGE to layout composition and to manifest "
            "verification, and is deliberately not described as prose. It is "
            "the same generalization `7cb25bc` began -- caller-supplied root, "
            "caller-supplied role vocabulary, no repository, stage or model "
            "name in the core -- carried one step further, and "
            "`test_the_root_is_named_here_and_only_here` still holds: the core "
            "names no `logs/` path. Introduced by `fa9fa9a` (the field and the "
            "composition) and `e89952b` (the verifier), both in the "
            "stage-first logs migration, and undeclared until now.",
     }),
    ("e7180a3239fe8b58132115d3676225d80ba7db44",
     "a session may declare no staged-role case",
     {
        "src/aadistill/runtime/pod_environment.py":
            "`ReadinessGroups.staged_role_nodeid` became `str | None`, and "
            "`evaluate_sweep` skips the check when it is None. Previously the "
            "field was mandatory, `outcomes.get(None, 'ABSENT')` could not "
            "match, and a session that stages no source-dependent case failed "
            "its own sweep with 11 passed / 0 failed. THIS IS A DECLARED "
            "SEMANTIC CHANGE to readiness evaluation and is deliberately not "
            "described as prose. It is not a relaxation: an ABSENT nodeid is "
            "still a finding, and only an explicit None is skipped, so a "
            "session that declares one must still satisfy it. Introduced by "
            "`a1daf34` and undeclared until now — which is why rounds 2 "
            "through 5 were failing this check at `6f9e739`, before the relay "
            "round below touched anything.",
     }),
    ("6f9e73928bcc919651889b458bb2884b6f9234e5",
     "a relayed document its writer rewrites in place",
     {
        "src/aadistill/infrastructure/log_relay.py":
            "`RelaySpec.whole_file`. A spec declaring it is read from offset "
            "ZERO every cycle — the persisted offset is ignored, not merely "
            "left unwritten — is written by temp file plus fsync plus "
            "`os.replace`, and is REFUSED rather than written when the chunk "
            "reaches `MAX_CHUNK_BYTES`, because a document truncated at the cap "
            "is corruption in the shape of success. THIS IS A DECLARED "
            "SEMANTIC CHANGE to relay transport, reachable only by a spec that "
            "opts in: every append-only stream takes the same path it always "
            "did, byte for byte, and `_append` is untouched. The failure it "
            "ends is a rewritten file relayed by byte offset, where `tail -c "
            "+N` splices the new document's tail onto the old document's head "
            "and nothing raises.",
        "src/aadistill/infrastructure/session_runner.py":
            "the evidence document's `RelaySpec` declares `whole_file=True`. "
            "One argument, and it is the whole point: the mechanism above is "
            "inert without a production caller. The run log and the status "
            "stream keep offset semantics. THIS IS A DECLARED SEMANTIC CHANGE "
            "to what the runner relays and how.",
        "src/aadistill/initialization/planning/search.py":
            "`SearchConfig.impl_profiles`, and `expansion_profiles` extracted "
            "to module level. A search may now restrict WHICH of its active "
            "calibration profiles a given implementation branches over, instead "
            "of every calibration-consuming operator branching over all of "
            "them; `_validate_impl_profiles` refuses a restriction naming an "
            "implementation the search cannot run, one declaring "
            "CalibrationNeed.NONE, an empty profile list, or a profile the "
            "search does not branch over. THIS IS A DECLARED SEMANTIC CHANGE to "
            "the reachable search space and is deliberately not described as "
            "prose. It is inert by default: `impl_profiles=None` yields the "
            "previous branching exactly, and `as_dict` OMITS the key when unset "
            "rather than emitting a null, so every recorded `config_hash` is "
            "still what this code computes. `expansion_profiles` also absorbed "
            "the `CalibrationNeed.NONE` single-offer rule that "
            "`_candidate_expansions` used to apply inline — same behaviour, one "
            "definition, so a cost model counting the space cannot disagree "
            "with the beam expanding it.",
     }),
    ("a6e8063bef05130693a6759df19fc2c0103ec7da",
     "a second experiment's readiness, and transport as infrastructure",
     {
        "src/aadistill/runtime/staging_contract.py":
            "`ignores_for_selection(selection, repo_root)`. The pod's blocking "
            "gate is `pytest tests/ $SESSION_TEST_IGNORES` and a session may "
            "only add flags, so running one preflight directory has to be "
            "expressed as a COMPLEMENT — and a hand-written complement fails "
            "UNSAFELY: a test directory added tomorrow says nothing about "
            "itself and joins the paid suite by default. Derived, the default "
            "for anything new is EXCLUDED. THIS IS A DECLARED SEMANTIC CHANGE, "
            "and it is an ADDITION: no existing caller's ignore list changes, "
            "because nothing called this before. It refuses rather than "
            "returning an empty tuple when the named selection is not a "
            "directory, since a complement derived from a missing selection "
            "would ignore the whole suite.",
        "src/aadistill/runtime/pod_environment.py":
            "`SweepContract`. `RecordContract` says what a readiness record "
            "looks like and `ReadinessGroups` says what a sweep should "
            "observe; this third type says how to DRIVE one — which launcher "
            "to load, which session id to derive the staged view under, which "
            "harness to digest, which record keys to write, and whether the "
            "experiment has a navigation pointer at all. THIS IS A DECLARED "
            "SEMANTIC CHANGE to readiness recording, and it is an ADDITION: "
            "`verify_record`, `evaluate_sweep`, `pod_test_environment_digest` "
            "and the lineage rule are untouched, and C1's record keys, schema, "
            "pointer path and prose are reproduced byte for byte by the "
            "contract it now declares. The recorder previously imported one "
            "experiment's harness digest at module level, so a second session "
            "could not have had a readiness record at all.",
        "src/aadistill/infrastructure/bundle_transport.py":
            "NEW FILE. The transport question — build the exact commit into a "
            "bundle, verify it, upload it, download what the pod would fetch, "
            "clone it, and require the checkout to be the exact session commit "
            "carrying the exact authorization bytes with the authorized "
            "executable digest — extracted from one experiment's copy into "
            "infrastructure, with the relay repository, the path prefix and the "
            "label supplied by the caller through `TransportSpec`. THIS IS A "
            "DECLARED SEMANTIC CHANGE by virtue of being new executable core; "
            "no existing caller is retargeted, and the older copy under "
            "`scripts/experiments/` is deliberately untouched because it "
            "belongs to a closed experiment's frozen executable set. Two "
            "behaviours differ from that copy, both refusals: an empty "
            "executable set is refused rather than digested (it would pass "
            "vacuously), and the digest formula is IMPORTED from "
            "`aadistill.governance.closure` rather than restated, so the "
            "round-trip and the closure cannot drift apart.",
     }),
    ("4de162ae11d9e4a3ed5f84a47c3d7215466c35e1",
     "the setup declaration becomes an execution contract",
     {
        "src/aadistill/runtime/setup_steps.py":
            "NEW FILE. The rule deciding which optional setup steps run: parse "
            "the declaration, answer one question about it, and exit 0 / 3 / 4 "
            "-- never 1 or 2, which an interpreter that cannot parse the file "
            "at all already uses -- so a shell `if` cannot read a crash as "
            "permission to skip everything. THIS IS A DECLARED SEMANTIC "
            "CHANGE by virtue "
            "of being new executable core, and it is what makes "
            "`SetupManifest.setup_markers` mean something: the field was "
            "declared by every session and read by NOTHING, so the shared setup "
            "script ran every section unconditionally and a session that "
            "omitted a marker got the step anyway. It knows no experiment, "
            "phase, model or step meaning -- the marker names are the session's "
            "vocabulary, so a future stage declaring its own needs no edit "
            "here.",
        "src/aadistill/infrastructure/session.py":
            "`SetupManifest.setup_markers_env()` and `SUBSTRATE_MARKERS`, plus "
            "`SESSION_SETUP_MARKERS` in `setup_environment` and "
            "`setup_markers` in the session record. THIS IS A DECLARED "
            "SEMANTIC CHANGE to what reaches setup: the shell now runs an "
            "optional section only when the declaration names its marker, so a "
            "field that described what would happen now decides it. It is "
            "inert for every session that declares the full set -- which every "
            "session but the closed Phase-A launcher does, audited in "
            "`scripts/stages/stage-1/phase_c2/tests/test_phase_c2_setup_contract.py` -- and it REFUSES a "
            "declaration that omits the substrate rather than silently "
            "accepting a setup nobody runs.",
     }),
    ("5b0396c7f8d4613a92d6b5d0d6fdb0d7a64cf878",
     "a stream-less session's teardown route, after attempt 3",
     {
        "src/aadistill/infrastructure/session_runner.py":
            "`streams_at_risk(manifest, declared_streams)`, extracted from the "
            "inline expression `collect_and_teardown` passed to "
            "`evaluate_teardown` and given one new answer. THIS IS A DECLARED "
            "SEMANTIC CHANGE to which teardown route a failed session takes. "
            "Previously: manifest present -> its marker failures plus its "
            "still-being-written entries; manifest absent -> `None`, the "
            "strict rule, which DEMANDS that the caller name the streams it is "
            "truncating. A session that declares no event streams can never "
            "satisfy that demand, so C2 attempt 3 -- whose failure spec was "
            "unloadable, leaving no manifest -- raised `ArtifactError` in the "
            "middle of teardown and reported it in place of the real failure "
            "one layer down. Now the absent-manifest case asks the SPEC: no "
            "declared streams means none to truncate, which is evidence rather "
            "than an assumption, and the gate's recorded-loss route applies. "
            "`None` is kept for the only genuinely uninformed case -- streams "
            "declared AND no manifest -- and "
            "`scripts/stages/stage-1/phase_c2/tests/test_phase_c2_collection_and_profiles.py` holds that "
            "mutation. Extracted rather than left inline because a branch "
            "reachable only from a pod whose collector failed is a branch no "
            "`$0` check can execute; as a function it is four unit tests.",
     }),
    ("7b376424f45924b8745184b4bc9bf98fe5463d4b",
     "where the search spends its time, measured on an L40S",
     {
        "src/aadistill/initialization/statistics/contribution.py":
            "`_reduce_on_device(device)`, float64 accumulators that stay on "
            "the accelerator through `distortion()`'s chunk loop with one "
            "`.tolist()` at the end, and a new `forward_kl_mean(ref, abl, *, "
            "chunk=512)`. THIS IS A DECLARED SEMANTIC CHANGE to the search's "
            "numerics and NOT an optimization that leaves the arithmetic "
            "alone: the summation order is the same, but the chunk partials "
            "are now added in device float64 rather than host float64, so the "
            "six quantities move. Calling it a refactor would be the misreport "
            "this file exists to catch. It is admissible because the movement "
            "was MEASURED rather than argued -- worst relative drift "
            "3.03e-05 on the real pinned teacher, 257x below the smallest "
            "decision threshold the search is known to use (0.007782) and just "
            "under float32's own `sqrt(V)*eps` floor of 4.65e-05 for a "
            "151936-class vocabulary, with item ordering identical and top-1"
            " agreement exact. Equivalence of the DECISIONS is the claim; "
            "equality of the digits is not, and no bound below that floor "
            "could have been met by any implementation. The saving is the "
            "`.float().cpu()` transfer of two `[T, ~152k]` tensors per item: "
            "76.0x on the reduction, from "
            "`logs/stages/stage-1/phase_c2/validations/full-search-performance/"
            "v1/closeout.json`.",
        "src/aadistill/initialization/planning/metrics.py":
            "`StateEvaluator` no longer calls `.float().cpu()` on the two "
            "logit tensors; targets and tag masks are moved to the reference's "
            "device instead. THIS IS A DECLARED SEMANTIC CHANGE, and it is "
            "the one that realises the saving above -- the reduction could "
            "stay on the card and still be handed host tensors by its only "
            "production caller, which is exactly what subrun p1 accidentally "
            "measured and reported as 1.01x.",
        "src/aadistill/initialization/operators/depth.py":
            "`memory_snapshot(device)` -- driver free/total, allocator "
            "allocated/reserved, and the two derived quantities "
            "`reclaimable_by_empty_cache_gib` and `unaccounted_gib` -- taken "
            "before the reference cache's availability probe and carried into "
            "`decision()[\"memory_at_admission\"]`; and the candidate scoring "
            "loop now calls `forward_kl_mean` instead of building targets and "
            "reducing all six quantities. THIS IS A DECLARED SEMANTIC CHANGE "
            "to what DEPTH computes per candidate: five of the six quantities "
            "were computed and discarded, and the greedy rule reads forward KL "
            "only. Measured at 1.10x with both sides device-resident, removal "
            "order `[17, 18]` identical in three independent measurements. The "
            "snapshot is instrumentation and changes no behaviour -- it was "
            "added to test whether allocator hoarding explains the historical "
            "2.6-GiB-free observations, and it REFUTED that: 0.013 GiB "
            "reclaimable on a card holding only the teacher, cache admitting "
            "67/67. Nothing was flushed and no saving is claimed from it.",
     }),
    #: TWO ROUNDS THAT NEVER DECLARED THEMSELVES, found by this check when a
    #: later round ran it from an older base. Both landed while the replay
    #: campaign was relaunching attempt after attempt, both edited the shared
    #: runner, and neither appended an entry here — which is the exact shape
    #: this file exists to catch, just with the delay that comes of only ever
    #: reading the newest base. The tip is the commit both rounds started from.
    ("56fed7a83b8a62149fc7d39f9c2c9f4bb42eabd5",
     "--dry-run, and securing a unit of work when it finishes (late declaration)",
     {
        "src/aadistill/infrastructure/session_runner.py":
            "TWO DECLARED SEMANTIC CHANGES, from 09e2ab59 and 8e02f025. "
            "(1) `run()` consults `getattr(self.a, \"dry_run\", False)` after "
            "the prechecks and returns before `create()`, recording "
            "`DRY_RUN_GATES_PASSED` and `provider_resource_created: False`. "
            "Several launchers advertised the flag as \"run every $0 gate and "
            "stop before provider creation\" while nothing consulted it, so a "
            "dry run whose gates all passed created a real pod and billed for "
            "it; the flag was only ever safe because some gate happened to "
            "refuse first. `getattr` because a launcher without the flag must "
            "keep behaving exactly as before. (2) the poll loop calls "
            "`spec.artifacts.on_poll(self.context())` once per iteration inside "
            "`try/except Exception`, appending failures to `on_poll_errors`. "
            "The broad catch is deliberate and is the point: a durability "
            "convenience that can kill a paid session is worse than none.",
        "src/aadistill/infrastructure/session.py":
            "`ArtifactPolicy.on_poll`, an optional `Callable[[SessionContext], "
            "None] | None = None`. THIS IS A DECLARED SEMANTIC CHANGE to the "
            "policy's shape, though not to any existing session's behaviour: "
            "the default is `None` and a policy that does not set it runs "
            "exactly as before. It exists because AGENTS.md requires a "
            "finished unit of work to survive a LATER stage's failure, and a "
            "collector that only runs at closeout cannot honour that when the "
            "pod dies — a replay lost two verified checkpoints that way.",
     }),
    ("c87f8767a5a006796d68daaf42b7e6ca8e9731e7",
     "one identity construction for a transferred checkpoint",
     {
        "src/aadistill/runtime/leaf_durability.py":
            "`identify_for_transfer(directory, *, adapter, arch_signature, "
            "num_parameters)` extracted, and `verify_transferred_leaf` now "
            "calls it instead of rebuilding the identity inline. THIS IS A "
            "DECLARED SEMANTIC CHANGE, and a deliberately small one: the "
            "arithmetic is byte-for-byte the code that was already there, "
            "moved so that the SENDER and the RECEIVER compute identity by one "
            "construction rather than two. `artifact_digest` covers "
            "`tokenizer_sha256`, so a sender recording `None` while the "
            "receiver hashed the tokenizer files that arrived would mismatch "
            "on every transfer of a checkpoint carrying a tokenizer -- a "
            "disagreement about bookkeeping, reported as corruption. The "
            "return value additionally carries `config_sha256`, "
            "`arch_signature`, `num_parameters` and a THREE-VALUED "
            "`config_matched` (None when the record predates the field, so "
            "'not recorded' and 'did not match' stay distinct); no existing "
            "key changed meaning and every existing caller reads the same "
            "flags it read before.",
     }),
    ("dbf71be578fc221ce554b21efd16cc30d3fe2732",
     "the storage derivation, after attempt5 ran out of disk",
     {
        "src/aadistill/runtime/cost.py":
            "a generic storage model: `BYTES_PER_PARAM` covering both the "
            "short and the TORCH dtype spellings real configs are written in, "
            "`bytes_per_param` which RAISES on an unknown name rather than "
            "defaulting, `CheckpointFootprint`, `training_working_set_bytes`, "
            "`ResidencyUnit`, `peak_local_residency_bytes` and "
            "`durable_backend_bytes`. THIS IS A DECLARED SEMANTIC CHANGE, and "
            "it is additive: every existing caller of `checkpoint_bytes` is "
            "untouched and its bf16 default still applies to whoever relied "
            "on it. Every dtype is an ARGUMENT -- no parameter count, model "
            "family or experiment name is encoded, and a test asserts that. "
            "It exists because `behavioural.storage_requirement` charged a "
            "trained probe at the size of the bf16 leaf it started from while "
            "the recipe declares `dtype: float32`, so every retained probe "
            "was charged at half its real size and attempt5's trainer hit "
            "`No space left on device` writing probe 11 of 12. Separating "
            "`peak_local_residency_bytes` from `durable_backend_bytes` is the "
            "second half: container storage and durable capacity were one "
            "quantity, so bytes that must merely survive teardown were "
            "charged to the pod's own disk.",
     }),
    ("b46d10fad973f969e936ba971fc2531e87283619",
     "a durable object store with no vendor in it",
     {
        "src/aadistill/runtime/durable_store.py":
            "NEW MODULE. A generic durable object-store interface -- the "
            "`DurableStore` protocol of four methods, `TransferRecord`, and "
            "`upload_checkpoint` / `restore_checkpoint` which compose a "
            "transport with `identify_for_transfer` and "
            "`verify_transferred_leaf`. THIS IS A DECLARED SEMANTIC ADDITION "
            "to the shared runtime and it has no caller yet: wiring it into "
            "the behavioural launcher needs a backend that does not exist. Its "
            "purpose is that identity cannot be skipped -- upload records the "
            "source identity with the object, restore re-identifies from the "
            "ARRIVED bytes and refuses a mismatch, leaving the arrival in "
            "place as evidence about the transport. It names no provider, "
            "protocol, bucket, region, endpoint, experiment, model family or "
            "parameter count, and tests assert each; backends live in the "
            "application layer where a vendor and a credential belong. It "
            "exists because the transport that pushes multi-GiB objects from a "
            "dev box to an already-billing machine charges the slow leg at the "
            "accelerator's rate, which priced one continuation above a fresh "
            "session.",
     }),
    ("8966ae12cd5f898928b2df443601a8936e03ba1e",
     "a session may attach a volume the provider already holds",
     {
        "src/aadistill/infrastructure/session_runner.py":
            "DECLARED SEMANTIC CHANGE, additive and optional. `create` now "
            "splices `attached_volume()` where it used to hardcode "
            "`--volume-in-gb 0`, so a session can attach a provider network "
            "volume that already holds bytes it needs, at a mount path it "
            "names, in the datacenter the volume lives in. A launcher that "
            "defines none of `--network-volume-id`, `--volume-mount-path` or "
            "`--data-center-ids` produces the identical command line it "
            "produced before -- which is why they are read with `getattr`: "
            "attaching nothing is the status quo for every existing launcher "
            "and must not become something they opt out of. A volume named "
            "without a mount path RAISES, because the provider's default is "
            "`/workspace`, this project's checkout root, and mounting shared "
            "network storage over a session's working tree is not a thing to "
            "discover from a running pod. No provider, volume id, datacenter, "
            "experiment or campaign is encoded here; all four are arguments. "
            "It exists because the C2 behavioural continuation had to put "
            "22.2 GiB of completed probes on each replacement pod, the "
            "launcher host's uplink is ~0.5 MB/s, and copying them during the "
            "session charged ~9 hours of L40S time per attempt. Written once "
            "to a volume at CPU prices, they are simply present when the pod "
            "boots. THE OBJECT-STORE ROUTE DECLARED IN THE PREVIOUS ROUND WAS "
            "SUPERSEDED BEFORE IT RAN -- every S3-compatible backend reachable "
            "from here needs an account this environment cannot create, and "
            "`runtime/durable_store.py` still has no production caller.",
     }),
    ("d7dbf1ad78acb584bb28715f7e4b292dbdccadba",
     "the protocol-field admission rule, and ownership of a blocked teardown",
     {
        "src/aadistill/evaluation/protocol_field.py":
            "NEW MODULE. The admission rule that refuses a pooled or paired "
            "field unless every member establishes ONE compatible measurement "
            "protocol: battery, scoring-contract and metric-contract identity "
            "by equality, and the generation protocol through "
            "`generation_compat`'s `require_comparable` rather than by "
            "fingerprint equality, because that rule already owns whether two "
            "runtimes are comparable and deliberately demotes the NVIDIA "
            "driver patch. THIS IS A DECLARED SEMANTIC CHANGE by virtue of "
            "being new executable core. It FAILS CLOSED in three directions -- "
            "identities that differ, identities that are absent, and a "
            "generation protocol that differs but cannot be judged because the "
            "expanded protocol and runtime blocks were never recorded -- "
            "because 'not shown to be comparable' is not 'comparable'. It "
            "names no experiment, arm, battery, stage or seed: the keys are "
            "opaque, the field's name is a caller argument, and two tests "
            "assert both the source and the BASENAME are free of this "
            "project's experiment tokens. It sits beside `paired_stats`, the "
            "arithmetic it guards. One application caller exists, a thin "
            "wrapper that only translates the error type; the reason the rule "
            "was paid for is in `docs/maintenance/core-provenance.md`.",
        "src/aadistill/infrastructure/session_runner.py":
            "`verify_watchdog_owns_pod`, and the blocked-teardown branch of "
            "`collect_and_teardown` now acting on it. THIS IS A DECLARED "
            "SEMANTIC CHANGE to provider ownership: the branch previously "
            "asserted 'the watchdog remains the backstop' and checked "
            "nothing, and a blocked artifact gate therefore returned leaving a "
            "pod that nothing was known to be watching. Ownership now requires "
            "all three of a live pid, a watchdog launched for THIS pod, and a "
            "`/proc/<pid>/cmdline` naming both -- the third because pids are "
            "reused and a recycled pid answers `kill(pid, 0)` identically. "
            "Owned is UNCHANGED behaviour (retain for evidence); unowned now "
            "tears the resource down. The watchdog pid is captured at launch "
            "and read defensively, so a spawn object without a readable pid "
            "degrades to 'ownership cannot be established' instead of raising "
            "immediately after a pod starts billing.",
     }),
    ("ab53ba1422afd6324efb4964e129dfabb581dd10",
     "operators organised by topology, and calibration forwards micro-batched",
     {
        "src/aadistill/initialization/calibration/batching.py":
            "NEW. The one place a sequence of calibration items becomes padded "
            "micro-batches and per-item results come back out: right padding so "
            "real tokens keep the position index they occupy alone, an explicit "
            "attention_mask, true per-row lengths, and `split_predictions` / "
            "`valid_tokens` to undo the padding. Batch size is configuration-"
            "driven with a stated default and 1 is the reference path. Family-, "
            "operator- and stage-neutral.",
        "src/aadistill/initialization/statistics/collect.py":
            "`process_batch` beside `process`, and ONE accumulation rule serving "
            "both: residual moments, FFN moments and the token histogram now "
            "reduce over a valid-position mask. Padded positions reach no "
            "accumulator. `process` is implemented as a one-row batch and its "
            "numbers are bit-identical -- the mask is skipped entirely when "
            "nothing is padded, so the reference path performs the operations it "
            "always did.",
        "src/aadistill/initialization/operators/_common.py":
            "`collect_activation_stats` gained `batch_size`/`pad_id` and accepts "
            "items as well as bare id tensors, so FFN, RESIDUAL_WIDTH and "
            "COMPOSITE_STAGE1 share one batched forward loop instead of three. "
            "`head_rows` LEFT for `attention/gqa/_common.py`: concatenated-per-"
            "head row arithmetic is a GQA fact, not a kind-neutral one.",
        "src/aadistill/initialization/planning/search.py":
            "`OperatorStep.config_hash` now also excludes "
            "`calibration_micro_batch_size`. That hash feeds `compute_state_id`, "
            "so leaving the key in would make a state id depend on the hardware "
            "a run happened to fit. Inert on every existing record -- no current "
            "path puts the key in `operator_config`, so the hashed dict is empty "
            "before and after.",
        "src/aadistill/initialization/operators/__init__.py":
            "re-exports follow the new module paths; no behaviour.",
        "src/aadistill/initialization/operators/register.py":
            "imports follow the new module paths. Registration stays explicit "
            "and `attention.activation_importance_v1` stays out of "
            "`BUILTIN_OPERATORS`.",
        "src/aadistill/initialization/operators/attention/__init__.py":
            "NEW package. Names only; registers nothing.",
        "src/aadistill/initialization/operators/attention/gqa/__init__.py":
            "NEW package. Names only; registers nothing.",
        "src/aadistill/initialization/operators/attention/gqa/_common.py":
            "NEW. The grouped-head selection topology every GQA algorithm "
            "shares, moved here unchanged from the operator and the kind-neutral "
            "_common: `head_rows`, the `q`/`attn_out` role resolution, "
            "`select_q_heads_by_score`, and the MHA/divisibility applicability "
            "rule now named once instead of restated per operator.",
        "src/aadistill/initialization/operators/attention/gqa/_statistics.py":
            "MOVED from `statistics/attention.py` -- the per-query-head second "
            "moment is a GQA sufficient statistic, not a universal one. Gained "
            "`process_batch` and a valid-position mask so padding cannot inflate "
            "`M_h` or `attn_token_count`.",
        "src/aadistill/initialization/operators/attention/gqa/activation_importance.py":
            "MOVED from `operators/attention_activation.py`. impl_id, kind, "
            "version, capabilities, calibration need and selection semantics "
            "unchanged; the statistics pass is micro-batched and the topology "
            "helpers are imported rather than defined here.",
        "src/aadistill/initialization/operators/attention/gqa/weight_proxy.py":
            "MOVED from `operators/attention.py`. Weight-only, runs no forward; "
            "only its `head_rows` import moved.",
        "src/aadistill/initialization/operators/ffn/__init__.py":
            "NEW package. Names only; registers nothing.",
        "src/aadistill/initialization/operators/ffn/dense/__init__.py":
            "NEW package. Names only; registers nothing.",
        "src/aadistill/initialization/operators/ffn/dense/activation_importance.py":
            "MOVED from `operators/ffn.py`; resolves and passes a micro-batch "
            "size. Selection unchanged.",
        "src/aadistill/initialization/operators/width/__init__.py":
            "NEW package. Names only; registers nothing.",
        "src/aadistill/initialization/operators/width/residual/__init__.py":
            "NEW package. Names only; registers nothing.",
        "src/aadistill/initialization/operators/width/residual/global_pca.py":
            "MOVED from `operators/width.py`; resolves and passes a micro-batch "
            "size. Kind stays RESIDUAL_WIDTH and impl_id stays "
            "`width.global_pca_v0`.",
        "src/aadistill/initialization/operators/depth/__init__.py":
            "NEW package. Names only; registers nothing.",
        "src/aadistill/initialization/operators/depth/_common.py":
            "NEW. `DEPTH_FIELD` and `_build_child_with_layers`, which both DEPTH "
            "algorithms share. No topology level under DEPTH: removing a decoder "
            "block is the same operation whatever is inside it.",
        "src/aadistill/initialization/operators/depth/positional.py":
            "SPLIT out of `operators/depth.py` unchanged. Takes no measurement "
            "and runs no forward.",
        "src/aadistill/initialization/operators/depth/causal_kl_greedy.py":
            "SPLIT out of `operators/depth.py`, and the one operator whose "
            "forwards are micro-batched: `_forward_logits_batch` and "
            "`_ReferenceLogits.get_batch`. THE SCORE IS UNCHANGED -- one "
            "`forward_kl_mean` per ORIGINAL item over its own prediction "
            "positions with the same chunk boundaries, then the same subtype mean "
            "and the same domain balance. A cached reference is CLONED off the "
            "padded block so the cache's own byte budget still describes what is "
            "resident. Telemetry gained `ablated_items` beside `ablated_forwards`, "
            "which now counts forwards rather than items.",
        "src/aadistill/initialization/operators/composite/__init__.py":
            "NEW package. Names only; registers nothing.",
        "src/aadistill/initialization/operators/composite/stage1_sandwich.py":
            "MOVED from `operators/composite.py`; reads the micro-batch size "
            "from `ctx.execution`. The monolithic recipe itself is untouched.",
        "src/aadistill/initialization/execution.py":
            "NEW. `ExecutionConfig` — HOW an operator runs, structurally "
            "separated from the `config` mapping that is hashed into "
            "`OperatorStep.config_hash` and therefore into the state id. Batch "
            "size lives here so it CANNOT fork a scientific identity; the "
            "alternative, excluding a key by name when hashing, would make the "
            "exclusion list the real definition of 'scientific' and would fork "
            "every state id the first time someone forgot to extend it.",
        "src/aadistill/initialization/operators/base.py":
            "`OperatorContext` gained `execution: ExecutionConfig`, defaulting "
            "to the shared default. Additive: every existing construction "
            "behaves exactly as before, and the field is deliberately not "
            "readable from `OperatorStep.identity()`.",
        "src/aadistill/initialization/planning/fixed_path.py":
            "`materialize_fixed_path`, `materialize_fixed_path_suffix` and the "
            "shared step loop take `execution` and pass it into the context — "
            "the same runtime-only treatment `deadline` already had. No "
            "operator ordering, gating, identity or artifact behaviour moves. "
            "NOTE: this file is on the HISTORICAL CUDA surface; that validation "
            "is not repointed at this change and a new one is owed.",
     }),
    ("6a349e03630d6d01f4a4010cc0e9086a11fa4a25",
     "one shared masked batched per-item KL reduction",
     {
        "src/aadistill/initialization/statistics/contribution.py":
            "NEW `forward_kl_mean_batch(ref, abl, prediction_mask, chunk=512) "
            "-> [B]`: the shared masked batched per-item forward-KL reduction "
            "every initialization causal operator is to use. ONE mean per row "
            "over that row's OWN valid positions -- deliberately NOT "
            "`(kl*mask).sum()/mask.sum()`, which is a token-weighted batch mean "
            "and would hand a 1000-position item ten times the influence of a "
            "100-position one. `forward_kl_mean`'s numerical contract carries "
            "over unchanged (float32 log_softmax, chunks along the SEQUENCE-"
            "POSITION axis at the same boundaries, float32 per-chunk reduction, "
            "float64 accumulation, accumulators where the logits are); the "
            "float64 accumulator is [B] so no two items meet before their means "
            "are formed. `forward_kl_mean` and `distortion` are UNCHANGED and "
            "remain the scalar oracles.",
        "src/aadistill/initialization/operators/depth/causal_kl_greedy.py":
            "the batch>1 hot path keeps `[B, T_pred, V]` through to the reducer "
            "instead of splitting into B tensors and looping. "
            "`_forward_logit_block` returns the block; "
            "`_ReferenceLogits.reference_block` makes the reference forward's "
            "COMPOSITION independent of cache state -- a partially cached batch "
            "now forwards the WHOLE canonical batch rather than a sub-batch of "
            "the missing rows, so batch width and position alignment no longer "
            "depend on how much memory was free. A cached row is cloned as its "
            "valid prediction slice only, so the cache budget still describes "
            "what is resident. Estimand, subtype mean and domain balance are "
            "untouched; batch_size=1 still takes the per-item reference path.",
        "src/aadistill/initialization/statistics/collect.py":
            "`ActivationStatsCollector` no longer walks `model.model.layers` or "
            "`layer.mlp.down_proj`. It takes the ordered FFN-output projections "
            "from its caller, as the attention collector already did, and the "
            "adapter resolves them BY ROLE. Same statistics, same numbers; the "
            "family knowledge moves to where a new architecture would add it.",
        "src/aadistill/initialization/adapters/qwen3.py":
            "`stats_collector` resolves `stream_out_projections(block)['ffn_out']` "
            "per block and hands the list to the collector. NOTE: on the "
            "HISTORICAL CUDA surface; that validation is not repointed and the "
            "new one is owed.",
        "src/aadistill/initialization/operators/composite/stage1_sandwich.py":
            "the trace distinguishes statistics SUPPLIED by the caller from "
            "statistics this invocation COLLECTED, and reports "
            "`micro_batch_size: None` in the supplied case -- a batch size for a "
            "pass that never ran would describe work the operator did not do.",
        "src/aadistill/runtime/cost.py":
            "`operator_cost` prices `plan.forward_passes` GENERICALLY instead of "
            "only for the one operator named by id, and the forward and "
            "statistics arms became ADDITIVE rather than alternatives. THIS IS A "
            "DECLARED SEMANTIC CHANGE to estimated cost. It moves no existing "
            "number: `depth.causal_kl_greedy_v1` keeps its own earlier branch "
            "unchanged, and every other shipped operator declares zero forwards "
            "and zero stats -- both asserted by walking the live registry in "
            "tests/runtime/test_forward_pass_pricing.py. What changes is that "
            "the NEXT forward-heavy operator prices above zero instead of free.",
        "src/aadistill/initialization/planning/fixed_path.py":
            "`FixedPathStep` gained an optional `config` mapping, merged over "
            "the executor-derived operator config for that step alone. THIS IS A "
            "DECLARED SEMANTIC CHANGE to step identity: a step carrying a config "
            "serializes it, so its `spec_hash` and `compute_state_id` differ "
            "from the same step without one. It is additive -- `as_dict()` omits "
            "the key entirely when the config is empty, so every historical "
            "path serializes to the bytes it always did, pinned by a frozen "
            "serialization test. The field exists so one step's protocol (the "
            "pilot's calibration forward batch size) is part of what its "
            "identity commits to, rather than an invisible runtime flag.",
     }),
    ("2998313dfa372f840595e7f87b5587e3c89334d3",
     "a step config that cannot rewrite the run it executes in",
     {
        "src/aadistill/initialization/planning/fixed_path.py":
            "two corrections to the config field declared by the round above, "
            "both narrowings. (a) `step_operator_config` now FAILS CLOSED on "
            "`EXECUTOR_DERIVED_CONFIG_KEYS`: a step declaring "
            "`n_calibration_items` raises `FixedPathError` instead of "
            "overriding it. That key is `len(ctx.calibration_items)`, not "
            "operator policy, and the previous last-writer-wins merge let a "
            "step be PLANNED against a corpus it would not EXECUTE against -- "
            "the plan being what the cost model and the reachability check "
            "read. (b) `__post_init__` canonicalises `config` to a key-sorted "
            "`MappingProxyType` and `as_dict()` copies out, so a frozen "
            "dataclass holding a live dict can no longer have its identity "
            "moved by the caller afterwards. THIS IS A DECLARED SEMANTIC "
            "CHANGE: one previously-accepted input is now refused, and config "
            "key order no longer reaches the hash. No existing step declares a "
            "config, so no historical identity moves. (c) "
            "`SELECTION_ARTIFACTS` gained `causal_head_evidence`, so an "
            "operator's scoring LANDSCAPE — per-item KLs, aggregate head "
            "scores, per-GQA-group cutoffs — reaches the persisted "
            "`StepResult` instead of being discarded at the executor "
            "boundary. Additive and presence-filtered: an operator that does "
            "not produce the key serializes exactly as before, which is every "
            "historical one.",
        "src/aadistill/initialization/calibration/packing.py":
            "NEW MODULE: named deterministic packing policies. THIS IS A "
            "DECLARED SEMANTIC CHANGE by construction -- new executable core "
            "is semantic whatever it contains. `pack(lengths, batch_size, "
            "packing)` is pure integer work returning groups of ORIGINAL "
            "indices, so a protocol's padding cost is a $0 fact derived from "
            "the frozen mixture rather than a number a pod discovers. "
            "`length_sorted_v1` sorts by (length ascending, original index "
            "ascending) and splits contiguously. "
            "`micro_batches`'s DEFAULT IS UNCHANGED and still never sorts -- "
            "asserted by a test -- so nothing that does not ask for a policy "
            "behaves differently. It forwards on the calibration mixture, so "
            "it joins CURRENT_CUDA_SURFACE and owes the new validation.",
        "src/aadistill/initialization/operators/attention/gqa/causal_kl.py":
            "THIS IS A DECLARED SEMANTIC CHANGE, in three parts. (a) The "
            "scoring loop is extracted as `score_heads`, so a throughput "
            "screen measures the function the operator calls rather than a "
            "copy of it; its `layers` argument restricts which blocks are "
            "ablated and exists ONLY for timing -- `apply` never passes it, "
            "and a partial landscape is refused at aggregation. (b) The "
            "operator binds a SECOND identity-bearing config key, "
            "`calibration_batch_packing`: B2-consecutive and B2-length-sorted "
            "run the same forwards over the same items and can select "
            "different heads, so a config binding only the batch size would "
            "give two protocols one state id. (c) THE AGGREGATION NOW WALKS "
            "THE FROZEN MIXTURE ORDER. It previously appended per-item KLs in "
            "group execution order; under a reordering packing that would "
            "move batch composition AND float summation order together, and "
            "neither effect could be attributed. Values are written by "
            "original index and the subtype buckets are built from "
            "`enumerate(items)`. For every existing protocol -- every "
            "consecutive-order run -- execution order IS mixture order, so no "
            "historical number moves.",
        "src/aadistill/initialization/operators/attention/gqa/causal_kl.py":
            "NEW MODULE: `attention.causal_kl_v1`, the C3 candidate. THIS IS A "
            "DECLARED SEMANTIC CHANGE by construction -- new executable core is "
            "semantic whatever it contains. It scores each query head by "
            "one-shot causal ablation (forward KL of the parent against the "
            "parent with that head's o_proj column block zeroed), aggregated "
            "domain-balanced exactly as DEPTH aggregates, then keeps the "
            "top-scoring heads per GQA group through the shared selection "
            "topology. One shot, not greedy: no rescoring after a removal. "
            "It moves nothing that already existed -- it is a NEW module "
            "precisely so that adding it edits no file a frozen source set "
            "pins, it is absent from `BUILTIN_OPERATORS`, importing it "
            "registers nothing, and no C1 entry point reaches it (the "
            "regenerated closure still names 105 files and does not include "
            "it). ALONE among the operators it reads its calibration forward "
            "batch size from its own hashed step config rather than from "
            "`ctx.execution`, because padded batching is measured to move this "
            "family of decisions and so belongs in the identity. "
            "NOT YET CUDA-VALIDATED: it runs forwards on the calibration "
            "mixture, so it joins `CURRENT_CUDA_SURFACE` and owes the new "
            "validation rather than claiming cover from the 2026-09-10 one.",
     }),
    ("dead70043922ae668965af78f13a1fbfcf023529",
     "asking the durable backend whether it has room, before spending",
     {
        "src/aadistill/runtime/hub_capacity.py":
            "NEW FILE, and additive: nothing imported it before. It asks the "
            "git-LFS batch endpoint whether an upload of given sizes would be "
            "accepted, which the endpoint answers from quota BEFORE any bytes "
            "move -- so it costs seconds, transfers nothing and stores "
            "nothing. It exists because AGENTS.md P8.2.1 requires confirming "
            "a durable large-artifact backend has ROOM before a long run, and "
            "twice it was not confirmed: C1 attempt 18 lost six 2.22 GiB "
            "probes and C3 attempt66 lost nine, both to "
            "`Private repository storage limit reached`, with the durability "
            "mechanism behaving perfectly and having nowhere to write. NO "
            "CUDA SURFACE IS TOUCHED: it imports `requests` and `secrets`, "
            "runs on the launcher host before a pod exists, and is never "
            "imported by any initialization, operator, training or evaluation "
            "path. It names no experiment, no artifact count and no "
            "threshold -- the caller owns the sizes and the decision, which "
            "is why the C3-specific gate and its measured per-probe byte "
            "count live in the launcher instead.",
     }),
    ("b0bd14929892391152375de309a1741dfdfc5f4a",
     "A-bsz3: the batching protocol as an execution knob, not an operator",
     {
        "src/aadistill/initialization/execution.py":
            "ADDITIVE: `ExecutionConfig` gains `calibration_batch_packing`, "
            "defaulting to `original_order_v1`, plus validation against "
            "`PACKING_POLICIES` and the field in `as_trace()`. This is the "
            "second knob the module's own docstring promised -- 'a field here "
            "and nothing at all in the hashing path' -- and the boundary is "
            "unchanged: nothing about identity moves, and a test asserts the "
            "packing reaches neither `ctx.config` nor `OperatorStep.identity()`. "
            "NO CUDA SURFACE: the dataclass holds two scalars and imports only "
            "the packing policy names.",
        "src/aadistill/initialization/operators/attention/gqa/activation_importance.py":
            "SEMANTIC, and deliberately narrow. The operator now routes through "
            "`packed_batches` and honours the packing policy; the REFERENCE "
            "PATH is guarded by an explicit `batch_size <= 1 and packing == "
            "ORIGINAL_ORDER_V1`, which is exactly the loop this operator has "
            "always run, so the frozen C1 selection is reproduced by "
            "construction rather than by tolerance. `bsz>1 + original_order` is "
            "also unchanged, because `packed_batches` yields what "
            "`micro_batches` yields row for row at that policy. A non-default "
            "packing is therefore never silently ignored. Also traces "
            "`calibration_batch_packing`, `reference_path`, "
            "`kept_q_heads_per_layer` and `selection_margin_per_layer` -- all "
            "evidence, none of it read by `OperatorStep.identity()`. ON THE "
            "CURRENT CUDA SURFACE: it runs calibration forwards, so it owes the "
            "new validation and claims no cover from the 2026-09-10 one.",
        "src/aadistill/initialization/operators/attention/gqa/_common.py":
            "ADDITIVE: `selection_margins` returns, per GQA group, the gap "
            "between the last kept head and the first dropped one. A pure "
            "function of a score vector -- no tensors created, no device, no "
            "model -- and no existing function is touched. It exists because "
            "scores alone cannot say whether two protocols that disagree about "
            "a selection tipped a near-tie or genuinely rank heads differently.",
        "src/aadistill/governance/grant.py":
            "ADDITIVE: `refuse_a_future_dated_grant` refuses a grant dated "
            "after today UTC. C2-behavioural's attempt3 carried a "
            "local-timezone date in a UTC field and nothing detected it because "
            "nothing read it; that issuer gained an inline check and C3's never "
            "did. Experiment-agnostic here so later phases share one owner. "
            "NO CUDA SURFACE: one date comparison.",
     }),
    ("ab4f32ed4d8cb77014f1e1fd0acde83ee73d8d8a",
     "the structural record the shortened A-bsz3 study reads",
     {
        "src/aadistill/initialization/operators/attention/gqa/activation_importance.py":
            "ADDITIVE EVIDENCE, and a timer. THIS IS A DECLARED SEMANTIC "
            "CHANGE because the executable shape moves, but nothing it adds "
            "is read by `OperatorStep.identity()` -- the artifact digest is "
            "taken from the written bytes, so no selection, no score and no "
            "identity can move. Four additions, each because the shortened "
            "A-bsz3 design asks for a quantity the operator did not emit. "
            "(a) `head_scores_per_layer`: the per-head score vector, which is "
            "what a rank correlation needs and what the kept-head counts "
            "cannot reach -- two protocols can differ in every score and "
            "agree on every selection. (b) `physical_forward_invocations`, "
            "`executed_positions`, `valid_positions` and `padded_positions`, "
            "COUNTED BY THE LOOP AS IT RAN rather than re-derived from the "
            "item lengths: `padding_profile` predicts the same three before "
            "any pod exists, and a trace that restated that prediction could "
            "never contradict it. The loop's `valid_positions` and the "
            "collector's independent `calibration_tokens` give a masking "
            "invariant a consumer can check instead of trusting. (c) "
            "`scorer_seconds`: the statistics pass alone, CUDA-synchronized "
            "at both ends, on the same `time.monotonic` clock `causal_kl` "
            "reports. The comparison is a ratio of wall clocks and the "
            "checkpoint write that surrounds the pass is identical under "
            "either protocol, so timing the suffix instead would dilute the "
            "ratio toward 1 by exactly the write. (d) a module-local "
            "`_cuda_sync`, deliberately NOT imported from `causal_kl`: this "
            "module's claim is that A-bsz3 shares no code with the C3 "
            "candidate, and two lines are not worth falsifying it. ON THE "
            "CURRENT CUDA SURFACE already; it owes the same pending "
            "validation and claims no new cover.",
     }),
    ("fe2db4c8ffed3713b857a8cbdc7e3a9218fefa7d",
     "the same-failure rule, enforced where a resource is created",
     {
        "src/aadistill/infrastructure/failure_signature.py":
            "NEW MODULE, and NO CUDA SURFACE: it compiles regular "
            "expressions and compares strings. It normalizes a paid attempt's "
            "failure to `CLASS:token` so that two attempts can be asked "
            "whether they failed the SAME way -- the question A3 answered "
            "twenty-one times with twenty-one pods. The token is kept "
            "deliberately: collapsing every `${VAR:?}` refusal into one class "
            "would make fixing `SESSION_FROZEN_EXPECT` look like it addressed "
            "a later, different missing variable, and the gate would then "
            "refuse a legitimate retry. Provider capacity, a cold host and an "
            "unreachable endpoint return None, which is what preserves the "
            "backoff policy for transients. It names no experiment, no stage, "
            "no session kind and no repository path; the patterns are failure "
            "classes of the shared setup/launch path, which is "
            "deployment-level infrastructure.",
        "src/aadistill/infrastructure/session_prechecks.py":
            "ADDITIVE: one new gate factory, `same_failure_gate`. NO CUDA "
            "SURFACE -- it reads text, compares two strings and runs `git "
            "diff`; it touches no tensor, no device and no dtype, and it runs "
            "strictly before any provider resource exists. THIS IS A DECLARED "
            "SEMANTIC CHANGE because the executable shape of a shared "
            "pre-provider module moves, and because it can now REFUSE a "
            "launch that previously proceeded. It exists because A3 created "
            "twenty-one paid pods discovering one missing setup variable: the "
            "rule 'repeating an identical failure unchanged is not a repair' "
            "was written in AGENTS.md and nothing executed it. Both instance "
            "facts arrive as callables -- where prior attempts' evidence "
            "lives, and what counts as a corrective change -- so the core "
            "names no repository path and no experiment. Every existing "
            "session is unaffected: a precheck is a value in "
            "`SessionSpec.precheck` and only A3's spec lists this one.",
     }),
    ("bdc909234f3f984f91570315d154d0f0adf2d47f",
     "host admission, asked before a dollar of setup",
     {
        "src/aadistill/infrastructure/session.py":
            "ADDITIVE: one optional field, `SessionSpec.host_admission`, "
            "defaulting to None so every existing session is unaffected. NO "
            "CUDA SURFACE -- it is a callable the runner invokes with a "
            "string. DECLARED because the executable shape of the shared "
            "session declaration moves.",
        "src/aadistill/infrastructure/session_runner.py":
            "ADDITIVE: the runner asks that callable once per draw, between "
            "the provider-confirmed image identity and the setup invocation, "
            "and treats a refusal as REDRAWABLE beside `cold` and "
            "`no_endpoint`. NO CUDA SURFACE -- no tensor, no device, no "
            "dtype; it runs before any science starts. DECLARED because it "
            "can now abandon a created resource that previously proceeded, "
            "which is a behaviour change in a shared paid path. It exists "
            "because a3_attempt35 trained three probes and was refused at "
            "$4.33 on a host property knowable one ssh round trip after the "
            "pod answered: every material generation field matched "
            "attempt75's controls and the NVIDIA driver BRANCH had moved "
            "580 -> 595, which generation_compat declares a real runtime "
            "event. A raising check refuses rather than admitting.",
     }),
    ("4ae52e2ed17a14956e0b9044a0ac976d1e81974b",
     "materialization identity and target-aware scoring positions",
     {
        "src/aadistill/initialization/specs/materialization.py":
            "NEW MODULE, therefore a DECLARED SEMANTIC CHANGE by construction. "
            "Four identities where there was one: semantic_state_id (unchanged, "
            "still blind to execution), numerical_execution_fingerprint, "
            "materialization_id and artifact_digest. It exists because one "
            "operator, one path and one hashed config were measured producing "
            "two different checkpoints under an identical result_spec_hash, "
            "reproducibly and across machines, while resume, dedup and "
            "checkpoint ownership all keyed on the single id. NO CUDA SURFACE: "
            "no tensor, no device, no dtype -- it hashes strings. The device "
            "CLASS is a fingerprint FIELD and an ordinal is refused.",
        "src/aadistill/initialization/scoring/positions.py":
            "NEW MODULE, therefore a DECLARED SEMANTIC CHANGE. The hash-bound "
            "ScoringPositionPolicy: which positions a calibration-derived "
            "objective may read, on a token axis and a prediction axis. "
            "`positions.all_v1` is the incumbent semantics, named and hashed, "
            "and is NUMERICALLY INERT -- the reducers detect its `form == all` "
            "and take the arithmetic they took before this module existed. "
            "NO CUDA SURFACE: it builds float64 host weight vectors and reads "
            "a mixture's own tags. No registration happens at import.",
        "src/aadistill/initialization/scoring/batches.py":
            "NEW MODULE, therefore a DECLARED SEMANTIC CHANGE. The one bridge "
            "from a per-item policy answer to the [B, T_max] shape an operator "
            "runs, through PackedBatch.original_indices so a reordering packing "
            "policy cannot attribute one item's supervised positions to "
            "another's activations. CUDA-ADJACENT but device-neutral: it places "
            "its masks on the batch's own device and performs no arithmetic on "
            "activations.",
        "src/aadistill/initialization/scoring/__init__.py":
            "NEW MODULE, therefore a DECLARED SEMANTIC CHANGE. Re-exports only.",
        "src/aadistill/initialization/execution.py":
            "ADDITIVE: `FINGERPRINT_FIELDS` and `as_fingerprint()`, so the "
            "class that owns the execution knobs also owns which of them affect "
            "BYTES -- `specs.materialization` asks rather than enumerating. "
            "Deliberately separate from `as_trace()`, which is evidence and may "
            "grow a field that moves no bytes. No existing field, default or "
            "validation changed. NO CUDA SURFACE.",
        "src/aadistill/initialization/specs/state.py":
            "ADDITIVE: an optional `materialization` field, bound to the "
            "artifact digest in `mark_materialized` and serialized ABSENT (not "
            "null) when undeclared, so a journal record written before the "
            "field existed keeps its exact serialization. `compute_state_id` is "
            "UNCHANGED, which is the point: two batching protocols of one path "
            "remain one hypothesis. NO CUDA SURFACE.",
        "src/aadistill/initialization/statistics/contribution.py":
            "DECLARED SEMANTIC CHANGE to all three reducers. `forward_kl_mean`, "
            "`forward_kl_mean_batch` and `distortion` take an optional position "
            "weight vector; `DistortionSums` gains `weight` as the denominator "
            "beside `positions` as the count, and its tagged entries carry a "
            "weight and a position count separately. `weights=None` performs "
            "the operations these functions always performed, character for "
            "character -- asserted against an inlined copy of the previous "
            "arithmetic at three chunk sizes, bit-identical. CUDA-ADJACENT: the "
            "float32-chunk/float64-accumulate contract, the chunk boundaries "
            "and the device-resident accumulator branch are all unchanged, and "
            "the weight multiply happens inside the existing chunk loop.",
        "src/aadistill/initialization/statistics/collect.py":
            "DECLARED SEMANTIC CHANGE: `process` and `process_batch` take an "
            "optional `active_mask`, combined with the padding mask by `and` so "
            "that restricting the statistic and excluding padding are ONE "
            "mechanism driving the existing `_keep_valid`. All-active is "
            "byte-for-byte the previous accumulation. CUDA SURFACE: the hooks, "
            "the device-resident float64 accumulators and the single host "
            "transfer in `state()` are untouched; only which rows survive "
            "`_keep_valid` can change, and only when a caller supplies a mask.",
        "src/aadistill/initialization/calibration/batching.py":
            "ADDITIVE: `active_rows`, which reconciles a policy's position mask "
            "with the [B, T] shape of the tokens being processed and RAISES on "
            "a mis-shaped one rather than broadcasting. Batch knowledge, so it "
            "lives beside ItemBatch and both collectors import the one copy. "
            "`build_batch`, `micro_batches`, `resolve_pad_id` and the pad-id "
            "policy are unchanged. NO CUDA SURFACE.",
        "src/aadistill/initialization/operators/base.py":
            "DECLARED SEMANTIC CHANGE: `OperatorContext.position_policy`, "
            "defaulting to the inert incumbent, plus a refusal in `execute()` "
            "when the hashed config NAMES a policy the context did not supply. "
            "The declared hash is what the state id derives from, so a mismatch "
            "would record a scoring rule that did not run. NO CUDA SURFACE.",
        "src/aadistill/initialization/operators/_common.py":
            "DECLARED SEMANTIC CHANGE: `collect_activation_stats` takes a "
            "packing policy and an ActivePositions, and routes non-reference "
            "execution through `packed_batches` instead of `micro_batches` -- "
            "equal row for row at the default packing, which is the reference "
            "path this function preserves explicitly. CUDA SURFACE: the "
            "collector lifecycle and the per-item `process` call are unchanged "
            "at batch 1 / default packing.",
        "src/aadistill/initialization/operators/attention/gqa/_statistics.py":
            "DECLARED SEMANTIC CHANGE: `process` and `process_batch` take an "
            "optional `active_mask`, combined with padding exactly as the "
            "residual/FFN collector combines them. HISTORICAL CUDA SURFACE -- "
            "see HISTORICAL_SURFACE_CHANGED_PENDING_REVALIDATION. The hooks, "
            "the einsum, the device-resident float64 accumulator, `release()` "
            "and `state()` are untouched.",
        "src/aadistill/initialization/operators/attention/gqa/activation_importance.py":
            "DECLARED SEMANTIC CHANGE: the write-energy expectation is taken "
            "over the policy's admitted positions, and the trace separates "
            "`admitted_positions` from `valid_positions` because "
            "`executed - padded == calibration_tokens` held only while every "
            "valid position was admitted. HISTORICAL CUDA SURFACE -- see "
            "HISTORICAL_SURFACE_CHANGED_PENDING_REVALIDATION. The reference "
            "path, the CUDA synchronisation points, the transfer boundary and "
            "the per-group top-k selection are unchanged.",
        "src/aadistill/initialization/operators/depth/causal_kl_greedy.py":
            "DECLARED SEMANTIC CHANGE: the causal-KL mean is taken over the "
            "policy's weighted positions, and the micro-batch grouping now "
            "comes from `packed_batches` with its original indices so a "
            "reordering policy keeps per-item attribution. CUDA-ADJACENT: the "
            "reference-cache admission, the per-item/batched branch, the chunk "
            "size and the greedy rule are unchanged.",
        "src/aadistill/initialization/operators/ffn/dense/activation_importance.py":
            "DECLARED SEMANTIC CHANGE: E[|a_j|] becomes an expectation with "
            "respect to the policy's admitted positions, and the statistics "
            "pass honours the run's packing. The top-k selection and the weight "
            "surgery are unchanged. NO new device interaction.",
        "src/aadistill/initialization/operators/width/residual/global_pca.py":
            "DECLARED SEMANTIC CHANGE: the residual second moments accumulate "
            "over the policy's admitted token positions, and the statistics "
            "pass honours the run's packing. The point set, the 9/8 end "
            "weights, the projection and the folded-norm arithmetic are "
            "unchanged.",
        "src/aadistill/initialization/operators/composite/stage1_sandwich.py":
            "DECLARED SEMANTIC CHANGE: the statistics pass it MAY run honours "
            "the run's packing and position policy; a SUPPLIED state is "
            "untouched and its trace reports `None` for both, because the "
            "restriction describes a pass this invocation ran.",
        "src/aadistill/initialization/planning/metrics.py":
            "DECLARED SEMANTIC CHANGE: `StateEvaluator` takes a position policy "
            "and an ExecutionConfig. The policy weights every state metric and "
            "is stamped into the evaluation's detail; the execution config lets "
            "the two FORWARDS batch while the reduction stays the same "
            "`distortion` call at the same per-item shape with the same chunk "
            "boundaries -- so the certified arithmetic is not on the diff. The "
            "evaluator's default is the one-item-per-forward reference path, "
            "NOT `DEFAULT_EXECUTION`, so no existing caller's behaviour moves. "
            "`batch_plan` bounds the logit blocks and `_ensure_groups` REFUSES "
            "over budget rather than discovering an OOM mid-search.",
        "src/aadistill/initialization/planning/search.py":
            "DECLARED SEMANTIC CHANGE: `SearchConfig.position_policy` (absent "
            "from `as_dict` at the incumbent, so every committed config_hash "
            "stays derivable), `BeamSearch(numerics=...)`, a materialization "
            "identity per state, and three refusals -- resume declines a "
            "journal entry from another materialization or another scoring "
            "policy, and measurement refuses a measurer that scored other "
            "positions. The stats-cache key gains the execution fingerprint and "
            "the policy hash, which its own docstring already promised. NO CUDA "
            "SURFACE: the materialize/reload/validate/measure cycle and its "
            "device placement are unchanged.",
        "src/aadistill/initialization/planning/fixed_path.py":
            "DECLARED SEMANTIC CHANGE: the executor RESOLVES the position "
            "policy from what the step declared rather than accepting one, so "
            "the object doing the arithmetic is the one the state id names, and "
            "the stats-cache key gains the same two terms as the search's. "
            "HISTORICAL CUDA SURFACE -- already listed as pending revalidation "
            "for the `execution` parameter; this round adds to the same "
            "OperatorContext construction and owes the same new validation.",
     }),
    ("4dc579ba4938e1a2bfb05565d0b3594077bb531e",
     "the test-suite boundary: core, experiment, historical",
     {
        "src/aadistill/governance/closure.py":
            "DECLARED SEMANTIC CHANGE: `_resolve` falls through to "
            "`_resolve_through_a_grouping_directory`, which searches ONE "
            "intervening level under a top-level package. A package whose "
            "`__init__` extends `__path__` resolves `pkg.thing` to "
            "`pkg/<group>/thing/`, and the direct candidates cannot see that -- "
            "so every import of a grouped package came back unresolved and the "
            "deriver correctly refused to describe a smaller set than runs. It "
            "knows NOTHING about what the grouping means: it does not read a "
            "directory name, match a pattern or recognise a convention, which "
            "is what keeps the module reusable while the application groups its "
            "experiments by stage. NO CUDA SURFACE: it globs and reads files.",
        "src/aadistill/infrastructure/session.py":
            "ADDITIVE: `SetupManifest.test_paths`, its `test_paths_env()` and "
            "`SESSION_TEST_PATHS` in the setup environment and the manifest. A "
            "session now declares the test suite its pod gate runs POSITIVELY; "
            "`test_ignores` is kept, defaulted and documented as historical. "
            "The old shape could only say 'run only mine' as the COMPLEMENT of "
            "everything under `tests/`, and `autoinit_c1_launch`'s own comment "
            "records that complement going stale six times, once per experiment "
            "preflight directory added after C1 closed. Every existing session "
            "is unaffected: an empty `test_paths` leaves the shell's `tests/` "
            "default in place. NO CUDA SURFACE.",
        "src/aadistill/runtime/staging_contract.py":
            "DECLARED SEMANTIC CHANGE: `ignores_for_selection` raises the new "
            "`SelectionOutsideCoreSuite` for a selection that is not under "
            "`tests/`, naming `test_paths` as the replacement instead of "
            "deriving a complement that cannot express it. Its own subclass so "
            "a caller can tell 'you asked for the superseded mechanism' apart "
            "from 'your directory is missing'. A selection inside `tests/` "
            "behaves exactly as before. NO CUDA SURFACE.",
        "src/aadistill/runtime/cpu_test_env.py":
            "ADDITIVE: `SESSION_TEST_PATHS` joins `PRESERVED`, so the pod's "
            "command-scoped CPU-test environment forwards the new declaration "
            "the way it already forwards `SESSION_TEST_IGNORES`. A variable the "
            "gate needs and the scope strips is a gate that runs the wrong "
            "command. NO CUDA SURFACE.",
        #: `src/aadistill/initialization/device.py` is deliberately ABSENT. Two
        #: of its docstring references name the placement helper, which moved to
        #: the shared test-support package in this round -- and the file is on
        #: the HISTORICAL CUDA surface, whose bytes are the evidence that the
        #: 2026-09-10 validation covered this code. Editing a docstring would
        #: either break that byte comparison or require declaring the surface
        #: changed and owing a new GPU validation, for a path in a comment. The
        #: stale reference stays; the evidence is worth more than the pointer.
        "src/aadistill/runtime/cost.py":
            "PROSE: an anchor's provenance note named a test file by path, "
            "which the core-boundary inventory correctly flags as a `logs/ "
            "configs/ artifacts/` path literal read from core. It names the "
            "cost model's own anchor tests instead. No value, no arithmetic and "
            "no behaviour changed.",
     }),
    ("06cab9c8f106ed6f35db4c5cd6bf9d47288da139",
     "materialization ownership, scoring content, one measurement protocol",
     {
        "src/aadistill/initialization/scoring/content.py":
            "NEW MODULE, therefore a DECLARED SEMANTIC CHANGE by construction. "
            "The identity of the position metadata a policy actually consumes. "
            "It exists because a mixture's `content_sha256` hashes item ids and "
            "token ids only, so two assets could share every hash in the "
            "operator path -- profile hash, content hash, policy hash -- and "
            "carry DIFFERENT supervised masks, producing different DEPTH, FFN, "
            "WIDTH and ATTENTION decisions under one scientific path identity. "
            "The bound terms are asked of the POLICY (`reads_tags`), so a "
            "future policy reading another tag binds the right thing with no "
            "edit here and no tag name is hardcoded. EMPTY-EQUIVALENT at the "
            "incumbent policy, which reads no position metadata, so every "
            "committed state id stays derivable. NO CUDA SURFACE: it reads "
            "boolean masks on the host and hashes strings.",
        "src/aadistill/initialization/scoring/protocol_identity.py":
            "NEW MODULE, therefore a DECLARED SEMANTIC CHANGE. One "
            "`measurement_protocol_id` over the suite's STRUCTURAL identity, "
            "the suite's CONTENT identity, the scoring content, the position "
            "policy, the reduction semantics (chunk, reference strategy, "
            "aggregation rule) and the execution fingerprint -- so `_restore` "
            "asks one question instead of the two independent comparisons it "
            "had and the three it would have grown. A record predating the "
            "identity is judged by its own historical fields and its id is "
            "NEVER reconstructed, because that would assert a reduction and an "
            "execution nobody recorded. NO CUDA SURFACE: it hashes strings.",
        "src/aadistill/initialization/specs/materialization.py":
            "DECLARED SEMANTIC CHANGE: `materialization_id` now binds the "
            "PARENT materialization as a third required term, because a child's "
            "bytes are a function of the bytes it consumed, and a root derives "
            "its identity from the pinned teacher revision rather than from an "
            "experiment special case. `FINGERPRINT_GROWTH_RULE` states what a "
            "future field owes: in if it selects a different ARITHMETIC PATH "
            "over the same inputs (an explicit attention/kernel/backend or "
            "determinism selection, once one exists), out if it names where or "
            "when the work ran. Every id this round produces differs from the "
            "two-term ones, which is the intended consequence -- no two-term id "
            "was ever written to a journal. NO CUDA SURFACE.",
        "src/aadistill/initialization/specs/state.py":
            "ADDITIVE: `latest_by_materialization_id()` beside an UNCHANGED "
            "`latest_by_state_id()`. The semantic view keeps one record per "
            "path and therefore cannot find an earlier materialization once "
            "another protocol has journalled a newer one; the new view can. "
            "The old one is untouched deliberately -- the frozen C2 canonical "
            "record rule reads it and a test asserts it picks the LAST record. "
            "NO CUDA SURFACE.",
        "src/aadistill/initialization/planning/search.py":
            "DECLARED SEMANTIC CHANGE, and the one that closes ownership rather "
            "than detection. `checkpoint_dir()` is the single owner of "
            "`states/<semantic_state_id>/<materialization_id>/`, where two "
            "materializations of one path previously owned one destination and "
            "the second overwrote the first. `_restore` looks up BY "
            "materialization and asks `measurement_is_comparable` once, "
            "replacing the inline suite-hash and policy-hash comparisons; the "
            "`require_same_materialization` refusal is kept as a structural "
            "assertion, since a keyed hit cannot mismatch. The run learns its "
            "measurement protocol from its config or, failing that, from its "
            "first measurement -- every driver wraps its evaluator in a lambda, "
            "so a search that could not learn it would stamp records it could "
            "never adopt and silently re-measure everything on resume. A "
            "declared-vs-observed conflict raises. NO CUDA SURFACE: the "
            "materialize/reload/validate/measure cycle and its device "
            "placement are unchanged.",
        "src/aadistill/initialization/planning/metrics.py":
            "DECLARED SEMANTIC CHANGE: `StateEvaluator` computes a "
            "`measurement_protocol_id` at construction and stamps it, with a "
            "`reduction` block, into every evaluation's detail; it accepts an "
            "optional `NumericalEnvironment` and an optional "
            "`suite_content_sha256`. The last one is deliberate: `suite_hash` "
            "is the STRUCTURAL identity that 45 committed records pin, so the "
            "suite's CONTENT is bound in the new protocol id rather than folded "
            "into the structural hash -- which would have moved the identity of "
            "an unchanged asset and did, in five tests, before being reverted. "
            "The arithmetic is untouched: an evaluator given no policy, no "
            "numerics and no content hash performs exactly the operations it "
            "performed before, recording `undeclared` and `unbound` for what "
            "nobody stated. CUDA-ADJACENT: batching, chunk boundaries, dtypes "
            "and device placement are unchanged by this round. Recorded in the "
            "C2 evaluator lineage as this file's THIRD movement.",
        "src/aadistill/initialization/planning/fixed_path.py":
            "DECLARED SEMANTIC CHANGE: the step trace records a "
            "`scoring_content_report` -- the identity of the position metadata "
            "the resolved policy will read, plus the three totals a reader "
            "checks it against. EVIDENCE ONLY: it enters the trace, not any "
            "hashed config, and is empty-equivalent at the incumbent policy. "
            "HISTORICAL CUDA SURFACE -- unchanged from the previous round's "
            "entry; this round adds no device, dtype or shape behaviour.",
     }),
    ("f8ccdd1163428a48887b50bed14f71d94ea52cc5",
     "empty supervision fails closed, and the blocker count is derived",
     {
        "src/aadistill/initialization/scoring/positions.py":
            "DECLARED SEMANTIC CHANGE: `SupervisedTargetV1._prediction_mask` "
            "now REFUSES a present-but-empty `assistant` tag instead of "
            "falling back to all positions. The two cases were already bound to "
            "different scoring content identities -- `assistant=absent` against "
            "`assistant=0:<digest>` -- by `content.py::_position_component`, on "
            "the stated grounds that this policy treats them differently; one "
            "`or` meant it did not, so an asset whose supervision metadata "
            "named nothing scored FULL-SEQUENCE under a target-aware policy id. "
            "ABSENT still falls back, which is the raw-LM/general-language case "
            "and a DATA property that must not change. Measured safe against "
            "the frozen assets before changing it: 203 rows across "
            "e8_calibration_v1 and state_eval_v1 are 56 absent, 26 empty-dict "
            "and 121 non-empty, with ZERO present-but-empty, so the refusal "
            "refuses nothing that exists and no committed state id moves. NO "
            "CUDA SURFACE: it builds boolean masks on the host, and the file is "
            "not on the historical CUDA-validated surface, so no new GPU "
            "validation is owed.",
     }),
    ("df41bee031f1fc2b46f4c9f7fe7a8bf00c998c3e",
     "reference_topk_tail_v1: the D-series KL support becomes scalable",
     {
        "src/aadistill/initialization/scoring/support.py":
            "NEW FILE. The `reference_topk_tail_v1` distribution support: KL "
            "reduced over the Top-K entries of the REFERENCE distribution plus "
            "one aggregate tail bucket, with a `ReferenceDistributionSketch` "
            "holding O(T*K) instead of O(T*V), a tail computed from the "
            "COMPLEMENT's own logits, the six-quantity reducer and DEPTH's "
            "forward-KL-only pair. An independent review caught the first "
            "formulation -- `log(1 - sum of the support)` -- as a real "
            "numerical-semantic defect: the support mass reaches 1.000001 on "
            "real logits, so the complement was below float32 resolution and "
            "one coarse KL exceeded the full-vocabulary KL, which a "
            "coarsening cannot do. The complement logsumexp never cancels, "
            "and a zero candidate tail against a non-zero reference tail is "
            "`+inf` and is PRESERVED rather than dropped. "
            "THIS IS A DECLARED SEMANTIC CHANGE by virtue of being new "
            "executable core, AND it is a SCIENTIFIC PROTOCOL AMENDMENT -- "
            "maintainer decision 2026-10-04 -- because Top-K+tail is not "
            "mathematically identical to full-vocabulary KL: it is a coarsening "
            "of the partition and therefore a lower bound on it. The "
            "full-vocabulary reducer is UNTOUCHED and remains the oracle. CUDA "
            "SURFACE: it runs on the device the logits are on, in float32 "
            "chunks with float64 accumulators, exactly as the full-vocabulary "
            "reducer does -- so a GPU validation IS owed and is what the "
            "adoption qualification exists to provide.",
        "src/aadistill/initialization/scoring/protocol_identity.py":
            "`ReductionSemantics` gains an OPTIONAL `distribution_support`, and "
            "`as_dict` OMITS it when it is None or full-vocabulary. That "
            "absence is the design: 785 committed records cite protocol ids "
            "computed before the field existed, and a key added "
            "unconditionally -- even carrying \"full_vocab_v1\" -- would move "
            "every one of them. THIS IS A DECLARED SEMANTIC CHANGE for the new "
            "contract only: a Top-K measurement gets a different id, as it must, "
            "and no historical id recomputes differently. Asserted both "
            "directions. NO CUDA SURFACE: it hashes a mapping.",
        "src/aadistill/initialization/operators/base.py":
            "`OperatorContext` gains `distribution_support`, defaulting to the "
            "historical full-vocabulary contract, and `execute` refuses a "
            "mismatch between the handed object and the `config` declaration "
            "that reaches `config_hash` -- the same two-sided contract "
            "`position_policy` already has, for the same reason: a caller "
            "updating one and not the other would record a state id describing "
            "a divergence nobody computed. Under the historical contract the "
            "config key is ABSENT rather than null, so no existing config hash "
            "moves and 886 initialization tests pass unchanged. NO CUDA "
            "SURFACE: a dataclass field and an equality check.",
        "src/aadistill/initialization/operators/depth/causal_kl_greedy.py":
            "`_ReferenceSketches` beside `_ReferenceLogits`, selected by the "
            "run's declared support, and the batched recording path SHARED "
            "between them. THIS IS A DECLARED SEMANTIC CHANGE under the Top-K "
            "support and a no-op under full vocabulary, which is what every "
            "frozen DEPTH decision was produced by and is untouched. The "
            "reference state goes from 33.8 GiB at the frozen mixture to "
            "megabytes, so the recompute fallback -- which doubled the forwards "
            "for a whole expansion -- never arms. Sketches are built from the "
            "SAME canonical padded batches the candidate forwards use, so a "
            "cache hit still cannot move batch membership, shape or position "
            "alignment. CUDA SURFACE, and the operator this amendment exists to "
            "make scalable: a GPU validation IS owed.",
        "src/aadistill/initialization/planning/metrics.py":
            "`StateEvaluator` takes a `distribution_support`, folds it into its "
            "`ReductionSemantics` and therefore its `measurement_protocol_id`, "
            "and reduces through the K+1 reducer when it is not "
            "full-vocabulary. `_sketch_for` caches the teacher's sketches under "
            "their OWN budget rather than inheriting the full-logit cache's "
            "refusal, which does not apply at O(T*K). THE SKETCH IS SCIENCE AND "
            "THE CACHING IS EXECUTION: tested by requiring a cached evaluator "
            "and a zero-budget one to agree on every metric. THIS IS A DECLARED "
            "SEMANTIC CHANGE under the Top-K support and a no-op under full "
            "vocabulary. CUDA SURFACE: a GPU validation IS owed.",
     }),
    ("908064ce9e741f8341dd0bdb22fc0cb51a154680",
     "BeamSearch can express a distribution support at all",
     {
        "src/aadistill/initialization/planning/search.py":
            "`SearchConfig` gains `distribution_support`, defaulting to "
            "`FULL_VOCAB_V1`, and `_expand_one` now DECLARES it in the hashed "
            "operator config and PASSES the object in `OperatorContext`. Without "
            "this the Top-K protocol was implemented in the operator, the state "
            "evaluator, the protocol identity and a driver -- and the only path a "
            "formal search could take fell back to the full vocabulary, so a paid "
            "40-minute measurement timed an operator path `BeamSearch` could not "
            "reach. An independent review caught it. "
            "IDENTITY: `as_dict` OMITS the key at the default, so every committed "
            "search keeps the `config_hash` its own record carries; a coarsened "
            "partition changes the hash, which is the point of putting it there. "
            "ONE PARTITION FOR OPERATORS AND MEASURER: the constructor asks an "
            "unwrapped measurer for its support, and -- the load-bearing half, "
            "since every driver wraps its evaluator in a lambda -- every "
            "measurement is checked against what it actually REDUCED OVER, read "
            "out of `detail.reduction`. A candidate selected on a Top-K objective "
            "and pruned on a full-vocabulary metric is now unexpressible. "
            "NO CUDA SURFACE: this file issues no kernel and performs no "
            "reduction; it passes a declaration and an object, and the arithmetic "
            "it reaches was validated by the Top-K adoption qualification. No new "
            "GPU validation is owed, and the measured operator context is "
            "byte-identical to the one a8 timed -- which is why a8 stands without "
            "a rerun.",
     }),
    ("b342861f0771084c5191210cede553cced139c7c",
     "the session record is written where it is filed",
     {
        "src/aadistill/initialization/planning/ranking.py":
            "DIVERSITY BECOMES AN EXPLORATION MECHANISM ONLY. THIS IS A DECLARED "
            "SEMANTIC CHANGE to selection: `quality_order()` is extracted as the "
            "one shared epsilon-Pareto ordering, `rank()` takes a `diversity` "
            "keyword, `RankingResult` records which retention rule produced it, "
            "and every decision carries its position in the quality order. "
            "WHAT WAS WRONG: one policy did two jobs at once -- quality ranking "
            "(epsilon-Pareto fronts plus a deterministic tie-break) and search "
            "diversity (one slot per lineage before any lineage gets two) -- and "
            "the second was reused for post-search finalist retention, where it "
            "does not belong. During a search a state is a PARTIAL hypothesis "
            "and one early proxy measurement must not extinguish a structural "
            "family, so the beam is right to rotate. Once complete leaves exist "
            "that job is finished and the only remaining question is which "
            "complete candidates the objectives themselves rank highest. "
            "Measured rather than argued: a completed 12-leaf search committed a "
            "finalist at quality position 11 of 12 -- over twice the best leaf's "
            "objective value, worse than seven leaves it excluded -- because "
            "that leaf was the sole member of its lineage, while the candidates "
            "at quality positions 2 and 4 were excluded for sharing one. The "
            "retention WIDTH had been widened specifically to admit those two. "
            "WHAT CHANGED: `PARETO_V1` is untouched and beam pruning keeps its "
            "diversity, so every existing search behaves exactly as before -- "
            "`diversity` defaults to True. There is still exactly ONE "
            "implementation of the Pareto algorithm, so a finalist selection "
            "cannot drift from the beam's notion of quality. No scalar score was "
            "introduced: collapsing a multi-objective search into one number is "
            "the failure the fronts exist to prevent. `K` is the caller's and "
            "appears nowhere in core.",
        "src/aadistill/initialization/planning/search.py":
            "`SearchResult.finalists(policy, k)` -- post-search retention by "
            "quality order alone, and `top_n` gains the same `diversity` "
            "keyword with its historical default. THIS IS A DECLARED SEMANTIC "
            "CHANGE to what a completed search offers its caller. "
            "WHY A SECOND NAME rather than a boolean at every call site: the two "
            "answer different questions -- 'what should the beam carry forward' "
            "and 'which complete candidates are best' -- and a committed record "
            "should say which one it asked. The admissibility guard is unchanged "
            "and still runs first, so a depth-only intermediate cannot be "
            "promoted into a recovery probe it could never be a candidate for.",
        "src/aadistill/infrastructure/session.py":
            "`BudgetSpec.account_balance_required_usd` -- what the PROVIDER "
            "ACCOUNT must hold before a pod is created, as a number or as a "
            "callable over the priced `BudgetPlan`. THIS IS A DECLARED SEMANTIC "
            "CHANGE to the budget surface, and it defaults to `None`, so a "
            "session that declares nothing is not gated and every launcher "
            "written before it keeps its behaviour exactly. "
            "WHY IT IS A FIELD and not a constant: the AMOUNT belongs to a "
            "campaign. D1 derives its own from the per-attempt envelope read "
            "out of the authorization config, the priced container disk RunPod "
            "bills separately, and a named operational reserve. A dollar figure "
            "in reusable core would be the same defect as a hardcoded "
            "experiment id (P3), and the 2026-10-06 loss was not that the "
            "number was wrong -- it was that nobody asked.",
        "src/aadistill/infrastructure/provider.py":
            "THE PROVIDER ACCOUNT BALANCE becomes a thing this project can ask "
            "about. THIS IS A DECLARED SEMANTIC CHANGE: a new `AccountBalance` "
            "type, `PodProvider.account_balance()` on the protocol, a RunPod "
            "implementation over `myself { clientBalance currentSpendPerHr "
            "minBalance }`, and two `SimulatedProvider` knobs that rehearse an "
            "account which cannot fund a session. "
            "WHAT WAS WRONG: nothing in the project asked. Every gate asked "
            "whether an experiment was PERMITTED to spend -- identity, session "
            "contract, staged inputs, readiness, commit lineage, bundle, and "
            "four authorization limits -- and none asked whether the provider "
            "would still be paid. On 2026-10-06 D1's formal search passed all "
            "six $0 gates, was authorized to $21.4897 over 1125.55 minutes, and "
            "RunPod stopped it at 449.8 minutes with 39 of 92 expansions "
            "complete because the ACCOUNT had run out of money. $8.1716 bought "
            "no endpoint and the beam's whole workdir went with the host. "
            "WHAT CHANGED: `AccountBalance.covers(required_usd)` answers one "
            "question and refuses in three distinct ways -- short balance, the "
            "provider's own `underBalance` judgement, and an unreadable "
            "control plane. The last is deliberate: unknown is not a negative "
            "answer anywhere else in this module, but a balance that cannot be "
            "read also cannot be shown to cover the session, and the refusal is "
            "free. No dollar figure lives here; the amount is an argument, "
            "because $30 is this campaign's per-session envelope and not a "
            "property of the session machinery.",
        "src/aadistill/runtime/staging_contract.py":
            "`test_paths` enters the staging contract, and the pod's pytest "
            "command gets ONE owner. THIS IS A DECLARED SEMANTIC CHANGE to the "
            "staged-view contract and to its DIGEST. "
            "WHAT WAS WRONG: the pod gate runs `pytest "
            "${SESSION_TEST_PATHS:-tests/} -q ${SESSION_TEST_IGNORES:-}` -- a "
            "selection with TWO halves -- and `derive_contract` built its "
            "`pytest_selection` as `pytest tests/ -q <ignores>`, hardcoding the "
            "base path and dropping `SetupManifest.test_paths` entirely. That "
            "was invisible while every session expressed its selection as a "
            "COMPLEMENT over siblings inside `tests/`; the 2026-10-03 boundary "
            "decision moved experiment tests OUT of `tests/` and made "
            "`test_paths` the positive declaration, and this was never taught "
            "the new half. Every session that has since declared `test_paths` "
            "with no ignores -- C1, A3 and now D1 -- therefore had its readiness "
            "sweep run `pytest tests/ -q`, the whole core suite, while its pod "
            "gate runs only its own preflight directory. A simulation that runs "
            "a different command from the pod is not a simulation, which is "
            "this machinery's own standard. "
            "WHAT CHANGED: `pod_pytest_command(setup, python=...)` builds the "
            "pod's command in one place, parameterized only by interpreter; "
            "`pytest_arguments` extracts the part after `-m pytest` so a "
            "declared selection and an invoked one can be compared without "
            "caring which interpreter ran it; `derive_contract` records "
            "`test_paths` and derives `pytest_selection` from that one owner. "
            "IDENTITY: `test_paths` is now HASHED, so every session's staging "
            "digest moves ONCE. That is the intended consequence and not "
            "collateral -- the contract now describes something it previously "
            "omitted, so a session could change which suite its pod gate runs "
            "without invalidating a single readiness record, and a sweep that "
            "ran the wrong selection is owed again rather than grandfathered. "
            "NO CUDA SURFACE: this module issues no kernel, touches no device "
            "and performs no reduction; it derives a command string and a "
            "digest over a manifest. No GPU validation is owed. "
            "SECOND CHANGE IN THE SAME ROUND, to `staged_files`: a `LocalAsset` "
            "stages whatever its source IS, a tree or ONE FILE. It collected "
            "an asset's contents `if tree.is_dir()` and silently dropped "
            "anything else, matching a docstring that said local assets are "
            "whole trees -- so a reader checking one against the other would "
            "have found them in agreement and both wrong. True until a session "
            "staged a resolved plan as one file: it then contributed nothing "
            "to the staged set, fell into the hidden complement, and the "
            "simulator hid a file the pod demonstrably had, because the pod's "
            "driver had loaded that plan and reached its first operator. The "
            "sweep reported the test that reads it as an unexpected "
            "environment skip, which reads as 'your skip guard is wrong' "
            "rather than 'the simulator is wrong'. A simulation that hides "
            "what the pod receives is not conservative -- it is wrong in the "
            "direction that matters, because a launch-bound record would then "
            "describe a pod that does not exist. "
            "THE MODULE HAD NO TESTS, which is how it lived; removing the fix "
            "again leaves all 182 tests in `tests/runtime/` passing. "
            "`tests/runtime/test_staging_contract_granularity.py` asserts the "
            "rule in both directions for both mechanisms, and two of its "
            "twelve fail under that mutation. "
            "THE DIGEST MOVES AGAIN, and only because the contract's own "
            "`granularity` prose had to stop being false. `staged_files` is "
            "DERIVED and is not in the digest, so the staged set changing is "
            "not what moved it; a test pins that adding a file under a staged "
            "tree leaves the digest alone. No code and no test pinned the old "
            "value -- only historical readiness records, which are evidence at "
            "their own commits.",
        "src/aadistill/infrastructure/session_runner.py":
            "`save()` creates its parent directory before writing. THIS IS A "
            "DECLARED SEMANTIC CHANGE to the evidence path, and it is two "
            "lines: `out.parent.mkdir(parents=True, exist_ok=True)` before the "
            "existing `write_text`. Nothing else in the method moved, no "
            "caller changed, and the bytes written are the same bytes. "
            "WHY IT IS NOT COSMETIC: `save()` is the only thing that puts the "
            "session record on the dev box and it runs on every path -- "
            "immediately after `create()` registers a pod id, after each draw, "
            "at the dry-run stop, from `teardown_now`, and from "
            "`run_session`'s closeout. With no `mkdir` a missing parent did "
            "not fail where `--out` was configured; it raised "
            "`FileNotFoundError` out of the FIRST save after a pod started "
            "billing, which is the one moment the record matters most and the "
            "one place an exception costs money rather than time. It held "
            "only because every launcher so far passed an `--out` whose parent "
            "happened to exist. D1's first real pre-provider dry run reached "
            "`DRY_RUN_GATES_PASSED` with all six gates green and then died "
            "here, because its record is filed at "
            "`runs/<run_id>/runtime/session.json` -- where the shared run "
            "layout puts a session record, and which nothing creates in "
            "advance. "
            "NO CUDA SURFACE: this is a filesystem call on the dev box. It "
            "issues no kernel, touches no device, reaches no provider and "
            "changes no identity, so no GPU validation is owed. "
            "`tests/infrastructure/test_session_record_is_writable.py` pins "
            "it, including a mutation check that removing the `mkdir` restores "
            "the `FileNotFoundError`.",
        "src/aadistill/infrastructure/transfer.py":
            "NEW MODULE: moving a large file off a remote host in parallel "
            "byte ranges. THIS IS A DECLARED SEMANTIC ADDITION and it has no "
            "existing caller to change -- every launcher that shells out to "
            "`scp` keeps doing so until it is pointed here. "
            "WHAT WAS WRONG: a single scp connection to a pod in this "
            "programme measured 0.486 MB/s, and the same host at eight "
            "concurrent readers 4.46 MB/s -- 8.15 MB/s whole-file once "
            "reassembly stopped double-handling the bytes. At one stream a "
            "1.2 GiB checkpoint is 44 minutes of billing, so a session "
            "producing two of them spends more moving them than computing "
            "them, and a 45-minute transfer cap loses the second outright. The "
            "transport that solved this for D1's search lived in an "
            "out-of-tree scratch script, so the replay's in-session fetch "
            "could not reach it and was priced out of its own cap. "
            "WHAT CHANGED: `byte_ranges` (ceiling division, so the LAST range "
            "is the short one -- a floor leaves a tail no range reads and the "
            "file arrives the right size with a hole in it); "
            "`fetch_byte_range` (`dd` with `iflag=skip_bytes,count_bytes`, "
            "because a block-rounded `skip=N` misaligns the final partial "
            "chunk and a reassembly hash finds that only after the whole "
            "transfer is paid for; `os.pwrite` into a pre-sized file, so the "
            "disk requirement is ONE file's size and not two); `fetch_file` "
            "(free-space refusal BEFORE the transfer, and a digest "
            "re-derived from the bytes that arrived); `fetch_checkpoint_dir`. "
            "A digest mismatch is a VERDICT (`verified: False`) because a "
            "caller fetching several products reports which one failed "
            "alongside the ones that did; a transport failure raises. "
            "NO FORMAT KNOWLEDGE: `weights_name` and `sidecars` are the "
            "caller's, so nothing here knows what a checkpoint contains (P3). "
            "NO CUDA SURFACE: subprocess, sockets and `pwrite`. It issues no "
            "kernel and touches no device, so no GPU validation is owed -- the "
            "ssh hop itself was proven by a 3.6 GB transfer whose reassembled "
            "sha256 matched a search's recorded digest, and "
            "`tests/infrastructure/test_transfer.py` substitutes a local "
            "reader at the `remote_argv` seam to exercise the real range loop, "
            "the real `pwrite` and the real digest.",
        "src/aadistill/initialization/planning/isolation.py":
            "NEW MODULE, plus the `with` block in `search.py::_expand_one` "
            "that uses it. THIS IS A DECLARED SEMANTIC CHANGE to what a beam "
            "expansion may leave behind. "
            "THE INVARIANT: same parent artifact + same operator + same "
            "profile + same execution protocol = same child artifact, "
            "INDEPENDENT of which sibling expansion ran before it. "
            "WHAT WAS WRONG: `BeamSearch` caches the root model and hands the "
            "same object to every level-0 expansion, because reloading a "
            "teacher per expansion is minutes of GPU each. An operator that "
            "mutates the config of the model it is handed therefore leaves "
            "that mutation visible to every later sibling -- and "
            "`build_config` carries a parent's whole `to_dict()` into its "
            "child, so the mutation reaches the child's `config.json`, its "
            "`config_sha256` and its `artifact_digest`. The identity then "
            "depends on EXPANSION ORDER: two searches with identical science, "
            "operators and profiles could produce different child digests "
            "purely by enumerating their operators differently, and the "
            "second's records would be unreproducible by the first's path. It "
            "was found by a replay, not by a search -- a reconstruction could "
            "not start from the published teacher, because the root the "
            "search had expanded from was not the teacher as published -- and "
            "it recovered only because the mutation happened to be one "
            "documented boolean a journal could resolve. "
            "WHAT CHANGED: `isolate_parent_config` snapshots the parent's "
            "config before the operator runs and restores whatever changed "
            "afterwards, in a `finally`, since an operator that raises "
            "part-way through its own mutations is when a shared parent is "
            "most likely to be left in a state no sibling expects. The diff "
            "is RECORDED in the expansion's telemetry as "
            "`parent_config_restored`, because a mutation silently undone is "
            "one nobody knows about. "
            "WHAT IT DOES NOT DO: prevent the mutation. An operator may "
            "legitimately need the field for its own forwards, and a FROZEN "
            "operator whose historical identities depend on its behaviour "
            "must not be altered to satisfy a later rule -- "
            "`depth.causal_kl_greedy_v1` is unchanged. Containment, not "
            "prohibition. "
            "BEHAVIOUR-NEUTRAL FOR A SESSION WHOSE DRIVER ALREADY SETS THE "
            "FIELD ON THE ROOT: the assignment is then a no-op and the "
            "restore is a no-op, which is exactly the case this project's "
            "searches have been in. It protects the case where that is not "
            "true, which is the one that cost a pod. "
            "NO FIELD, FAMILY OR OPERATOR VOCABULARY: the quantity protected "
            "is whatever `config.to_dict()` said, not a named field (P3); "
            "`tests/initialization/test_expansion_isolation.py` asserts that, "
            "and also demonstrates the defect without isolation so the "
            "positive test cannot pass vacuously. "
            "SECOND CHANGE IN THIS FILE, same round: `_expand_one` no longer "
            "builds its own hashed operator config. See the "
            "`planning/operator_config.py` entry below -- `BeamSearch`'s two "
            "private contributors are DELETED and the call site goes through "
            "the shared owner, which reproduces the recorded "
            "`config_hash 464cb782ea8095` exactly. No committed hash moves. "
            "NO CUDA SURFACE: a dict snapshot and `setattr`. It issues no "
            "kernel, moves no tensor and changes no reduction, so no GPU "
            "validation is owed -- and for a search whose driver sets the "
            "field up front it changes no digest, which is why D1's "
            "completed search is not invalidated by it. "
            "SECOND CHANNEL, same module, same round: "
            "`parameter_fingerprint` and `weights_disturbed`. Config is "
            "what a child INHERITS through `build_config`; WEIGHTS are "
            "what it is BUILT from, so the invariant needs both and the "
            "config half alone covered one. An operator that scores by "
            "temporarily ablating its parent -- zeroing a head's "
            "`o_proj` columns, swapping the decoder layer list -- and "
            "fails to restore it would leave every later sibling off "
            "the SHARED root expanding a damaged parent, silently. "
            "Per-parameter float64 sums computed on-device, so this is "
            "milliseconds per expansion rather than a cryptographic "
            "hash of 8 GiB of GPU-resident weights. "
            "WHAT IT CANNOT CATCH IS ASSERTED, not implied: a "
            "sum-preserving permutation slips through, and a test pins "
            "that limit so it is a known property instead of a "
            "surprise -- a guard that reads as protection without being "
            "it is worse than none. "
            "RECORDED, NOT RAISED: an operator that leaves its parent "
            "altered is a defect, but throwing mid-search would discard "
            "hours of paid expansions over something a reader can act "
            "on afterwards, so it lands in the expansion telemetry as "
            "`parent_weights_disturbed`.",
        "src/aadistill/initialization/planning/operator_config.py":
            "NEW MODULE, and `planning/fixed_path.py` beside it. THIS IS A "
            "DECLARED SEMANTIC CHANGE to what a replayed operator is applied "
            "with. "
            "THE INVARIANT: a replay must reconstruct an operator's INPUTS, "
            "not only check its output. "
            "WHAT WAS WRONG: `BeamSearch` built its hashed operator config "
            "from two private methods -- the scoring-position policy with its "
            "content, and the distribution support -- and "
            "`materialize_fixed_path`, which exists to REPLAY a path the beam "
            "produced, built its own as `{'n_calibration_items': n, "
            "**step.config}`. That is not a smaller config, it is a different "
            "one. D1's search ran under reference_topk_tail_v1 (Top-200) and "
            "supervised_target, hashing to 464cb782ea8095; the replay's "
            "hashed to 44136fa355b367, which is sha256 of `{}`. Every "
            "operator therefore reduced over the full vocabulary under the "
            "incumbent policy and computed something the pinned digests were "
            "not produced by. TWO PAID SUBRUNS, $0.98. "
            "TWO THINGS HID IT. `apply_checked` compares the config's support "
            "declaration against the context's support OBJECT, and neither "
            "was set -- so both consistently said 'full vocabulary', agreeing "
            "with each other and with nothing else. And the only symptom was "
            "a digest mismatch, whose own message says 'this is a replay "
            "mismatch, not a recoverable condition'; that reading was wrong "
            "both times. The timing is what gave it away: the same DEPTH "
            "operator, same profile, same L40S, same image and driver "
            "580.126.09 as the search, took 1178.6 s there and 1732.5 s here, "
            "because full vocabulary holds O(T*V) where the sketch holds "
            "O(T*K). "
            "WHAT CHANGED: `hashed_operator_config` and "
            "`operator_config_hash` are the ONE owner, used by both callers; "
            "`BeamSearch._position_policy_config` and "
            "`._distribution_support_config` are DELETED (59 lines), which is "
            "the complexity ratchet applied rather than two copies kept in "
            "step. `FixedPathSpec` carries `position_policy` and "
            "`distribution_support`; `FixedPathStep` carries "
            "`expected_config_hash`, checked BEFORE the operator runs and "
            "raising `FixedPathConfigMismatch` -- deliberately a different "
            "exception from the output pin, because one means the mechanism "
            "did not reproduce the inputs (ordinary, repair it) and the other "
            "means it did and the output still differs (material, stop). "
            "NO COMMITTED HASH MOVES, and that is checked rather than hoped: "
            "the shared owner reproduces D1's recorded 464cb782ea8095 "
            "exactly, both new spec fields are OMITTED from `as_dict` at the "
            "incumbent, `expected_config_hash` is absent from a step that "
            "pins nothing, and `n_calibration_items` stays excluded from the "
            "hash. 987 initialization tests pass unchanged. "
            "NO CUDA SURFACE: dictionary construction and a sha256. It issues "
            "no kernel and moves no tensor, so no GPU validation is owed -- "
            "but it DECIDES what a kernel is asked to compute, which is why "
            "it is declared here rather than treated as plumbing. "
            "`tests/initialization/test_operator_config_one_owner.py` is "
            "mutation-verified: reverting the executor to its own builder "
            "turns it red.",
        "src/aadistill/initialization/planning/fixed_path.py":
            "THE OTHER HALF of the `planning/operator_config.py` entry above, "
            "and a DECLARED SEMANTIC CHANGE in its own right because this is "
            "the file that decides what a replayed operator computes. "
            "`FixedPathSpec` gains `position_policy` and "
            "`distribution_support` -- the scoring protocol a path was "
            "produced under, and therefore the one it must be replayed under, "
            "both defaulting to the incumbent and both OMITTED from "
            "`as_dict` there so no historical `spec_hash` moves. "
            "`FixedPathStep` gains `expected_config_hash`, the identity of "
            "the operator INPUTS, absent from the serialization when unset "
            "for the same reason. The executor builds its config through the "
            "shared owner instead of `step_operator_config` (which stays, "
            "because a C3 test consumes it as the narrower helper it is), "
            "passes the support into `OperatorContext` so `apply_checked` "
            "compares a real declaration against a real object rather than "
            "two unset defaults, and refuses a config disagreement BEFORE "
            "`impl.execute` -- a dictionary comparison in front of an "
            "operator that took 1732 s. "
            "WHY IT MATTERS HERE and not as plumbing: a replay that "
            "reconstructs its inputs differently from the run it replays is "
            "not a replay, and its digest mismatch is evidence about the "
            "harness rather than about the artifact. Two paid subruns were "
            "read the other way. "
            "NO CUDA SURFACE of its own: it issues no kernel and performs no "
            "reduction. It selects the configuration under which the "
            "operators do, which is why the GPU validation this round owes is "
            "the replay itself -- the eight pinned digests are the test.",
     }),
    ("e6069cf31ecaec71657f41c5d977a004fa3e4a04",
     "information-architecture migration: grouping-aware closure resolution",
     {
        "src/aadistill/governance/closure.py":
            "_resolve_through_a_grouping_directory: the grouping-directory "
            "resolution generalizes from exactly one intervening level to a "
            "bounded chain of PURE grouping directories -- a grouping "
            "directory is one without __init__.py; a directory that has one "
            "is a package and already resolved by the direct candidates. "
            "This is what lets `stages.d_series` resolve through "
            "`scripts/stages/stage-1/families/d_series/` while the function "
            "still reads no directory name and recognises no convention. "
            "INTERNAL_ROOTS follows the application package renames "
            "(`experiments` -> `stages`/`shared`, plus `maintenance`): which "
            "import roots are repository-internal is application layout, and "
            "the 2026-10-08 migration moved that layout. "
            "NO CUDA SURFACE: it issues no kernel and performs no reduction; "
            "it is the static walker grants derive executable identity from, "
            "and both executable-closure snapshots were regenerated and "
            "verified against the new tree in the same round.",
        "src/aadistill/initialization/planning/recovery.py":
            "observe_recovery_protocol gains an optional `resolve_path` "
            "callable (default None = identity), the P3 seam through which "
            "an application layer tells the reusable observer where prior "
            "attempts' evidence lives after a repository relocation. The "
            "core names no path and no relocation table; the caller supplies "
            "the resolution. With the parameter omitted the function is "
            "byte-for-byte the old behaviour. "
            "NO CUDA SURFACE: filesystem reads and JSON parsing only; it "
            "issues no kernel and performs no reduction.",
     }),
    ("69920a19cca4e61f7413faf161df16ab6796c68f",
     "pre-vocabulary row selection: prediction_rows=scored_v1",
     {
        "src/aadistill/initialization/execution.py":
            "ExecutionConfig gains `prediction_rows` (`all_v1` default, "
            "`scored_v1`) and OPTIONAL_FINGERPRINT_FIELDS. At the default the "
            "trace and the fingerprint carry no new key, so every recorded "
            "execution identity is byte-identical; `scored_v1` forks the "
            "fingerprint. Validation refuses an unknown value.",
        "src/aadistill/initialization/specs/materialization.py":
            "numerical_execution_fingerprint hashes OPTIONAL_FINGERPRINT_FIELDS "
            "only when present; the five-field preimage is unchanged when they "
            "are absent (a test derives it independently).",
        "src/aadistill/initialization/specs/arch.py":
            "Capability.OUTPUT_HEAD and two ArchitectureAdapter methods, "
            "`final_hidden_states` and `output_logits`, whose defaults raise "
            "UnsupportedCapability. No existing method changes.",
        "src/aadistill/initialization/adapters/qwen3.py":
            "Qwen3 declares OUTPUT_HEAD and implements the two methods as "
            "`model.model(...).last_hidden_state` and `model.lm_head(...)` -- "
            "the factorization Qwen3ForCausalLM.forward itself performs. No "
            "existing method changes. ON THE HISTORICAL SURFACE: the 7027a8f4 "
            "validation does NOT cover these two methods, and nothing here "
            "claims it does.",
        "src/aadistill/initialization/scoring/rows.py":
            "NEW: scored-row selection -- backbone over the whole sequence, "
            "output head on the selected prediction rows only (causal shift "
            "`hidden[:, :-1]`), row-major split/scatter back to the dense "
            "layout.",
        "src/aadistill/initialization/scoring/support.py":
            "the per-item reduction of `sketch_forward_kl_mean_batch` is split "
            "out as `masked_item_means`, operation for operation, so the "
            "scored-row path forms its per-item means with the same code. The "
            "batched function is that call composed with `sketch_forward_kl`.",
        "src/aadistill/initialization/operators/depth/causal_kl_greedy.py":
            "a `scored_v1` branch on the reference-support path only: reference "
            "sketches and candidate KL over the scored rows, per-item means via "
            "`masked_item_means`; full_vocab_v1 + scored_v1 is refused. The "
            "all-rows branches, trace and reference-cache decision are "
            "unchanged field for field at the default. The operator signature "
            "is unchanged: the capability is checked at run time, not "
            "declared, so no DEPTH state id forks.",
        "src/aadistill/initialization/planning/metrics.py":
            "StateEvaluator: a `scored_v1` path that projects only each item's "
            "weighted rows for teacher and candidate, hands the reducer the "
            "matching targets/tags/weights, and restores the two counts "
            "(`positions`, per-tag positions) from the full masks; refused "
            "without declared numerics. `_logit_pairs` yields a fourth element "
            "(None on the historical paths). "
            "CUDA: CPU-verified only (tests/initialization/"
            "test_prediction_row_selection.py); the GPU equivalence of the "
            "scored path is owed by the R0 validation in "
            "phase_d1/analyses/d1_followup_technical_review_and_next_round.md.",
     }),
    ("d83def1a595836961a0e2e79daa3af77662da2b6",
     "student-confidence scoring objectives (D2/D3 contract, 2026-10-13)",
     {
        "src/aadistill/initialization/scoring/objective.py":
            "NEW: `ScoringObjective` with two forms (student-uncertainty-"
            "weighted KL; KL minus a student-confidence reward), the student's "
            "own Top-K conditional entropy, the fixed-denominator per-item "
            "reducer and the binary-weight refusal. Generic: no K, lambda, "
            "experiment or model value. Used only when an objective is "
            "declared.",
        "src/aadistill/initialization/scoring/support.py":
            "`sketch_forward_kl_terms` returns the KL AND the candidate "
            "log-normalizer it already computed; `sketch_forward_kl` is its "
            "first element, operation for operation. "
            "`distortion_on_reference_support` gains an optional "
            "`position_sink` that reads each block's KL and log-normalizer; "
            "absent, the arithmetic is unchanged.",
        "src/aadistill/initialization/scoring/protocol_identity.py":
            "ReductionSemantics gains an optional `scoring_objective`, "
            "serialized only when set, so every existing measurement protocol "
            "id is byte-identical.",
        "src/aadistill/initialization/planning/operator_config.py":
            "`scoring_objective_config`: the objective joins the hashed "
            "operator config only for implementations declaring "
            "`consumes_scoring_objective`; `{}` otherwise, so no historical "
            "config hash moves.",
        "src/aadistill/initialization/operators/base.py":
            "OperatorContext.scoring_objective (default None); the class flag "
            "`consumes_scoring_objective` (NOT in `signature()`, so no "
            "implementation signature hash moves); `execute` refuses a "
            "declared objective that disagrees with the handed one, or one "
            "declared on a non-consuming operator.",
        "src/aadistill/initialization/operators/depth/causal_kl_greedy.py":
            "consumes a declared objective on all three reference-support row "
            "paths: the candidate's own Top-K entropy from the SAME candidate "
            "forward, per-item fixed-denominator means, per-candidate "
            "component records in artifacts. Refused on full_vocab_v1. With "
            "no objective the historical branches are unchanged.",
        "src/aadistill/initialization/planning/metrics.py":
            "StateEvaluator(scoring_objective=...): `_ObjectiveAccumulator` "
            "forms the objective from the reducer's position sink and the "
            "candidate logits, adding `state.objective.*`; the KL metrics are "
            "unchanged (tested equal). Refused on full_vocab_v1 and with "
            "continuous position weights.",
        "src/aadistill/initialization/planning/search.py":
            "SearchConfig.scoring_objective (absent from as_dict when None); "
            "plumbed to the operator config and context; refuses a measurer "
            "or a measurement under another objective and a ranking policy "
            "that does not rank on `state.objective.*` exactly when an "
            "objective is declared.",
        "src/aadistill/initialization/planning/fixed_path.py":
            "FixedPathSpec.scoring_objective (absent from as_dict when None), "
            "passed to the operator config and context so a path replays "
            "under the objective it ran with.",
     }),
    ("5fc5150dafea2ce06a1e5d1c26878a9c0e9ae4dc",
     "D2/D3 independent review: KL-path aggregation and joint diagnostics",
     {
        "src/aadistill/initialization/scoring/objective.py":
            "the objective identity's aggregation field becomes "
            "`kl_path_weighting_per_consumer/v2` (was item-equal in state "
            "evaluation); `add_joint_histograms` records confidence x KL-grid "
            "and confidence x Top-K-mass counts over scored positions. No "
            "threshold in code; nothing reads the grid to decide.",
        "src/aadistill/initialization/planning/metrics.py":
            "`_ObjectiveAccumulator` aggregates across items with the KL-only "
            "path's weighting (T_x-weighted within a sub-type, critical classes "
            "pooled over items) and reports the raw KL under it, which equals "
            "state.teacher_kl.* and state.critical_token_kl (tested). KL-only "
            "metrics and every path without an objective unchanged.",
        "src/aadistill/initialization/operators/depth/causal_kl_greedy.py":
            "records the joint histograms per candidate subset under an "
            "objective. No change without one.",
     }),
    ("88fdcddc5d99fe8e007717f53952adf46900c9cf",
     "post-revision-3 review: the reference cache's hoarded-memory fallback",
     {
        "src/aadistill/initialization/operators/depth/causal_kl_greedy.py":
            "`_available_memory_bytes` calls `torch.cuda.empty_cache()` before "
            "`mem_get_info` on CUDA, so the reference-cache admission is no "
            "longer sized against blocks the allocator holds unused (D1's "
            "search: 15/16 DEPTH expansions recomputed with 36 GiB "
            "reclaimable). THIS IS A DECLARED SEMANTIC CHANGE to the admission "
            "decision and the wall clock; no tensor, kernel, score or identity "
            "moves. GPU validation is owed: stage L's DEPTH pair runs under a "
            "deliberately hoarded pool and records the cache mode. The "
            "Top-K sketch cache also records `memory_after_probe` beside "
            "`memory_before` (diagnostic only).",
     }),
    ("ceaa2c6bf894a297a26c434c481c612a15cd6bdc",
     "D2 scientific redesign: frozen-teacher-confidence-weighted root KL",
     {
        "src/aadistill/initialization/scoring/objective.py":
            "the consumption rules `objective_consumed_by`, "
            "`statistics_weighted_by_root`, `root_reference_needed`; "
            "new generic form `reference_confidence_weighted_kl` (g = c x KL, "
            "c = 1 - H/log|V| from the REFERENCE's full-vocabulary entropy, "
            "`full_vocabulary_entropy` float32 and chunked), with "
            "`kl_reference` and `weights_activation_statistics` identity "
            "fields that the student forms refuse; `entropy_top_k` becomes "
            "optional. The student forms' as_dict, hashes and arithmetic are "
            "unchanged (D2-superseded 063bafd4 and D3 7b254538 tested).",
        "src/aadistill/initialization/scoring/reference_store.py":
            "NEW: the ROOT reference store -- the root's Top-K + tail sketch, "
            "full-vocabulary entropy and confidence per calibration item, "
            "built once from the root over the canonical batches.",
        "src/aadistill/initialization/scoring/batches.py":
            "ActivePositions takes optional per-item token multipliers and "
            "serves continuous token weights (`token_weights_for`, "
            "`token_weights_for_item`); the mask accessors still refuse "
            "continuous weights. Without multipliers nothing changes.",
        "src/aadistill/initialization/calibration/batching.py":
            "`active_weights`: the weighted sibling of `active_rows`.",
        "src/aadistill/initialization/statistics/collect.py":
            "`token_weights` path: every accumulator weighted, zero weights "
            "dropped like padding, `residual_weight` in the state only when "
            "weighted; `statistics_denominator`; `residual_covariance` divides "
            "by it. Unweighted passes are byte-identical (no new op on their "
            "path).",
        "src/aadistill/initialization/transforms/project.py":
            "`uncentered_moment` and `ffn_neuron_importance` divide by "
            "`statistics_denominator` (the integer count when unweighted).",
        "src/aadistill/initialization/operators/attention/gqa/_statistics.py":
            "`token_weights` path for the per-head second moment and "
            "`attn_token_weight`; `head_write_energy` divides by it when "
            "present. Unweighted passes unchanged.",
        "src/aadistill/initialization/operators/_common.py":
            "`statistics_positions` (the policy's positions, times the root "
            "store's confidence when the objective weights statistics); "
            "`collect_activation_stats` routes continuous weights to the "
            "collectors' `token_weights`.",
        "src/aadistill/initialization/operators/ffn/dense/activation_importance.py":
            "`consumes_reference_weighted_statistics = True` (NOT in "
            "signature()); positions from `statistics_positions`. Under every "
            "objective that does not weight statistics, unchanged.",
        "src/aadistill/initialization/operators/width/residual/global_pca.py":
            "as FFN; the local-metric detail adds `stats_token_weight` only "
            "when weighted.",
        "src/aadistill/initialization/operators/attention/gqa/activation_importance.py":
            "as FFN; the weighted loop on both the per-item and packed paths; "
            "the trace adds `calibration_token_weight` only when weighted.",
        "src/aadistill/initialization/operators/base.py":
            "OperatorContext.root_reference (default None); the class flag "
            "`consumes_reference_weighted_statistics`; `execute` uses "
            "`objective_consumed_by` and refuses a root-reading objective "
            "handed no store.",
        "src/aadistill/initialization/operators/depth/causal_kl_greedy.py":
            "under an objective whose KL reference is the ROOT: the reference "
            "sketch and the weights come from the store on all three row "
            "paths, the local reference becomes `root_reference`, and round 0 "
            "also reduces every candidate against the intact parent "
            "(diagnostic `parent_kl`, one parent reference pass). Every other "
            "path unchanged.",
        "src/aadistill/initialization/planning/operator_config.py":
            "`scoring_objective_config` asks `objective_consumed_by` (defined "
            "in scoring/objective.py beside `statistics_weighted_by_root` and "
            "`root_reference_needed`, re-exported here; kept out of planning "
            "so operators -> planning is no package cycle). Configs of every "
            "existing objective unchanged.",
        "src/aadistill/initialization/planning/metrics.py":
            "under the reference-confidence form the state evaluator computes "
            "the teacher's full-vocabulary entropy once per item and the "
            "accumulator records the form's own components; the student forms "
            "are unchanged.",
        "src/aadistill/initialization/planning/search.py":
            "one root store per profile, built from the root on first need, "
            "handed to the consuming operators; the statistics cache key adds "
            "the weighting store's identity only for weighted passes; "
            "telemetry records store builds and a DEPTH parent-reference "
            "cache. A root-reading objective on full_vocab_v1 is refused.",
        "src/aadistill/initialization/planning/fixed_path.py":
            "builds every store a replay needs from the root before step 0; "
            "a replay without the root needs them supplied; the weighted "
            "statistics key term as in the search.",
     }),
    ("16d6728583adbcbb69abf738d9d171b850abbe45",
     "D2 revision-6 review: GPU validation chain and acceptance protocol",
     {
        "src/aadistill/initialization/operators/depth/causal_kl_greedy.py":
            "under a root-reference objective, the round-0 parent-KL "
            "diagnostic's reductions are timed into "
            "`artifacts.timing.parent_kl_seconds` (operational only, outside "
            "every metric, hash and identity) so the D2 GPU validation can "
            "measure the diagnostic's cost apart from the decision's. No "
            "score, choice or path changes.",
        "src/aadistill/initialization/operators/ffn/dense/activation_importance.py":
            "under weighted statistics only, the local-metric detail adds "
            "`stats_tokens` and `stats_token_weight` (the denominator the "
            "collector divided by), as WIDTH already does, so the D2 GPU "
            "validation's integrity gate can check it against the weight sum. "
            "Unweighted records are key-for-key unchanged; no selection moves.",
     }),
    ("7f55420695c087d15fcd54ff071ce52605d6781d",
     "D2 v3: teacher Top-K confidence x union Top-K KL",
     {
        "src/aadistill/initialization/scoring/support.py":
            "a THIRD support, reference_student_union_topk_tail_v1: "
            "deterministic Top-K (value desc, index asc), the union-support "
            "forward/reverse KL with exact retrieval of the reference's "
            "candidate-only entries, the K+1 Top-K-plus-tail entropy, and the "
            "union six-quantity reducer. reference_topk_tail_v1's sketch and "
            "reducers keep their arithmetic (sketch_reference factored into a "
            "shared body; same operations).",
        "src/aadistill/initialization/scoring/objective.py":
            "a new form, reference_topk_confidence_weighted_union_kl (K+1 "
            "reference confidence x union KL), its components and its "
            "support-pairing rule. Every existing form's identity, integrand "
            "and components are unchanged.",
        "src/aadistill/initialization/scoring/output_head.py":
            "NEW: the output head as a value (float32 logits of every entry, "
            "or of chosen entries) behind Capability.OUTPUT_HEAD_LINEAR.",
        "src/aadistill/initialization/scoring/reference_store.py":
            "the union store: root final hidden states and float32 "
            "log-normalizers kept for retrieval, deterministic sketch from the "
            "float32 head, K+1 confidence, a union identity with the "
            "executed build. The historical store and identity are unchanged.",
        "src/aadistill/initialization/specs/arch.py":
            "Capability.OUTPUT_HEAD_LINEAR and "
            "ArchitectureAdapter.linear_output_head (raises by default).",
        "src/aadistill/initialization/adapters/qwen3.py":
            "Qwen3 declares OUTPUT_HEAD_LINEAR and returns its lm_head as a "
            "LinearOutputHead. No existing method changes.",
        "src/aadistill/initialization/operators/depth/causal_kl_greedy.py":
            "under the union support (only with the union form), every DEPTH "
            "path reduces the union KL against the root store with "
            "retrieval and records its evidence; the support/objective "
            "pairing is refused otherwise. Other supports unchanged.",
        "src/aadistill/initialization/planning/metrics.py":
            "under the union support the state evaluator builds a teacher "
            "union store once at prime_reference and evaluates candidates "
            "against it (no teacher forward per evaluation); pairing refused "
            "otherwise. Other supports unchanged.",
        "src/aadistill/initialization/planning/search.py":
            "root stores carry the objective in their identity; the "
            "support/objective pairing is refused at construction.",
        "src/aadistill/initialization/planning/fixed_path.py":
            "root stores carry the objective in their identity; a fixed path "
            "refuses an unpaired support/objective.",
     }),
    ("8e8ae8490c7a8de9d70f33d0ffc2685329706a4c",
     "D2 screening final review: host placement for exact image admission",
     {
        "src/aadistill/infrastructure/session_runner.py":
            "`SessionRunner.placement()` and its one use in `create`: an "
            "OPTIONAL `--country-code` a launcher may declare, passed to the "
            "provider create. THIS IS A DECLARED SEMANTIC CHANGE to the create "
            "command line, inert by default: a launcher declaring no country "
            "produces the command it always did. It narrows where hosts are "
            "drawn; host admission still decides what is accepted. Five "
            "screening draws landed in SE/US on 580.x drivers while the "
            "protocol's 595.91.07 hosts were in AU.",
     }),
    ("ee52376c4cc07dc06e9e2a1aaf9ac0d66837febf",
     "new D3: a declared, versioned DEPTH KL reference",
     {
        "src/aadistill/initialization/scoring/kl_reference.py":
            "NEW MODULE: the `kl_reference` operator-config key. THIS IS A "
            "DECLARED SEMANTIC CHANGE by construction. Absent means the "
            "historical parent reference and is never written, so no recorded "
            "config or state id moves; `root_reference/v1` declares the stored "
            "lineage root. The explicit default, an unknown value, an operator "
            "that does not accept one and a declaration beside a consumed "
            "objective are refused.",
        "src/aadistill/initialization/scoring/objective.py":
            "`root_reference_needed` takes the operator CONFIG and answers True "
            "for a declared root KL reference. THIS IS A DECLARED SEMANTIC "
            "CHANGE, inert without a declaration: every objective-driven "
            "answer is unchanged.",
        "src/aadistill/initialization/scoring/reference_store.py":
            "`root_reference_identity(execution=)` binds the numerical "
            "protocol into a non-union identity (absent: the historical "
            "identity byte for byte); `store_execution`; "
            "`RootReferenceStore.require_execution`; `decision()` carries the "
            "identity. THIS IS A DECLARED SEMANTIC CHANGE to what a store can "
            "declare and refuse.",
        "src/aadistill/initialization/planning/operator_config.py":
            "`hashed_operator_config` validates a declared KL reference where "
            "every caller builds the config. THIS IS A DECLARED SEMANTIC "
            "CHANGE: one new refusal class; undeclared configs are unchanged "
            "(q2's four recorded config hashes re-derive).",
        "src/aadistill/initialization/planning/fixed_path.py":
            "THIS IS A DECLARED SEMANTIC CHANGE, in four parts. (a) A step's "
            "declared KL reference reaches `root_reference_needed`, and the "
            "store acquisition is one function (`_acquire_root_references`) "
            "that binds the execution protocol into a store read only by a "
            "declared reference. (b) A SUPPLIED store is checked: profile, "
            "support and, given `root_identity`, its root. (c) "
            "`FixedPathSpec` refuses an undeclarable reference at "
            "construction. (d) `SELECTION_ARTIFACTS` gains DEPTH's round "
            "tables and per-candidate records, and `StepResult.operations` "
            "carries timing and cache decisions, both presence-filtered.",
        "src/aadistill/initialization/operators/base.py":
            "`accepts_kl_reference` (outside `signature()`, so no "
            "implementation identity moves) and `execute` refusing an "
            "undeclarable reference or a declared root with no store. THIS IS "
            "A DECLARED SEMANTIC CHANGE: new refusals only.",
        "src/aadistill/initialization/operators/depth/causal_kl_greedy.py":
            "THIS IS A DECLARED SEMANTIC CHANGE. Under a declared "
            "`root_reference/v1` the decision KL is measured against the "
            "stored ROOT (fail-closed on items, profile, support and "
            "execution) and the intact parent's KL of EVERY candidate is "
            "recorded as a diagnostic the selection never reads. The parent "
            "path is unchanged: the round-0 parent diagnostic under an "
            "objective moved from inside its branch to after it, computing "
            "the same values. Owes GPU execution: the D3 structural session "
            "is that run.",
     }),
    #: Declared after the fact: the D-series closure squash (32246d12)
    #: carried this module undeclared and left this check red on `main`.
    ("f36e322d0a468d4ac1233514c9f18ac11dda9b03",
     "D-series closure: a selected forward baseline",
     {
        "src/aadistill/initialization/baseline.py":
            "NEW MODULE: a versioned baseline record plus a sha256-bound "
            "selection, parsed into the objects a session is built from. THIS "
            "IS A DECLARED SEMANTIC CHANGE by construction; it changes no "
            "existing path. It refuses an operator id, objective, support or "
            "hash the core does not ship, and returns a recorded artifact "
            "only for the execution fingerprint it was materialized under.",
     }),
    ("32246d126ee8b6920a9282a0793dfa81d2f47fae",
     "Stage-0 calibration volume: evaluation isolation by key",
     {
        "src/aadistill/evaluation/isolation.py":
            "NEW MODULE: `key_overlaps` counts the shared keys between named "
            "item roles under caller-supplied key functions, and "
            "`require_disjoint` raises `IsolationViolation` for a required "
            "pair that shares any. THIS IS A DECLARED SEMANTIC CHANGE by "
            "construction; nothing existing calls it, and every key, role and "
            "required pair comes from the caller.",
     }),
    ("e5fb30ae22124c0e3803c850d7fa429888922c9e",
     "Permanent evaluation registry",
     {
        "src/aadistill/evaluation/eval_registry.py":
            "NEW MODULE: `verify` / `require_intact` compare an evaluation set's "
            "files with the manifest the registry authorizes (sha256, size, "
            "unlisted and withheld files, an authorization on every protected "
            "identity) and raise `EvalSetIntegrityError`; `capability_table` "
            "reports per capability without pooling and never scores an "
            "unsupported, withheld or unrun unit as zero. THIS IS A DECLARED "
            "SEMANTIC CHANGE by construction; it names no set, benchmark, stage "
            "or path. NO CUDA SURFACE: hashing and JSON only.",
     }),
    ("537852364161b0d134f76095b89798f4fce930b8",
     "Stage-0 search cost: DEPTH prefix reuse, device-side validation, pruned-state resume",
     {
        "src/aadistill/initialization/execution.py":
            "NEW EXECUTION FIELD `depth_prefix_reuse` (default False): in "
            "`as_trace` only when True, never in `as_fingerprint`, so no "
            "materialization identity moves. THIS IS A DECLARED SEMANTIC CHANGE "
            "of execution only; the claim that it moves no byte is the CUDA "
            "bench's (runs/bench_20261019_051316: bit-identical tables, removal "
            "order and child bytes).",
        "src/aadistill/initialization/statistics/contribution.py":
            "NEW `captured_block_inputs` (bypass + record each surviving "
            "block's input), `resumed_after_block` (bypass up to the first "
            "block after `start` and inject its recorded input), `has_suffix`; "
            "`greedy_removal(score_round=...)` scores a round at once with the "
            "same table, tie-break and callbacks. Default paths unchanged. THIS "
            "IS A DECLARED SEMANTIC CHANGE; CUDA SURFACE: forward pre-hooks on "
            "decoder blocks, validated bit-identical on an A100.",
        "src/aadistill/initialization/operators/depth/causal_kl_greedy.py":
            "`score_round` on the forward baseline's path only (scored rows, "
            "KL-only, parent reference, no observer) when "
            "`ExecutionConfig.depth_prefix_reuse`: the scored-rows branch's "
            "arithmetic, line for line, per candidate and micro-batch, with "
            "the prefix taken from one capture forward. The historical "
            "per-candidate `score` is unchanged and remains the default. THIS "
            "IS A DECLARED SEMANTIC CHANGE of execution; CUDA SURFACE.",
        "src/aadistill/initialization/planning/search.py":
            "`BeamSearch(validate_on_search_device=False)`: runtime only; when "
            "True the produced child is moved to the search device for the "
            "save/reload check and moved back. `_restore` also accepts a "
            "PRUNED record whose checkpoint bytes are still on disk "
            "(prune_weights=False), re-identified exactly like a MEASURED one. "
            "THIS IS A DECLARED SEMANTIC CHANGE; identities, measurements and "
            "rankings are unchanged (bench: same state id, digest and "
            "evaluation).",
     }),
    ("96213bb8816f98f7e5748eb4d5f11665fd928035",
     "Stage-0 final closeout: provider resources reconciled before any create",
     {
        "src/aadistill/infrastructure/provider.py":
            "NEW `AccountResources`, `RunPodProvider.account_resources` (every "
            "pod of any status and every network volume, read-only; an "
            "unreadable listing is `known=False`), `SimulatedProvider` knobs "
            "(default: an empty account) and `reconcile_account(provider, "
            "accounted)`. THIS IS A DECLARED SEMANTIC CHANGE: a new provider "
            "query. NO CUDA SURFACE.",
        "src/aadistill/infrastructure/session.py":
            "NEW `BudgetSpec.accounted_provider_resources` (default empty): the "
            "ids a session's records expect to find alive. THIS IS A DECLARED "
            "SEMANTIC CHANGE of the spec. NO CUDA SURFACE.",
        "src/aadistill/infrastructure/session_runner.py":
            "NEW `check_account_resources`, ON BY DEFAULT in `run()` between "
            "the funds gate and the prechecks: refuses at $0 while the account "
            "holds a pod or network volume the session does not account for, "
            "or cannot be listed. THIS IS A DECLARED SEMANTIC CHANGE of launch "
            "behaviour: a session that ran beside an undeclared resource now "
            "refuses. NO CUDA SURFACE.",
     }),
    ("2a8bae7848f99076eded2a7c6bf7038f166247c4",
     "Stage-2 reasoning data at $0: nested ladders, never-cut packing, target quality",
     {
        "src/aadistill/data/nested_ladder.py":
            "NEW MODULE: `nested_order` (largest-remainder interleave of "
            "caller-declared strata, salted family round-robin inside each), "
            "`cut_rungs`, `composition_capacity`, `rung_accounting`, "
            "`require_nested` and `build_ladder` (with a composition-matched "
            "reserve that never takes a family's last unit). THIS IS A "
            "DECLARED SEMANTIC CHANGE by construction; nothing existing calls "
            "it, and every stratum, family, size and rung comes from the "
            "caller. NO CUDA SURFACE.",
        "src/aadistill/data/target_quality.py":
            "NEW MODULE (v2): `assess` keeps every ending, protocol, answer "
            "(with the check's scope), step-verification and named-observation "
            "record of a teacher candidate apart and applies a caller-declared "
            "`AcceptancePolicy`; `select_target` takes the "
            "lowest accepted index (never length); `summarize`. THIS IS A "
            "DECLARED SEMANTIC CHANGE by construction; verifiers and the "
            "engine's stop-reason vocabulary are injected. NO CUDA SURFACE.",
        "src/aadistill/data/sessions.py":
            "NEW `pack_best_fit` (best-fit-decreasing per system-prompt group, "
            "never truncating, same-source sessions never sharing a block) and "
            "its `_finish_block`. `pack_group` and `pack_sessions` are "
            "unchanged, so every historical pack's bytes are unchanged. THIS IS "
            "A DECLARED SEMANTIC CHANGE: a new packing path. NO CUDA SURFACE.",
        "src/aadistill/evaluation/isolation.py":
            "NEW `ngrams`, `ngram_index` (optional document-frequency filter "
            "for template n-grams) and `ngram_containment`; `key_overlaps` and "
            "`require_disjoint` unchanged. THIS IS A DECLARED SEMANTIC CHANGE: "
            "a new near-duplicate screen whose n and threshold are the "
            "caller's. NO CUDA SURFACE.",
        "src/aadistill/training/accounting.py":
            "NEW MODULE: `training_accounting` counts U (unique supervised), E "
            "(exposure with repetition), C (FLOPs over executed positions via "
            "`runtime.cost.forward_flops_per_token`, student fwd+bwd and "
            "teacher fwd), steps and supervised positions per step, mirroring "
            "the trainer's ceil step rule (or a fixed step count), and KD "
            "positions by prompt / reasoning / answer; `consumed_exposure` sums "
            "the blocks a run actually consumes in a given order; "
            "`match_schedule` sets one step count and per-pack blocks per step "
            "by a fixed rule. THIS IS A DECLARED SEMANTIC CHANGE by "
            "construction; nothing in training calls it. NO CUDA SURFACE.",
        "src/aadistill/data/code_exec.py":
            "NEW MODULE (v2): `run_asserts` passes only when every declared "
            "test ran and passed, reported by a driver over a private pipe "
            "under a per-run nonce (zero tests, early and hard exits fail); "
            "`run_stdio` compares the WHOLE stdout and fails on the output "
            "limit; both run the base interpreter with `-I` under CPU, memory, "
            "file-size and wall-clock limits; `bwrap_sandbox` (no network, no "
            "environment, only /usr, the interpreter prefix and the work dir) "
            "and `probe_sandbox` (a canary reporting what it can reach). THIS "
            "IS A DECLARED SEMANTIC CHANGE by construction. NO CUDA SURFACE.",
        "src/aadistill/evaluation/paired_stats.py":
            "NEW `cluster_bootstrap`: a percentile interval resampling whole "
            "clusters within strata, reporting a degenerate distribution and "
            "the informative clusters; `paired_bootstrap_ci`, `mcnemar_counts` "
            "and `joint_rate` unchanged. THIS IS A DECLARED SEMANTIC CHANGE: a "
            "new statistic whose level, strata and thresholds are the caller's. "
            "NO CUDA SURFACE.",
     }),
    ("03d087c18b21f488e6bd96e61f69820c548e8c3e",
     "H1 P1t closeout: code verifier v3 and caller-owned step-time facts",
     {
        "src/aadistill/data/code_exec.py":
            "v3 (`CODE_EXEC_SCHEMA` .../v3): the assert driver binds every "
            "primitive its verdict depends on as locals of one function before "
            "any setup, program or test code runs, keeps no report or nonce in "
            "module globals, and fails a run as `tampered` when the program or "
            "a test rebinds a builtin, replaces the builtins the tests resolve "
            "through, installs a trace or profile hook or leaves a thread "
            "running. v2 recorded `assert False` as passed after "
            "`builtins.exec` was replaced. THIS IS A DECLARED SEMANTIC CHANGE "
            "of a verdict; `run_stdio`, the limits and the sandbox are "
            "unchanged. NO CUDA SURFACE.",
        "src/aadistill/infrastructure/budget.py":
            "REMOVED `MEASURED_STEP_SECONDS` and `SUPERSEDED_STEP_SECONDS` (a "
            "Stage-3 L40S measurement; now `scripts/shared/step_times.py`). "
            "`plan_session(step_time_floor=None, superseded_step_seconds=())`: "
            "the floor and the superseded figures are the caller's, with no "
            "built-in default. THIS IS A DECLARED SEMANTIC CHANGE: a caller "
            "that passes no floor is no longer refused below 4.15 s/step. "
            "NO CUDA SURFACE.",
        "src/aadistill/infrastructure/session_runner.py":
            "NEW `marker_terminal`; the poll loop reads the status once more when "
            "the liveness probe finds the driver exited, so a marker written "
            "between the status read and the probe decides the session instead of "
            "DRIVER_EXITED. THIS IS A DECLARED SEMANTIC CHANGE of a terminal "
            "classification. NO CUDA SURFACE.",
        "src/aadistill/infrastructure/session.py":
            "NEW `BudgetSpec.step_time_floor` and "
            "`BudgetSpec.superseded_step_seconds` (defaults None and ()), "
            "passed through to `plan_session`. THIS IS A DECLARED SEMANTIC "
            "CHANGE of the spec. NO CUDA SURFACE.",
     }),
    ("d5f1c6f2a89471f99d9477b3b39e11178998b47b",
     "Research A (hybrid teacher modes) and B (projected residual) at $0",
     {
        "src/aadistill/evaluation/behavior.py":
            "NEW `THINK_STATES`, `template_think_state`, `record_think_state`; "
            "`split_generation(think_state=...)` and `score_sample(think_state=...)` "
            "add the `preclosed` state (a hybrid template's empty closed think "
            "block: no delimiter allowed in the continuation, the body is the "
            "answer); every split now also reports `think_state`. Absent the "
            "argument every path is the historical one. THIS IS A DECLARED "
            "SEMANTIC CHANGE of protocol parsing. NO CUDA SURFACE.",
        "src/aadistill/evaluation/strict_answer.py":
            "`protocol_valid(think_state=...)`; `score_numeric` reads the record's "
            "state through `record_think_state` (identical for every record without "
            "`think_state`). THIS IS A DECLARED SEMANTIC CHANGE. NO CUDA SURFACE.",
        "src/aadistill/evaluation/capability.py":
            "`_shared` reads the record's state through `record_think_state`; "
            "identical for every record without `think_state`. THIS IS A DECLARED "
            "SEMANTIC CHANGE. NO CUDA SURFACE.",
        "src/aadistill/evaluation/usable_rollout.py":
            "`components(think_state=...)` passed to the protocol check and the "
            "answer split. THIS IS A DECLARED SEMANTIC CHANGE. NO CUDA SURFACE.",
        "src/aadistill/training/train.py":
            "NEW `batch.context_strategy`: `cross_context` (the default, every "
            "logged run's path, unchanged) or `document_isolated`, whose blocks "
            "carry per-document position ids forwarded to student and teacher so "
            "transformers builds a block-diagonal causal mask; refused unless the "
            "strategy and the blocks agree; recorded in every step's metrics. THIS "
            "IS A DECLARED SEMANTIC CHANGE of training; CUDA SURFACE: the attention "
            "mask on the real models, owed to a GPU validation.",
        "src/aadistill/data/token_documents.py":
            "NEW MODULE: token-in/token-out teacher documents, the template's "
            "generation suffix and message terminator, both context strategies "
            "(`pack_isolated`, `pack_cross_context`, `pack_documents`), "
            "`context_exposure` and `isolation_report`. NO CUDA SURFACE.",
        "src/aadistill/initialization/adapters/projected_residual.py":
            "NEW MODULE: the `aad_projected_residual` family (full-width residual, "
            "per-layer projection), `fold_to_qwen3`, `projection_orthogonality`, "
            "explicit `register_auto_classes`. CUDA SURFACE: a new model, owed to "
            "a GPU validation.",
        "src/aadistill/initialization/transforms/projected_residual.py":
            "NEW MODULE: `select_full_width`, `SublayerStatsCollector`, "
            "`projection_basis`, `materialize_projected`. CUDA SURFACE: forward "
            "hooks on the parent's blocks, owed to a GPU validation.",
        "src/aadistill/models/cost_model.py":
            "NEW MODULE: exact parameter counts and analytic FLOPs. NO CUDA SURFACE.",
     }),
    ("4c5888442331611b99158ed0c6fc1f7d2a1e2c6a",
     "Revised Research A/B programme: the Top-K + tail KD training baseline and the gated projected model",
     {
        "src/aadistill/training/topk_kd.py":
            "NEW MODULE: reference-Top-K + complement-logsumexp tail forward KL as a "
            "differentiable training objective at head rows selected before the output "
            "head (`head_rows`, `teacher_sketch`, `topk_tail_losses` under activation "
            "checkpointing). CUDA SURFACE: bf16 autocast head blocks and checkpointed "
            "recompute on the real models, owed to a GPU validation.",
        "src/aadistill/training/train.py":
            "NEW optional `loss.kd_support` (switches CE and KD to head-row selection and "
            "the Top-K + tail KL), `loss.exclude_template_prefill`, "
            "`checkpoint.bind_identity` (resume refused on other data or initialization "
            "identities; `resume_identity.json` beside each save point), `monitor` "
            "(parameter statistics), CUDA RNG states in save points, reserved-memory "
            "logging, a local-directory teacher without a revision. Absent keys keep every "
            "historical config's path. THIS IS A DECLARED SEMANTIC CHANGE of training; "
            "CUDA SURFACE: the new loss path's memory and numerics, owed to a GPU validation.",
        "src/aadistill/data/target_policy.py":
            "NEW MODULE: `drop_template_prefill`, template-prefilled targets removed from a "
            "loss mask by token ids. NO CUDA SURFACE.",
        "src/aadistill/evaluation/function_error.py":
            "NEW MODULE: `function_error`, two causal LMs' next-token distributions compared "
            "at chosen rows (KL, top-1 agreement, centred logit differences, CE). CUDA "
            "SURFACE: runs on the materializing device, owed to a GPU validation.",
        "src/aadistill/initialization/adapters/projected_residual.py":
            "`projection_sharing` gains `independent` (four Linear projections per layer) "
            "and `projection_activation` `learnable_silu_residual` (phi(z) = z + alpha * "
            "silu(z), alpha zero-initialized); `projections` returns per-site maps, "
            "`gate_statistics`, `fold_to_qwen3` folds independent linear models and refuses "
            "gated ones. The transpose-shared default is unchanged. THIS IS A DECLARED "
            "SEMANTIC CHANGE of the family; CUDA SURFACE: a new model, owed to a GPU validation.",
        "src/aadistill/initialization/transforms/projected_residual.py":
            "NEW `INDEPENDENT_BASES`, `independent_bases`; `materialize_projected` takes "
            "per-site bases and a projection activation (the shared form unchanged). CUDA "
            "SURFACE: the materialization on the real teacher, owed to a GPU validation.",
        "src/aadistill/initialization/adapters/families.py":
            "NEW MODULE: `CUSTOM_MODEL_FAMILIES` and `register_custom_model_families` "
            "(explicit, idempotent Auto-class registration). NO CUDA SURFACE.",
        "src/aadistill/models/cost_model.py":
            "`projection_sharing` and `projection_activation` in the geometry: four "
            "projections and the gates' parameters counted; `per_layer.gates` only for a "
            "gated geometry, so earlier geometries serialize as before. NO CUDA SURFACE.",
        "src/aadistill/models/teacher.py":
            "`resolve_revision` returns a full 40-hex commit without a hub call and None "
            "for a local directory. THIS IS A DECLARED SEMANTIC CHANGE of loading (an "
            "offline pod can load a pinned teacher). NO CUDA SURFACE.",
        "src/aadistill/initialization/adapters/projected_residual_vllm.py":
            "NEW MODULE: the projected-residual family as a vLLM out-of-tree model and its "
            "general-plugin `register`; imported only in the vLLM environment. CUDA "
            "SURFACE: the whole engine path, owed to a GPU validation.",
     }),
    ("e70c1d92b3f35822c524cab23183ba6879b8085a",
     "Research A first: its chain at $0 (isolated packs on disk, a multi-GPU pod)",
     {
        "src/aadistill/data/ladder.py":
            "`ladder_blocks` returns four-tuples with the pack's own `position_ids` when "
            "`blocks.npz` stores them (document-isolated packs); packs without them load "
            "as before. NO CUDA SURFACE.",
        "src/aadistill/data/token_documents.py":
            "NEW `isolated_sequence_count` (pack_isolated's sequence count without "
            "tensors, the same placement) and `write_pack` (the ladder contract with "
            "position ids and a validation tail). NO CUDA SURFACE.",
        "src/aadistill/infrastructure/session_runner.py":
            "`--gpu-count` (default 1): the pod is created with that many GPUs and priced "
            "per pod (the per-GPU quote x the count) against --max-price; one GPU keeps "
            "every earlier session's command and price. THIS IS A DECLARED SEMANTIC "
            "CHANGE of provisioning; NO CUDA SURFACE.",
        "src/aadistill/training/lineage.py":
            "NEW: the teacher-student lineage gate (Research A v2, maintainer 2026-10-31). A "
            "declared lineage against the observed KD teacher (model id, revision, snapshot "
            "weight shards, vocabulary, chat template, RoPE base, position limit), the student "
            "config and initialization bytes, and the pack bytes; every mismatch refuses. "
            "Called only where a config declares a lineage. Maintainer review 2026-11-01: a "
            "field the declaration or the student's EFFECTIVE config leaves unstated is a "
            "problem, never a match; the tokenizer is bound by its files; the initialization "
            "by its search record's root id, shard-set hash and checkpoint sha256 "
            "(`initialization_provenance`, `shard_set_sha256`); a resume by the checkpoint's "
            "lineage `stamp`. NEW `effective_config`, `tokenizer_files`. NO CUDA SURFACE.",
        "src/aadistill/data/code_exec.py":
            "v4 (`CODE_EXEC_SCHEMA` .../v4): the child runs with `-s -P` and "
            "PYTHONHASHSEED=0 instead of `-I` (which ignores the seed), so a program whose "
            "result depends on string-hash order gets the same verdict on every run; the "
            "probe admits the variable as the interpreter's own. THIS IS A DECLARED "
            "SEMANTIC CHANGE of a verdict (a hash-dependent program no longer passes or "
            "fails at random); limits, sandbox and the pass rule are unchanged. Then "
            "`hash_seed` (default 0: every v4 verdict unchanged) and NEW "
            "`run_asserts_across_seeds`: passed only when the tests pass under every given "
            "seed and seed 0 twice, else `unstable`. NO CUDA SURFACE.",
        "src/aadistill/initialization/specs/metrics.py":
            "`StateEvalSuite.critical_groups` and `SuiteItem.critical_group` (optional): a "
            "suite whose items carry different critical-token classes by group. Versioned by "
            "absence: an undeclared suite's `suite_hash` and `as_dict` are byte-identical. NO "
            "CUDA SURFACE.",
        "src/aadistill/initialization/planning/metrics.py":
            "with `critical_groups` declared, `state.critical_token_kl` (and the objective's "
            "`critical_token`) is the unweighted mean over groups of each group's mean over "
            "its own classes (`CRITICAL_GROUP_AGGREGATION`), per-group values beside it; a "
            "class with no scored position in its group, or an item outside a declared group, "
            "is refused at construction. THIS IS A DECLARED SEMANTIC CHANGE only for a suite "
            "that declares groups; every undeclared suite's values and protocol id are "
            "unchanged. The per-group sums are on the logits' device like every other "
            "`DistortionSums`. NO NEW CUDA SURFACE.",
        "src/aadistill/initialization/scoring/protocol_identity.py":
            "`ReductionSemantics.critical_aggregation` (optional, versioned by absence): set "
            "for a grouped suite, so its measurement protocol id is new; every historical id "
            "unchanged. NO CUDA SURFACE.",
     }),    ("b7ee0c93c2f1e96c376381c3db11ee4e2441f674",
     "Packed round: sequential causal packing for Stage-1 forwards and Stage-3 training (maintainer 2026-11-03)",
     {
        "src/aadistill/data/tool_calls.py":
            "NEW MODULE: tool calls in generated text -- parsing (caller-supplied delimiters), the JSON Schema "
            "subset check, a replay backend, order-free gold matching and the five episode checks. NO CUDA SURFACE.",
        "src/aadistill/data/sequence_packing.py":
            "NEW MODULE: the maintainer's `packing_conversation` verbatim, `sequential_pack` (its "
            "index lists, checked against it on every call, with the prefix-restart token "
            "materialization), `shuffled_order` (sha256-keyed), `SequencePackingSpec`, "
            "`plan_report`. NO CUDA SURFACE.",
        "src/aadistill/data/token_documents.py":
            "NEW `pack_sequential` (strategy `sequential_causal`), `MaskedDocument`; "
            "`PackedDocuments.packing` and sequential statistics; `write_pack` names a "
            "sequential pack's rung by its unique supervised tokens and records placements' "
            "`final`. Isolated and cross-context packs are unchanged. NO CUDA SURFACE.",
        "src/aadistill/data/ladder.py":
            "`ladder_blocks` reports `train_unique_supervised_tokens` for a sequential pack; "
            "every other pack loads as before. NO CUDA SURFACE.",
        "src/aadistill/initialization/baseline.py":
            "a record may name `method.forward_context` (its rules checked against the core); "
            "`ForwardBaseline.forward_context(...)`; `resolve_superseded` loads a superseded "
            "record through the selection. A record without the block parses as before. NO "
            "CUDA SURFACE.",
        "src/aadistill/initialization/calibration/batching.py":
            "NEW `Segment`, `build_packed_batch`; `ItemBatch.segments` (optional): a packed "
            "batch's `prediction_mask` excludes each segment's boundary position and its "
            "per-row views refuse. Unpacked batches are unchanged. CUDA SURFACE: packed "
            "8,192-token forwards, owed to a GPU validation.",
        "src/aadistill/initialization/calibration/packing.py":
            "NEW `ForwardContext`, `forward_context_from`, `forward_context_profile`; "
            "`packed_batches(..., forward_context=)` yields packed batches. THIS IS A DECLARED "
            "SEMANTIC CHANGE only under a forward context; every historical grouping is "
            "unchanged. CUDA SURFACE: owed to a GPU validation.",
        "src/aadistill/initialization/operators/_common.py":
            "`collect_activation_stats(..., forward_context=)`: the statistics pass reads packed "
            "sequences; absent, the historical paths. CUDA SURFACE: owed to a GPU validation.",
        "src/aadistill/initialization/operators/attention/gqa/activation_importance.py":
            "passes `ctx.forward_context` to its batched loop and traces it; its reference "
            "path requires no forward context. Unchanged without one. CUDA SURFACE: owed to a "
            "GPU validation.",
        "src/aadistill/initialization/operators/attention/gqa/causal_kl.py":
            "refuses a forward context (no packed path). NO CUDA SURFACE.",
        "src/aadistill/initialization/operators/base.py":
            "`OperatorContext.forward_context`; `execute` refuses a disagreement between the "
            "config's `forward_context` and the object, by the two-sides rule. NO CUDA SURFACE.",
        "src/aadistill/initialization/operators/composite/stage1_sandwich.py":
            "passes `ctx.forward_context` to the statistics pass. Unchanged without one. CUDA "
            "SURFACE: owed to a GPU validation.",
        "src/aadistill/initialization/operators/depth/causal_kl_greedy.py":
            "NEW `_PackedDepthScorer`, `_PackedReferenceSketches`, `PACKED_KL_ROW_CHUNK`: under a "
            "forward context, the scored-row Top-K + tail parent KL over packed sequences, "
            "per-item means pooling every placement, prefix reuse; other configurations "
            "refused. Unchanged without one. CUDA SURFACE: memory and numerics of 8,192-token "
            "sequences, owed to a GPU validation.",
        "src/aadistill/initialization/operators/ffn/dense/activation_importance.py":
            "passes `ctx.forward_context` to the statistics pass and traces it. Unchanged "
            "without one. CUDA SURFACE: owed to a GPU validation.",
        "src/aadistill/initialization/operators/width/residual/global_pca.py":
            "passes `ctx.forward_context` to the statistics pass and traces it. Unchanged "
            "without one. CUDA SURFACE: owed to a GPU validation.",
        "src/aadistill/initialization/planning/fixed_path.py":
            "`FixedPathSpec.forward_context` (absent from `as_dict` when unset): a replay "
            "passes it to the operator config, the context and the statistics-cache key. "
            "Every historical spec hash and replay unchanged. On the historical surface: "
            "listed in HISTORICAL_SURFACE_CHANGED_PENDING_REVALIDATION. NO NEW CUDA SURFACE "
            "without a forward context.",
        "src/aadistill/initialization/planning/metrics.py":
            "`StateEvaluator(forward_context=)`: the packed path (scored rows, Top-K + tail, "
            "RECOMPUTE with teacher sketches cached per packed segment), its protocol id "
            "carrying the context. Unchanged without one. CUDA SURFACE: owed to a GPU "
            "validation.",
        "src/aadistill/initialization/planning/operator_config.py":
            "`hashed_operator_config(..., forward_context=)` adds `forward_context` for a "
            "calibrated operator; absent, every config hash unchanged. NO CUDA SURFACE.",
        "src/aadistill/initialization/planning/search.py":
            "`SearchConfig.forward_context` (absent from `as_dict` when unset); passed to every "
            "operator config and context and to the statistics-cache key; a measurer reading "
            "another context, or an objective, is refused at construction. Every historical "
            "config hash unchanged. NO CUDA SURFACE.",
        "src/aadistill/initialization/scoring/batches.py":
            "`ActivePositions` places each segment's token and prediction weights at its "
            "offset in a packed batch; unpacked batches unchanged. NO CUDA SURFACE.",
        "src/aadistill/initialization/scoring/protocol_identity.py":
            "`ReductionSemantics.forward_context` (optional, versioned by absence): a packed "
            "measurement's protocol id is new; every historical id unchanged. NO CUDA SURFACE.",
     }),
    ("fc6fa1d68aa79575d79f3a9e02c72ad9b0a4dcad",
     "Packed round: data selection, proportion validation, admission and packing separated (maintainer 2026-11-04)",
     {
        "src/aadistill/data/mixture.py":
            "NEW `validate_proportions(counts, quotas, shares)`: realized amounts against the caller's "
            "registered quotas and shares, before packing; pure, no default tolerance, no import. "
            "`interleave` and `order_blocks` unchanged. NO CUDA SURFACE.",
     }),
    ("647eea0ee16686df68de0344b99d5df7b7b469c7",
     "Packed round: single-step gold tool call, report and pack identity (maintainer 2026-11-04, review of 647eea0e)",
     {
        "src/aadistill/data/tool_calls.py":
            "`verify_episode(..., unexecuted_final_call=False)`: an optional decision-step episode that ends on "
            "calls nothing executes -- they must exist and carry no response, are checked for protocol, schema "
            "and gold, and `recorded_execution` is None when no earlier turn executed a call. The default "
            "(an episode ends on an answer) is unchanged. NO CUDA SURFACE.",
     }),
    ("0b96ed38f608bed5d48632b05b0fa67ecc2ad29a",
     "Metric review: verifier levels report what they check (maintainer 2026-11-04)",
     {
        "src/aadistill/data/tool_calls.py":
            "`verify_episode`: `recorded_execution` is None for an episode that executed no call (a vacuous True "
            "before); new final level `target_tools_called` (recall of a target tool set, not tool-selection "
            "accuracy) in `LEVELS` / `FINAL_LEVELS`. Admission unchanged: a level is still admitted unless False. "
            "NO CUDA SURFACE.",
     }),
    ("a5a20be854f8cb6343894c198e8755ee7259aa38",
     "Acquisition and placement: per-attempt deadline, datacenter rotation, ambiguous creates reconciled (maintainer 2026-11-04)",
     {
        "src/aadistill/infrastructure/session_runner.py":
            "`create()`: `--terminate-after` computed at each create from this session's first resource (it was "
            "computed once before the retry loop, so queueing shortened a late pod's backstop); each answer "
            "classified -- an id, the provider's capacity refusal (`CAPACITY_REFUSAL`, retried), or unknown "
            "(timeout, transport, no id): the account is read (`reconcile_create`), a pod with this session's name "
            "is adopted, an unreadable account stops (`provider_state_unknown`), the same non-capacity refusal twice "
            "stops. `placement(attempt)`: without a volume, `--data-center-ids` groups (`A,B;C`) rotate per attempt; "
            "a launcher that declares none gets the command it always got. NO CUDA SURFACE.",
     }),
    ("1937bdc6bd4f47246d4e45dc9a22be8730581890",
     "Create protection: request identity, provider creation time, reconcile across a window, every matching resource (maintainer 2026-11-04)",
     {
        "src/aadistill/infrastructure/session_runner.py":
            "`create()`: each request carries a unique name (`pod_name(request)`) and its start, recorded before "
            "the call; an answer with no id is settled by reading the account across a window (`reconcile_create`, "
            "`--reconcile-window-seconds`: two empty reads, the last one read; a found pod ends it), and before each "
            "further create; `own()` starts cost, deadline and watchdog at the provider's `createdAt` (else the "
            "request's start) and records the pod's REST v2 record (datacenter); `_take()` keeps one resource and "
            "releases every further one of this session's requests with confirmation, billed from its request "
            "(`release_extra`, `teardown_now`'s `extra_resources_usd`); a created-then-aborted draw is recorded as "
            "created. NO CUDA SURFACE.",
        "src/aadistill/infrastructure/provider.py":
            "`RunPodProvider.pod_record(pod_id)`: one REST v2 `GET /v2/pods/{id}` read, never raising (None when "
            "unread); `RUNPOD_REST_V2`. Termination, polling and listing unchanged. NO CUDA SURFACE.",
     }),
    ("07a57cc0fccb66f8506d306a67acd98ae0d74f44",
     "A-MIX-6cat-sr: one teacher's modes in one pack (maintainer 2026-11-09)",
     {
        "src/aadistill/training/lineage.py":
            "A lineage may declare `modes` (distinct names) instead of one `mode`: each pack then declares the "
            "`modes` it holds with one `sources` entry per mode, every declared mode is trained by a pack, and "
            "`mode` with `modes` refuses; a single-mode lineage refuses a pack that declares `modes`. `stamp` "
            "carries `modes`. Every single-mode declaration checks exactly as before. NO CUDA SURFACE.",
     }),
    ("50ed1a4f1f0d4dfdaa1cf30436c7e1ce5bc4ebc2",
     "Stage 1 reasoning inheritance: the frozen structural mapping (maintainer 2026-11-13)",
     {
        "src/aadistill/initialization/planning/frozen_mapping.py":
            "NEW module. A mapping's data contract (selections by root block, the width transform P / scale / final "
            "norm, a sha256 per tensor and one content digest), builders that repeat the FFN, DEPTH, WIDTH and "
            "ATTENTION operators' child construction on given selections (bit for bit: "
            "tests/initialization/test_frozen_mapping.py), the width transform from the width operator's own "
            "statistics, `materialize` and block comparisons. No existing module, operator or CUDA-surface file "
            "changes; on a GPU it runs the same tensor operations the operators run. NO CUDA SURFACE CHANGE.",
     }),
    ("d9a429f8d2ca0b80686b7d376cce7558c940a617",
     "RI-LM1 layer merging: the generic merge arithmetic, and its Pearson moments centered (maintainer 2026-11-15)",
     {
        "src/aadistill/initialization/planning/layer_merge.py":
            "NEW module (67c87938, undeclared until this round: the previous round's architecture check ran while it "
            "was untracked). Spans from kept blocks, an exact linear assignment, streaming Pearson and Gram moments, "
            "RMSNorm-gain folding, GQA-aware permutation, per-slot convex merging, update moments; every instance "
            "fact is an argument. This round: `PearsonMoments` from centered float64 moments merged by Chan, Golub "
            "and LeVeque's update (the uncentered E[xy] - E[x]E[y] cancelled for a near-constant feature), TF32 and "
            "non-finite values refused, |r| beyond 1 + CORRELATION_BOUND_SLACK refused instead of clamped "
            "(tests/initialization/test_layer_merge.py). No existing module, operator or CUDA-surface file changes. "
            "NO CUDA SURFACE CHANGE.",
     }),
    ("181f2d2232da2164f5d555089a259a031b735fe2",
     "SOB1: a DEPTH search continues from committed rounds and reports each one; the trainer's memory probe and "
     "OOM phase record (declared 2026-11-26; implemented in f56b72c0 and 8012d22e, 2026-11-19)",
     {
        "src/aadistill/initialization/operators/base.py":
            "`OperatorContext.resume_state` and `.on_progress`, EXECUTION ONLY (never hashed, in no config or "
            "identity), and the class flags `accepts_resume_state` / `reports_progress` (outside `signature()`); "
            "`execute` refuses either for an implementation that does not declare it (f56b72c0, 8012d22e; "
            "tests/initialization/test_depth_resume.py, the two refusal tests). Every existing call passes neither "
            "and runs as before. NO CUDA SURFACE.",
        "src/aadistill/initialization/planning/fixed_path.py":
            "`_run_steps(resume_states=, progress_observers=)`: per original step index, the two execution-only "
            "values handed to that step's `OperatorContext`; absent, every call is unchanged (f56b72c0, 8012d22e). "
            "Already listed in HISTORICAL_SURFACE_CHANGED_PENDING_REVALIDATION: 7027a8f4's evidence is not claimed "
            "for it. It ran on CUDA in SOB1 phase 1 (`sob1_phase1_20261119_194259`, one L40S, executable "
            "`b0bc53cb`, whose bytes of this file equal this tree's).",
        "src/aadistill/initialization/operators/depth/causal_kl_greedy.py":
            "Declares `accepts_resume_state` and `reports_progress` (f56b72c0, 8012d22e). `resume_state` "
            "`{'rounds': [...], 'anchors', 'tolerance', 'source'}`: the records are checked against the greedy rule "
            "(`resumed_round_problems`) and replayed without re-scoring; the last replayed round's chosen subset, "
            "and each anchor's, is scored again with THIS invocation's scorer (prefix reuse or not) and must equal "
            "its recorded score within `tolerance` (default 0), else the operator raises; the search continues from "
            "the next round against the same intact-parent reference. `on_progress` receives each new round record "
            "as it commits. `op.depth.causal_kl.evaluations` counts replayed rounds' candidates too, so a resumed "
            "search reports what a whole one does; what ran is in `artifacts.timing` and `artifacts.resume`. "
            "Without either value the scoring, the table, the tie-break and the result are unchanged. CUDA: "
            "executed in SOB1 phase 1 on one L40S at `b0bc53cb` (same bytes as this tree). It replayed the packed "
            "search journal's eight 36 -> 28 rounds, re-scored round 8's chosen subset at tolerance 0 and searched "
            "rounds 9-20 (`evidence/depth_only/records/build.json`: `depth_resume` journal_rounds 8, anchors [7]; "
            "`first_rounds_are_the_journal` true; removal order begins 2, 32, 3, 26, 30, 8, 20, 28). CPU: "
            "tests/initialization/test_depth_resume.py (8 tests, with and without prefix reuse: a resumed search "
            "equals the whole search; an interrupted search resumes from its observed rounds).",
        "src/aadistill/initialization/statistics/contribution.py":
            "NEW pure function `resumed_round_problems(rounds, n_layers, protect=)` (f56b72c0): why round records "
            "are not what `greedy_removal` would have written (numbering, removed_before, every surviving layer "
            "scored once in index order, finite scores, the minimum chosen with ties to the lower index). It reads "
            "no model. `greedy_removal` and every other function are unchanged. NO CHANGE TO THE CUDA "
            "COMPUTATION on this file; covered by tests/initialization/test_depth_resume.py.",
        "src/aadistill/training/train.py":
            "EXECUTION-ONLY memory probe (f56b72c0): the first `AADISTILL_MEMORY_PROBE_STEPS` (`MEMORY_PROBE_ENV`) steps (counted from this "
            "process's start; never in the config or its hash) log `memory_probe` with the allocator's current and "
            "peak bytes and the device's free / total after each phase (`memory_snapshot`); an out-of-memory error "
            "is logged as `memory_oom` with the last completed phase and the one in progress, probe on or off; "
            "`step_once` became a wrapper around `_step_body`, whose tensor operations are unchanged "
            "(tests/training/test_train.py::test_the_memory_probe_logs_every_phase_and_changes_nothing: a probed "
            "run's losses and gradient norms equal an unprobed one's). Ran on CUDA in all six SOB1 phase-2 units "
            "(one L40S, probe on for each unit's first four steps, which are training steps; executables "
            "`d72a9b46`, `1b368f1e`, `614e7e60`, whose bytes of this file are f56b72c0's). Corrected in this round: "
            "the OOM record named the phase after the last micro-batch's backward as 'forward_loss or clip', which "
            "is wrong on a step the extra stream joins, whose forwards and backwards run there. That phase is now "
            "marked `extra_stream`, and the phase in progress is derived from the micro-batch index, so it is "
            "`forward_loss`, `extra_stream` or `clip`; the step number is taken before the step "
            "(tests/training/test_dual_stream.py::test_an_oom_in_the_extra_stream_is_logged_as_the_extra_stream, "
            "which fails on the earlier code). SOB1 has no extra stream, so this changes nothing its six units "
            "logged. NOT ON THE CALIBRATION CUDA SURFACE.",
     }),
    ("4a76fde2d91bb6fba955e491111ca3e42cb3445d",
     "DMR1 (prepared at $0, 2026-11-26): the recurrent-depth family (HF and vLLM) and the trainer's per-logical-layer "
     "hidden-state term",
     {
        "src/aadistill/initialization/adapters/recurrent_depth.py":
            "NEW MODULE: `RecurrentDepthConfig` (num_hidden_layers = LOGICAL layers, `layer_to_block`, "
            "`num_parameter_blocks`), `RecurrentDepthModel` / `RecurrentDepthForCausalLM` (B Qwen3 decoder blocks "
            "executed on the schedule; each logical layer gets its own cache entry through `LogicalLayerCache`, the "
            "shared modules' layer_idx is never mutated; `hidden_supervision` receives each logical layer's output "
            "from the model's own loop, outside the checkpointed calls), `schedule_from_spans`, "
            "`recurrent_config_from`. CPU: tests/models/test_recurrent_depth.py (12: bit-exact against the unrolled "
            "tied-weight Qwen3, summed shared gradients, cached = uncached generation, per-logical-layer caches, "
            "checkpointing on / off, save / load, conversion and the identity schedule). NOT MEASURED ON CUDA.",
        "src/aadistill/initialization/adapters/recurrent_depth_vllm.py":
            "NEW MODULE: the recurrent-depth model for vLLM 0.27.1 as an out-of-tree model (the plugin's second entry "
            "point): B blocks hold the weights, one `Attention` per LOGICAL layer (prefix `<model>.attn_layers.<p>`) "
            "holds the KV cache, HF names through `projected_residual_vllm.vllm_parameter_name`, pipeline "
            "parallelism refused. CPU: only its pure functions (the weight-name mapping, the one-integer attention "
            "prefixes). NOT MEASURED: vLLM is not installed on the dev box and no GPU has run it (DMR1 REVIEW "
            "section 8 lists the validation it owes).",
        "src/aadistill/training/hidden_state.py":
            "NEW MODULE: per-(student layer, teacher layer) relative squared error at the KD rows, its own autograd "
            "function (no gathered copy of the student rows), the teacher's layer outputs by forward hooks (each layer "
            "once), `HiddenSupervision` (each logical layer handed over once). CPU: tests/training/test_hidden_state.py "
            "(10). NOT MEASURED ON CUDA.",
        "src/aadistill/training/train.py":
            "`loss.hidden_state` (optional): validated (needs `kd_support`); `Trainer` checks the student's decoder "
            "supports hidden supervision and the pairs' layers exist; `_row_micro_losses` captures the teacher's "
            "layer outputs at the KD rows in the same no-grad forward its sketch comes from and passes "
            "`hidden_supervision` to the student's decoder; `_step_body` adds weight x sum / (pairs x the step's KD "
            "rows) to the step's loss and logs `hidden`, `hidden_weight`, `hidden_by_layer`; `_eval_blocks` logs "
            "`val_hidden` per layer; `execution_record` records `hidden_state_objective`. WITHOUT the key every "
            "tensor operation is the one before (the student's autocast block is split in two around a Python "
            "assignment, which computes nothing): tests/training/test_hidden_state.py::test_the_hidden_term_moves_the_"
            "gradients_and_its_absence_is_the_unchanged_path. NOT ON THE CALIBRATION CUDA SURFACE; the hidden path "
            "is NOT MEASURED ON CUDA.",
        "src/aadistill/initialization/adapters/families.py":
            "`CUSTOM_MODEL_FAMILIES` gains `aad_recurrent_depth`, so the Auto loaders (the trainer's student and "
            "resume, evaluation readers) resolve the recurrent family once a caller registers the families. No "
            "existing family changes.",
     }),
    ("49ce20143bb8f2c756b88a2f8b119505a71c3c44",
     "DMR1 repair round (2026-11-26, $0): the PCA stream weighting and the cost model's hardware become caller "
     "inputs; the hidden-state targets' lifetime",
     {
        "src/aadistill/initialization/transforms/sandwich.py":
            "`init_student` takes the caller's `stream_weighting` (required unless `proj_override` replaces the "
            "projection); the end-point weights 9 / 1 / 8 that came from one 2026-07-14 Qwen3-4B ablation are no "
            "longer a core constant. A caller that declares the historical recipe "
            "(configs/shared/initialization/stream_weighting.json :: endpoints_9_1_8_v0) gets the same points, "
            "weights and projection as before: tests/initialization/test_stage1.py (the historical weights "
            "reproduced; no default; malformed declarations refused), scripts/stages/stage-3/e8/tests/"
            "test_frozen_records.py (the composite equals init_student bit for bit). NOT ON THE CALIBRATION CUDA "
            "SURFACE; arithmetic unchanged for the same declaration.",
        "src/aadistill/initialization/transforms/project.py":
            "NEW FUNCTION `stream_weighting(spec, n_layers)`: validates a caller's declaration (explicit points + "
            "weights, or first / interior / last end-point weights over every point; finite weights > 0; a source) "
            "and returns (points, weights). `stream_projection` is unchanged.",
        "src/aadistill/initialization/operators/width/residual/global_pca.py":
            "`width.global_pca_v0` reads its points and weights from the run's declared operator config "
            "(`stream_weighting`: a fixed-path step's config or `SearchConfig.operator_configs`) and refuses at "
            "apply when the run declares none; the projection arithmetic is unchanged for the historical "
            "declaration. A run that declares it hashes it into the operator's config (new state ids, as any "
            "declared config); an undeclared historical replay derives the hash it recorded but can no longer "
            "apply width (the historical tree applies it). Signature hash unchanged (its description is not in "
            "the signature).",
        "src/aadistill/initialization/operators/composite/stage1_sandwich.py":
            "`composite.stage1_sandwich_v0` reads `stream_weighting` from its config and passes it to both "
            "`init_student` calls, the `verify_full_assignment` one included; refuses at apply without it.",
        "src/aadistill/initialization/planning/search.py":
            "`SearchConfig.operator_configs` (impl_id -> declared config), merged into that operator's hashed "
            "config; OMITTED from `as_dict` when unset (every committed search keeps its config_hash); an "
            "unregistered impl id is refused. tests/initialization (searches declaring it run unchanged).",
        "src/aadistill/runtime/cost.py":
            "The hardware instances (L40S / A100 / dev-box CPU profiles, their prices and throughputs) and the "
            "dev-box CPU statistics rate move to configs/shared/infrastructure/hardware_profiles.json (read by "
            "scripts/shared/hardware_profiles.py, the historical values and sources unchanged); `HardwareProfile` "
            "gains `stats_seconds_per_token_upper` / `stats_rate_source`, and a profile without a rate refuses to "
            "price a statistics pass (`CostModelError`) instead of using another setup's. Formulas unchanged: "
            "scripts/shared/tests/test_cost_and_recovery.py, scripts/stages/stage-1/phase_b/tests/"
            "test_cost_model_replay.py reproduce the historical prices; tests/runtime/test_forward_pass_pricing.py.",
        "src/aadistill/training/hidden_state.py":
            "`HiddenSupervision.finish` drops the object's own references to the teacher targets, inverse energies "
            "and rows (the autograd graph keeps what the backward needs); `count` is recorded at construction. "
            "Values unchanged: tests/training/test_hidden_state.py (12, two of them the lifetime regressions).",
        "src/aadistill/training/train.py":
            "`_step_body` and `_eval_blocks` drop the local reference to a micro-batch's hidden supervision (and the "
            "step's loss tensors) at the end of its iteration, so no micro-batch's teacher targets are alive at the "
            "next micro-batch's forward or at the optimizer step. No arithmetic changes; without "
            "`loss.hidden_state` the step is the one before.",
     }),
    ("d92f48f85efa1ff1709cd4be9e6c551e68d4b29c",
     "DMR1 third repair round (2026-11-26, $0): a declared operator config refused before compute; forward "
     "baseline records may declare per-operator configs",
     {
        "src/aadistill/initialization/operators/base.py":
            "NEW ATTRIBUTE `OperatorImplementation.required_config` (the operator-config keys an implementation "
            "cannot run without; empty by default) and NEW FUNCTION `missing_config(impl, declared)`. Not part of "
            "`signature()`, so no frozen signature hash moves. tests/initialization/"
            "test_required_operator_config.py.",
        "src/aadistill/initialization/operators/width/residual/global_pca.py":
            "`required_config = {stream_weighting}`; the declaration is read and validated (`stream_weighting(...)`) "
            "BEFORE the statistics pass instead of after it. Same points, weights and projection for the same "
            "declaration; signature hash unchanged.",
        "src/aadistill/initialization/operators/composite/stage1_sandwich.py":
            "`required_config = {stream_weighting}`; the declaration is validated against the parent's depth before "
            "the statistics pass. Arithmetic unchanged.",
        "src/aadistill/initialization/planning/search.py":
            "`_assert_target_reachable` (run once, when the root is known, before any forward) also refuses an "
            "allowed implementation that can act on the target and whose `required_config` the search does not "
            "declare in `operator_configs`. A search that declares it is unchanged.",
        "src/aadistill/initialization/planning/fixed_path.py":
            "NEW FUNCTION `require_declared_configs(spec, indices)`, called by `materialize_fixed_path` and "
            "`materialize_fixed_path_suffix` before the root is loaded, for the steps that will run. A spec is still "
            "CONSTRUCTED without the declaration (deriving a historical step's config hash needs no execution).",
        "src/aadistill/initialization/baseline.py":
            "NEW FIELD `ForwardBaseline.operator_configs` from an optional `method.operator_configs` (impl_id -> "
            "config; only the record's own operators; no executor-owned or KL key), in `as_record` only when "
            "present. Records without it (v1, v2) parse and identify exactly as before. tests/initialization/"
            "test_forward_baseline.py.",
     }),
    ("6e3ee3a780ea8638da61fa8cacdd15ff60c799b6",
     "DMR1 V1 execution and the V2 revision (2026-11-27/28): the search's config check by applicability; the "
     "launcher polls for the plan's whole hard bound; the trainer's eval-only state probe",
     {
        "src/aadistill/infrastructure/session_runner.py":
            "NEW FUNCTION `poll_lifetime(args, hard_terminate_minutes)`, called by `make_plan` after the plan is "
            "priced: an unset `--poll-limit-min` is derived from the plan's hard bound plus two poll intervals; a "
            "given limit below that is refused at $0, before any provider resource (DMR1 V1 training attempt 1 was "
            "torn down by a fixed 600 min default mid-training). The shared parser's default becomes unset. "
            "tests/infrastructure/test_poll_lifetime.py.",
        "src/aadistill/initialization/planning/search.py":
            "`_assert_target_reachable`'s declared-config check (third round) asks only the implementations the beam "
            "can expand toward the target -- NEW METHOD `_expandable_implementations`, the search's own expansion "
            "rule (`applicable_implementations`, kinds already applied excluded unless `allow_kind_repeat`) walked "
            "over the planned result specs at $0 -- instead of every allowed implementation whose `modifies` "
            "intersects the differing fields: a recipe that never applies to the target (an all-at-once width "
            "operator for a depth-only target) is no longer asked for a `stream_weighting` (the maintainer's review "
            "of 6e3ee3a7, fix 2; committed in 506e83e3). A search the old check let through is unchanged. "
            "tests/initialization/test_required_operator_config.py.",
        "src/aadistill/training/hidden_state.py":
            "NEW: `validate_probe_config`, `StateProbe` (the `HiddenSupervision` hand-over interface without a graph: "
            "per layer the sums of the relative squared error, both states' L2 norms and their cosine at fixed rows) "
            "and `STATE_PROBE_MEASURES`. The loss path (`HiddenSupervision`, the error and its backward) is unchanged.",
        "src/aadistill/training/train.py":
            "NEW optional config `state_probe` {pairs, blocks, row_stride}, validated (it needs `loss.kd_support`, the "
            "online teacher and a student that hands over its logical-layer outputs); `evaluate()` adds "
            "`state_probe` (`_state_probe`: the first `blocks` validation sequences, every `row_stride`-th KD row, "
            "both decoders without their heads, no graph) and `execution_record` names it. Never in a training step, "
            "never in a loss; without the key the trainer is the one before. tests/training/test_hidden_state.py "
            "(the probe's arithmetic against the plain formulas; identical losses, gradients, weights and RNG state "
            "with and without it; its refusals). EXECUTION-ONLY AdamW implementation (DMR1 v1-new, 2026-11-28, "
            "after a measured L40S OOM in the multi-tensor optimizer step): `OPTIMIZER_FOREACH_ENV` "
            "(`AADISTILL_OPTIMIZER_FOREACH`) = 0 / 1 passes foreach=False / True to AdamW; unset passes nothing, so the "
            "construction is the one before; when set, `execution_options` (with `PYTORCH_CUDA_ALLOC_CONF`) is logged "
            "at every start and added to `execution_record`. Never in the config or its hash. "
            "tests/training/test_train.py::test_the_optimizer_foreach_option_is_execution_only (CPU: both paths "
            "equal in losses, gradient norms and weights).",
        "src/aadistill/initialization/planning/layer_merge.py":
            "NEW FUNCTION `groups_from_kept_blocks(n_root, kept, *, separate_run_min=None)` (DMR1 v1-new, maintainer "
            "2026-11-28): the student's layer groups from a kept-block mapping -- each kept block with its run of "
            "removed blocks (`spans_from_kept_blocks`, unchanged), or, when the run of removed blocks has at least "
            "`separate_run_min`, the kept block alone and the run as a group of its own anchored at its first block. "
            "Without the threshold every group is a span. No caller of the existing functions changes. "
            "tests/initialization/test_layer_merge.py.",
     }),
    ("62fb54f8c3bbb58703e77bbc4a0cb416adea280b",
     "DMR1 V2-D and V2-M execution repairs (f82aa922 2026-11-29, 7b2da54e/413e4b22 2026-12-01/02; declared late, "
     "2026-12-03, by the next round that ran this check)",
     {
        "src/aadistill/training/train.py":
            "EXECUTION-ONLY gradient host offload (`AADISTILL_GRAD_HOST_OFFLOAD=1`, `GradHostOffload`): a step's "
            "earlier micro-batches' accumulated gradients wait in host memory during a later micro-batch and are added "
            "back after its backward (g_i + G for G + g_i). Unset or 0: as before. Never in the config or its hash; "
            "logged in `execution_options`. CPU-checked bit for bit (tests/training/test_train.py); no CUDA bitwise "
            "claim. Used by DMR1 V2-M only.",
        "src/aadistill/training/lineage.py":
            "`effective_config(model_dir)` registers the custom model families (`register_custom_model_families`, "
            "idempotent) before `AutoConfig.from_pretrained`, so a custom family's config (the recurrent-depth student) "
            "reads as the trainer loads it. For a stock family the returned config is unchanged.",
     }),
    ("e59f0f0461ea6e587da4e9e30c7a8327ee1a6d7b",
     "P1 depth reasoning importance (2026-12-02): a first-order estimate of one block's removal against its real "
     "bypass (declared late, with the next round: P1's own round did not add it)",
     {
        "src/aadistill/initialization/statistics/layer_importance.py":
            "NEW module: `traced_residual_stream`, `scaled_block_update`, `decision_logits`, `margins`, "
            "`gradient_importance`, `gradient_importance_sweep` (memory-bounded reverse sweep), `block_geometry`. Model-"
            "generic through the adapter; no family, depth or experiment. tests/initialization/test_layer_importance.py "
            "(CPU, float64); the P1 measurement ran it on an L40S (logs/stages/stage-1/depth_reasoning_importance).",
     }),
    ("037edda44d9c209574267f47c3116c45ef936ff9",
     "depth_margin_selection preparation (2026-12-03, $0): a response margin read in a packed row with each negative "
     "branched from its own positive's context, and residual gates whose derivative is the signed first-order score",
     {
        "src/aadistill/initialization/specs/arch.py":
            "`ArchitectureAdapter.final_hidden_states` gains an optional keyword `position_ids` (default None, documented: "
            "the model's own default positions). No existing caller passes it and its behaviour is unchanged.",
        "src/aadistill/initialization/adapters/qwen3.py":
            "Qwen3's `final_hidden_states` forwards the optional `position_ids` to `model.model(...)`; None is the model's "
            "own default, so every existing call is the call it made before. ON THE HISTORICAL SURFACE: the 7027a8f4 "
            "validation does not cover this argument, and nothing here claims it does; the GPU path that passes it (a "
            "prepared tree mask under SDPA) is unvalidated on CUDA until the formal selection session.",
        "src/aadistill/initialization/statistics/response_margin.py":
            "NEW module: `branched_row` (a packed row followed by branches, a boolean tree mask and branch position ids), "
            "`model_mask` (SDPA keep-mask or eager additive bias; flash refused), `response_logprob_sums` / `row_margins` "
            "(length-normalised response log-probabilities; a shared token read once), `residual_gates` "
            "(y = h_{l+1} + (g - sg(g)) (h_{l+1} - h_l), forward bit for bit, dJ/dg = the traced output derivative dotted "
            "with the update; optional activation checkpointing). tests/initialization/test_response_margin.py (CPU, "
            "float64 and bf16).",
     }),
    ("948d4e6ce5afd37d886c578a8143752b83c65882",
     "depth_margin_selection repair round (2026-12-03, review of 948d4e6c, $0): every response branch is an ordinary "
     "causal forward of row[:start] + branch, its prefix's keys and values reused from the row (the tree mask retired)",
     {
        "src/aadistill/initialization/specs/arch.py":
            "`ArchitectureAdapter.final_hidden_states` gains an optional keyword `past_key_values` (default None: the "
            "call is the one it made before): an external key/value store every attention layer calls as "
            "update(k, v, layer_idx); with a store the given 4D mask is applied as given, never derived from it.",
        "src/aadistill/initialization/adapters/qwen3.py":
            "Qwen3's `final_hidden_states` with a `past_key_values` store passes the mask as the per-layer-type "
            "mapping `Qwen3Model` accepts ({'full_attention': mask}), the store and explicit position ids; it refuses "
            "sliding-window layers and missing position ids. Without a store the call is unchanged. ON THE HISTORICAL "
            "SURFACE: the 7027a8f4 validation does not cover this path; CPU tests prove it equal to separate forwards, "
            "and it is unvalidated on CUDA until the formal selection session.",
        "src/aadistill/initialization/statistics/response_margin.py":
            "REWRITTEN: the tree mask (`branched_row`, `model_mask`) is removed. `RowKV` records each attention layer's "
            "keys and values in the row's forward (frozen after it, so a checkpoint recompute does not re-record), "
            "`BranchKV` prepends the first `start` of them to a branch's own; `causal_mask` is the standard causal mask "
            "offset by `start` (SDPA keep-mask / eager bias); `row_forward` / `branch_forward`; `check_layout` refuses "
            "a target outside its sequence, a branch past `max_length`, a position counted twice; "
            "`response_logprob_sums(row_ids, branches, responses, ..., forward=)` reads a branch's first token from the "
            "row's state at start-1. Values and gate gradients equal separate plain forwards (with and without "
            "activation checkpointing, inside a bypass): tests/initialization/test_response_margin.py (CPU, float64).",
     }),
    ("8d727da9dcfba3869e61033b4f557c885d858706",
     "depth_residual_selection preparation (2026-12-04, $0, branched from 8d727da9). DECLARED LATE, on 2026-12-06: the "
     "round added this core module without declaring it, which left every earlier round of this check red",
     {
        "src/aadistill/initialization/statistics/window_residual.py":
            "NEW generic mechanism: a window of consecutive surviving blocks around a candidate; `captured_block_io` "
            "records every surviving block's input and the last one's output in one forward; `replayed_blocks` re-runs "
            "the window's blocks after the candidate on its recorded input (full sequence, the model's own mask and "
            "positions, stopped after the window); `masked_sums` forms the float64 sums (num, den, alt, dot) per group "
            "of positions; `bypassed_window_output` is the full-bypass reference. tests/initialization/"
            "test_window_residual.py (CPU, float64); its bf16 preflight passed bitwise on an L40S in "
            "drs_select_20261205_122840.",
     }),
    ("f8fee05e0c1050fabf15ebaf096bcef2d5b07ece",
     "depth_end_residual_selection preparation (2026-12-06, $0): the end-of-stack absolute residual of an actual bypass",
     {
        "src/aadistill/initialization/statistics/end_residual.py":
            "NEW generic mechanism: the end of the stack is the final norm's input (the caller passes the final-norm "
            "module); `captured_end` records every surviving block's input and the final norm's input and output in "
            "one forward of the current model; `end_without` re-runs EVERY surviving block after a candidate on its "
            "recorded input through the final norm (`contribution.resumed_after_block`), or returns the candidate's "
            "input when it is the last surviving block; `bypassed_end` is the full-bypass reference; "
            "`masked_end_sums` forms float64 sums per group of positions (num, ref, alt, dot, post, cosd, ref_norm, "
            "alt_norm, cos_undefined: a zero-norm end's cosine is counted as undefined, never given a value), each "
            "position upcast before any arithmetic. tests/initialization/test_end_residual.py (CPU, "
            "float64); unvalidated on CUDA until the formal selection session's bf16 preflight.",
     }),
    ("7b0108faa52ea0cbb23e782c5827d708fd73c0c8",
     "V3-MSE preparation (2026-12-11, $0): three hidden-state errors and a gradient measurement that takes no step",
     {
        "src/aadistill/training/hidden_state.py":
            "TWO NEW errors beside `relative_squared_error_v1` (unchanged, its identity unchanged): `squared_error_v1` "
            "(plain MSE, sum / (pairs x KD rows x width)) and `layer_relative_squared_error_v1` (per pair the step's "
            "summed squared error over the step's summed target energy, then the mean over pairs); "
            "`HiddenSupervision(error=, layer_energy=)` (per-row weight 1 or 1/E_layer; non-finite targets, a zero "
            "layer energy and a non-finite loss refused; detached `sq_by_layer` / `energy_by_layer`); NEW "
            "`layer_energy`, `step_normalizer`, `layer_summary`; `objective_identity` per error; `weight` may be 0 "
            "(computed, not added). The token path's arithmetic is unchanged: tests/training/test_hidden_state.py; "
            "the new errors: tests/training/test_hidden_state_normalizations.py (CPU).",
        "src/aadistill/training/train.py":
            "`_row_micro_losses` split into `_teacher_rows` and `_student_rows` (same operations, same order of "
            "dependent operations); `micro_teacher`; `_truncated` factored out of `_micro_losses`; the step's "
            "micro-batch loop moved into `_accumulate(weights)` (a zero-weight term is not added), which "
            "`_step_body` calls with the config's weights; for `layer_relative_squared_error_v1` every micro-batch's "
            "teacher half runs first and the step's layer energies are summed before any backward; per-error "
            "normalizers and logs; NEW FUNCTION `objective_gradient(trainer, step, weights)` (the step's gradient "
            "left in .grad pre-clip, no optimizer step). Without `loss.hidden_state` and for the token error the "
            "step is the one before: tests/training (162 + 22), weight 0 bitwise equal to no key.",
     }),
    ("6aef60c2e1c5336bbfa352fcbb48372f25432b5b",
     "V3-MSE-R formal-training preparation (2026-12-11, $0): non-finite refusal and the read-only gradient monitor",
     {
        "src/aadistill/training/hidden_state.py":
            "NEW `NonFiniteHiddenState(HiddenStateError)` for every numeric refusal; the per-token error now refuses a "
            "non-finite target, a non-finite or zero row energy and an inverse energy that overflows (one stacked "
            "device sync per layer, as the zero-energy check before), and `finish` refuses a non-finite loss for "
            "EVERY error (before: the per-token branch skipped the target check and `finish` did not check it); "
            "`layer_energy` refuses an infinite sum; NEW `HiddenSupervision(record_states=)` (default off: float64 "
            "per-layer sums of `STATE_FIELDS` for the read-only monitor). The loss arithmetic is unchanged: "
            "tests/training/test_hidden_state*.py; the refusals: tests/training/test_nonfinite_refusal.py (CPU; 9 of "
            "its 11 counterexamples fail on 6aef60c2).",
        "src/aadistill/training/train.py":
            "NEW `NonFiniteTrainingError`, `json_number`, `gradient_geometry`, `validate_gradient_monitor`; "
            "`_accumulate` checks each micro-batch's CE / KD / hidden sum / weighted total finite before its backward "
            "(one device sync) and returns the monitor's per-layer state sums; `_step_body` splits `clip_grad_norm_` "
            "into its own two calls (`get_total_norm`, then `clip_grads_with_norm_` with that norm: the same "
            "functions, bit for bit) and refuses a non-finite norm before the clip (`_refuse`: evidence "
            "`nonfinite/step_<n>.json`, gradients dropped, step, weights and optimizer state untouched); "
            "`save_checkpoint` refuses a non-finite parameter or optimizer-state tensor (`state_problems`); NEW "
            "read-only `gradient_monitor` (config key, in the hash): at listed steps after the update, the base and "
            "the hidden-state gradients on fixed batches, the base staged in host memory, float64 Gram per tensor, the "
            "RNG and counters handed back. Without the key the update is the one before: tests/training "
            "(test_nonfinite_refusal.py: clip bit for bit; test_gradient_monitor.py: a run with the monitor trains "
            "bit for bit as without it, CPU). Unvalidated on CUDA until the formal session's first steps. "
            "2026-12-12 (the maintainer's review of 6792129f): the finiteness checks read detached scalars only (a "
            "dict of the terms kept a weight-0 branch's graph into the next micro-batch's forward), the monitor's "
            "passes build only the terms they weigh (`_accumulate(build_unweighted=False)`), the step's learning rate "
            "reaches `param_groups` after every check, refusal evidence is written by an atomic rename "
            "(tests/training/test_micro_batch_graph_lifetime.py; a monitored CPU run bit for bit as before).",
     }),
    ("cd5a0f55fc78997a87b97bb2cf79a31ff263b8e4",
     "V3-MSE-R formal attempt 1's engine check (2026-12-12): the vLLM plugin loads an inner-model checkpoint",
     {
        "src/aadistill/initialization/adapters/recurrent_depth_vllm.py":
            "NEW `checkpoint_parameter_name`: a weight name of a checkpoint saved from the inner model (`embed_tokens.*`, "
            "`layers.*`, `norm.*`, no `model.` prefix -- R's untrained init) is read as the causal-LM class names it, "
            "as Hugging Face does through `base_model_prefix`; `load_weights` maps every name through it before "
            "`vllm_parameter_name`. Prefixed names and the head's are unchanged, so every checkpoint that loaded before "
            "loads the same tensors into the same parameters (tests/models/test_recurrent_depth.py: the inner model's "
            "names map one to one onto the class's). Formal attempt v3_mse_train_20261212_115644 stopped at its "
            "engine check on these names ('checkpoint weight embed_tokens.weight has no vLLM parameter', $0.153).",
     }),
    ("da8589c30ff77a50dbbf7b333211eab975d6cdff",
     "Endpoint-preserving inits and the parallel V3 recoveries, prepared at $0 (maintainer brief 2026-12-14)",
     {
        "src/aadistill/initialization/planning/depth_selection.py":
            "NEW MODULE: search-free depth selections, generic over the teacher's depth and the student's: "
            "`uniform_endpoint_kept(n_layers, keep)` keeps the first and the last block and the first block of each "
            "of keep - 2 near-equal contiguous interior groups (s_i = 1 + round_half_up(i (N - 2) / (K - 2)) on exact "
            "integers), `endpoint_layers`, `round_half_up`, `groups_of`. No model, experiment or depth is named; "
            "tests/initialization/test_depth_selection.py (every depth 2..80, the exact-half case).",
        "src/aadistill/training/train.py":
            "SEMANTIC CHANGE (observation only): `gradient_monitor.steps` may hold 0 -- the untrained weights, read "
            "once by the read-only monitor after the step-0 validation and before the first update of a fresh run, "
            "never on a resume. A config without 0 runs exactly as before; with it the run trains bit for bit as "
            "without the monitor (tests/training/test_gradient_monitor.py: step 0 before the first train_step, "
            "parameters equal, a resume never repeats it).",
     }),
    ("6468ed419011e6b08e498566d3f0d71a6194ac65",
     "U-FL-Merge prepared at $0: the aligned equal-weight merge (maintainer brief 2026-12-17)",
     {
        "src/aadistill/initialization/planning/layer_merge.py":
            "NEW FUNCTION `merge_aligned_uniform(adapter, members, alignments, *, n_q, n_kv, head_dim)` and its "
            "helper `_ints` / constant `ALIGNMENT_KEYS`: one block from a span's members -- each folded "
            "(`fold_norm_gains`), each after the first permuted onto the first (`permute_block`), then every slot the "
            "plain mean over all members (`MergeWeights.uniform`, `merge_blocks`); a one-member span is returned "
            "unchanged; an alignment holding anything but the three permutations is refused. It composes the existing "
            "functions, none of which changes, so M-avg's and M-act's code and results are as before. No experiment, "
            "layer or span is named (tests/initialization/test_layer_merge.py: one mean of three, not two halves; "
            "fold before mean; the singleton unchanged; a layer merged with its permuted copies keeps its function). "
            "Host float64 arithmetic only. NO CUDA SURFACE CHANGE.",
     }),
    ("0094f9d74c77d8a43cf7d84b4ae8e837b3af8609",
     "Next-kept fill of the FL structures, prepared at $0 (maintainer brief 2026-12-18 UTC)",
     {
        "src/aadistill/initialization/planning/layer_merge.py":
            "NEW FUNCTION `spans_to_next_kept_block(n_root, kept)`: the mirror of `spans_from_kept_blocks` -- each "
            "removed block p joins min{k in kept : k >= p}, so span j ends at kept[j] (its kept block is the span's "
            "LAST member); a removed block after the last kept block is refused. Integer index arithmetic only; no "
            "existing function changes, so every earlier schedule, merge and record derives as before. No model, "
            "experiment or layer is named (tests/initialization/test_layer_merge.py: the spans tile 0..n-1, each "
            "position's owner is the next kept block, the brief's two examples, the refusals). NO CUDA SURFACE CHANGE.",
     }),
    ("8b6600dcdfb768657bb820471b1e33ba59e292c3",
     "Module-output supervision prepared at $0 (maintainer brief 2026-12-26 UTC)",
     {
        "src/aadistill/training/module_output.py":
            "NEW MODULE: module-output distillation -- every block's residual writes (the attention and FFN sublayer "
            "outputs, the modules the family adapter names) against the teacher's at the same block, per KD row "
            "||s - t||^2 / ||t||^2, each point averaged over its blocks, the points averaged, the step divided by its KD "
            "rows. Teacher targets gathered at the rows in its no-graph forward and held in host memory (pinned on "
            "CUDA); the student's term an autograd function that saves no tensor through the saved-tensor hooks (so "
            "non-reentrant checkpointing has nothing of it to recompute), its gradient the hidden-state token error's "
            "per-row arithmetic; the same refusals (`NonFiniteHiddenState`), no clamp or epsilon. No model, depth, "
            "width or experiment is named. CPU: tests/training/test_module_output.py (14: reference formula, "
            "micro-batch reduction, gradient against autograd, weight 0 bit for bit, checkpointing on / off, "
            "refusals, resume identity). Unvalidated on CUDA until the coefficient diagnostic (mos_diag).",
        "src/aadistill/training/train.py":
            "NEW optional `loss.module_output` (config key, in the hash; head-row path only; refused with "
            "`loss.hidden_state`): resolved through the family adapter at construction, the teacher's targets taken "
            "in `_teacher_rows`, the student's hooks around its forward in `_student_rows`, the host buffers returned "
            "after each micro-batch's backward or failure (`_release_module`); `_accumulate` takes a fourth weight and "
            "`module_points`, its per-micro-batch body moved into `_micro_step` unchanged; `objective_gradient` takes "
            "`build_unweighted` and `module_points`; step and validation metrics `module*`; the objective's identity in "
            "the execution record and the term's implementation identity in the resume identity (only with the key). "
            "Without the key every path is the one before: tests/training (the existing suites unchanged, weight 0 bit "
            "for bit equal to no key).",
        "src/aadistill/initialization/specs/arch.py":
            "NEW base method `ArchitectureAdapter.residual_writes(block)` (raises UnsupportedCapability); no "
            "capability tag, so no family's `identity()` changes.",
        "src/aadistill/initialization/adapters/qwen3.py":
            "NEW `Qwen3Adapter.residual_writes`: {'attention': self_attn.o_proj, 'ffn': mlp.down_proj} (nothing sits "
            "between either projection and its residual add in Qwen3DecoderLayer); every existing accessor unchanged.",
     }),
    ("56d1dcf7a6adec41bea6776564e42805161f523a",
     "Multi-operator initialization prepared at $0 (maintainer brief 2026-12-27 UTC)",
     {
        "src/aadistill/training/module_output.py":
            "SEMANTIC CHANGE: NEW layer map `logical_position` -- a recurrent student's logical layer p (block "
            "config.layer_to_block[p]) against teacher block p, each call its own term, the shared block's gradient the "
            "sum over its calls; the student's adapter resolved through the family of its blocks "
            "(`families.block_family`); the student's hooks one per distinct module and point, the k-th call the k-th "
            "logical layer executing it (a call beyond the schedule refused). Under `same_index` with a stock student "
            "the same modules, terms, weights, arithmetic and order (scripts/stages/stage-1/multi_operator_initialization/"
            "compat.py: bit for bit against the sealed a2f93d21 on CPU); `objective_identity` / "
            "`implementation_identity` add the map and the schedule only for `logical_position`. CPU: "
            "tests/training/test_module_output.py (+5: per-call supervision, gradient = autograd of the reference, "
            "checkpointing counts each call once, an over-run module refused, identity schedule == same_index bit for "
            "bit). Unvalidated on CUDA until moi_prep.",
        "src/aadistill/initialization/adapters/families.py":
            "NEW `BLOCK_FAMILIES` / `block_family`: the shipped family whose adapter describes one block of a custom "
            "family (aad_recurrent_depth -> qwen3); nothing registered, every existing function unchanged.",
     }),    ("31361ab34fb1cabae50420a3821b5ef3dac9d015",
     "Robust MOS Calibration prepared at $0 (maintainer brief 2026-12-29 UTC)",
     {
        "src/aadistill/training/module_output.py":
            "SEMANTIC CHANGE: NEW optional `loss.module_output.excluded_terms` {point: [logical layer]} "
            "(`excluded_terms`, `Layout.supervised`): the excluded (logical layer, point) terms are not built -- no "
            "target captured, no student term added, no gradient from them -- and each point is re-averaged over its "
            "retained layers (weight 1 / (P |S_p|)); a shared block's calls excluded independently (the call is still "
            "counted); nothing frozen, no gradient path cut; refused: an unconfigured point, a layer out of range or "
            "not an int, a repeat, a point left with no layer. Without the key (or with empty lists) every term, "
            "weight, identity and number is the one before: tests/training/test_module_output_excluded.py (12: bit for "
            "bit without the key, the retained-terms reference and its autograd, independent shared-block calls, "
            "checkpointing, refusals) and scripts/stages/stage-1/multi_operator_initialization/compat.py (the ordinary "
            "path against the sealed a2f93d21, the recurrent path against the hybrid calibration's a09214c4: EQUAL on "
            "CPU). Unvalidated on CUDA until moi_recal.",
        "src/aadistill/training/module_outliers.py":
            "NEW: persistent upper outliers among per-term errors (log1p, modified z-score by MAD, upper side only; "
            "MAD = 0 falls back to 1.2533 MeanAD; too few terms flag nothing; non-finite or negative refused; "
            "persistent when flagged in at least min_batches; a point left with no retained term refused); the "
            "thresholds are the caller's, no model or experiment named. CPU: tests/training/test_module_outliers.py "
            "(18). Read by scripts/stages/stage-1/multi_operator_initialization/robust_calibration.py only.",
     }),    ("16f8870cb5e0876888e3928bfbc117f254e2bfaf",
     "MOI robust recalibration chain and the shared POD_GONE cost settlement (maintainer brief 2026-12-29 UTC, "
     "second round)",
     {
        "src/aadistill/infrastructure/session_runner.py":
            "SEMANTIC CHANGE: a created resource's cost is settled ONCE on every path out (`SessionRunner.settle_cost`): "
            "the orderly teardown (`teardown_now`, as before) and now a resource that stopped billing without one "
            "(POD_GONE: an operator's deletion, a provider reclaim, the watchdog), which `finish_emergency` left with "
            "no `cost` (moi_train_20261228_193605, $18.61 reconstructed by hand) -- `close_gone_resource` releases a "
            "pod the provider still lists, else confirms it gone by a fresh read (a failed read is unknown, never gone) "
            "and books the runner's clock from the resource's start to the first poll that saw it not billing (the "
            "last billing poll kept as the lower bound). A repeated closeout returns the settled record unchanged; a "
            "created resource with no recorded start books the authorization's hard cap, never zero; the record says "
            "PROVISIONAL_UNTIL_POSTED and the provider's posting is reconciled by the existing per-pod rule "
            "(mixed_governance.position). A negative runtime (a start after the clock) is clamped at 0. "
            "tests/infrastructure/test_pod_gone_cost_is_settled.py (15: teardown, external deletion, a still-listed "
            "stopped pod, failed and transient confirmation reads, repeated closeouts, unknown runtime and price, "
            "late posting reconciled per pod, an unknown cost keeping the budget closed; three gates mutated and "
            "caught). No CUDA path.",
     }),
    ("6fc721d57d90faf6106f78c148550d8f597b94c1",
     "No-gradient diagnostic of the excluded module-output terms (diagnose_excluded)",
     {
        "src/aadistill/training/module_output.py":
            "SEMANTIC CHANGE: NEW optional `loss.module_output.diagnose_excluded` (bool, default false; "
            "`diagnoses_excluded`, `Layout.diagnosed` / `Layout.diagnoses`): the excluded terms' teacher targets are "
            "captured in the same teacher forward (after the built terms' in the target buffer; not checked, they "
            "refuse nothing); the student's hook of an excluded call measures the built terms' reduction (`_value`) "
            "on the detached output under no_grad and moves the scalar to the host at once "
            "(`ModuleSupervision.diagnose` -> `diagnosed`), never into `loss_sum`, `by_term`, autograd or a "
            "refusal; `finish` requires each once; `summarize` keeps `aux` / `by_point` over the built terms, "
            "`by_point_layer` holds every term, and adds `diagnostic` (retained / excluded / full means, mos_full at "
            "1 / (P L_p), mos_robust = aux, mos_robust_weighted, counts, rule) only when diagnosing, and refuses an "
            "excluded term nobody diagnosed; `implementation_identity` names the diagnosed terms, "
            "`objective_identity` is unchanged. Absent / false: every number, log and identity bit for bit "
            "(against 6fc721d5 on CPU: 6 configurations, gradients, step logs, evaluation, buffers, identities). "
            "CPU: tests/training/test_module_output_diagnostics.py (27: absent/false bit for bit, loss + every "
            "gradient + update bit-identical with the key, with and without checkpointing, uneven micro-batches, "
            "float64 reference and bit-equality with the built term, mos_full / robust / weighted, shared-block "
            "calls, recompute counted once, non-finite diagnostic logged and not refused while a non-finite built "
            "term still refuses, buffer bytes, validation, identities, refusals). Unvalidated on CUDA.",
        "src/aadistill/training/train.py":
            "SEMANTIC CHANGE: `_accumulate` returns the diagnosed terms in `module_diagnosed_by_term` (only when the "
            "layout diagnoses; `module_by_term`, `module` and the micro-batch evidence stay the optimized term's); "
            "the step log passes them to `summarize` and logs `module_diagnostic` (and the per-layer log in strict "
            "JSON names) only when present; validation the same (`val_module_diagnostic`). `module` stays the "
            "optimized robust term. `diagnosed` is read with getattr so an implementation of the term without it "
            "(the sealed module_output.py that scripts/stages/stage-1/multi_operator_initialization/compat.py runs "
            "through this trainer) still runs: compat.compare reports EQUAL against the sealed a2f93d21 on CPU. "
            "Without the key: bit for bit (as above).",
     }),
)



#: The tip the CURRENT round was reviewed at.
REVIEWED_TIP = ROUNDS[-1][0]

# --- historical CUDA validation, and the current one ------------------------
#
# These are two different facts and this file keeps them apart.
#
# The HISTORICAL validation ran on 2026-09-10 at execution SHA 7027a8f4 against
# the flat operator layout. That fact is immutable and is not repointed: the
# evidence names the bytes it actually executed, and no later refactor can make
# that SHA validate code it never saw. Three of the six paths it names no longer
# exist, because the topology migration moved them -- so the correct CURRENT
# assertion about the historical surface is an explicit REFUSAL to revalidate
# it here, not a demand that yesterday's experiment resolve against today's
# packages.
#
# The CURRENT validation is a separate record with its own SHA and its own
# surface, derived from what the batched execution path actually reads rather
# than inherited from the old tuple.

#: The GPU execution commit of the 2026-09-10 validation. Historical.
HISTORICAL_EXECUTION_SHA = "7027a8f4c0a7684c892b483a2193025cc26c1b58"

#: Verbatim from that review's clause 5, resolved to the files as they were
#: named THEN. Preserved exactly; not repointed at the migrated paths.
HISTORICAL_CUDA_VALIDATED_SURFACE = (
    "src/aadistill/initialization/operators/attention_activation.py",
    "src/aadistill/initialization/statistics/attention.py",
    "src/aadistill/initialization/device.py",
    "src/aadistill/initialization/planning/fixed_path.py",
    "src/aadistill/initialization/adapters/__init__.py",
    "src/aadistill/initialization/adapters/qwen3.py",
)

#: Where each moved path's content went, so the refusal can say so rather than
#: merely reporting an absence.
HISTORICAL_SURFACE_SUCCESSORS = {
    "src/aadistill/initialization/operators/attention_activation.py":
        "src/aadistill/initialization/operators/attention/gqa/activation_importance.py",
    "src/aadistill/initialization/statistics/attention.py":
        "src/aadistill/initialization/operators/attention/gqa/_statistics.py",
}

#: The surface the NEXT real-CUDA validation must cover: every file whose
#: semantics materially determine a batched calibration forward.
#:
#: **HAND-MAINTAINED, and deliberately not called a derived closure.** Nothing
#: computes it: it was written by reading the batched execution path, and it
#: stays correct only while someone keeps reading. The repository DOES have a
#: derived closure -- `configs/stages/stage-1/phase_c1/executable_closure.json`,
#: produced by walking import edges -- and conflating the two would let a reader
#: assume a machine is checking this list when none is. What the tests below
#: check is narrower and honest: that every path on it exists, that the two
#: no-forward operators are absent, and that each forwarding operator is
#: present. That is a consistency check on a human list, not a derivation.
CURRENT_CUDA_SURFACE = (
    "src/aadistill/initialization/calibration/batching.py",
    "src/aadistill/initialization/calibration/packing.py",
    "src/aadistill/initialization/execution.py",
    "src/aadistill/initialization/device.py",
    "src/aadistill/initialization/planning/fixed_path.py",
    "src/aadistill/initialization/adapters/__init__.py",
    "src/aadistill/initialization/adapters/qwen3.py",
    "src/aadistill/initialization/operators/_common.py",
    "src/aadistill/initialization/operators/attention/gqa/_common.py",
    "src/aadistill/initialization/operators/attention/gqa/_statistics.py",
    "src/aadistill/initialization/operators/attention/gqa/activation_importance.py",
    "src/aadistill/initialization/operators/attention/gqa/causal_kl.py",
    "src/aadistill/initialization/operators/composite/stage1_sandwich.py",
    "src/aadistill/initialization/operators/depth/_common.py",
    "src/aadistill/initialization/operators/depth/causal_kl_greedy.py",
    "src/aadistill/initialization/operators/ffn/dense/activation_importance.py",
    "src/aadistill/initialization/operators/width/residual/global_pca.py",
    "src/aadistill/initialization/statistics/collect.py",
    "src/aadistill/initialization/statistics/contribution.py",
    #: The reference-support reduction DEPTH runs on every candidate, and the
    #: scored-row forward it runs under `prediction_rows="scored_v1"`.
    "src/aadistill/initialization/scoring/support.py",
    "src/aadistill/initialization/scoring/rows.py",
    #: The student Top-K entropy DEPTH runs per candidate under a declared
    #: scoring objective. CPU-verified; owes the GPU validation with D2.
    "src/aadistill/initialization/scoring/objective.py",
    #: The root forward over the mixture that the redesigned D2's DEPTH and
    #: weighted statistics read. CPU-verified; owes the D2 GPU validation.
    "src/aadistill/initialization/scoring/reference_store.py",
    #: D2 v3's float32 head logits and candidate-only retrieval, run per DEPTH
    #: candidate and per state evaluation. CPU-verified; owes the D2 v3 GPU
    #: validation.
    "src/aadistill/initialization/scoring/output_head.py",
)

#: Backwards-compatible alias for the constraint that a declared core change may
#: not quietly cover a file the HISTORICAL review pinned.
CUDA_VALIDATED_SURFACE = HISTORICAL_CUDA_VALIDATED_SURFACE


#: Core modules a later round MOVED, mapped to where their content went.
#:
#: A declaration names the path a change landed on *at the time that round was
#: reviewed*. When a later round reorganises the package, an earlier round's
#: declared path can stop existing — and then it is in the expected set forever
#: while the live diff can never report it again, because a deleted file has no
#: content to classify as semantic.
#:
#: The fix is NOT to edit the earlier round: that round really did declare that
#: path, and rewriting it would falsify what was reviewed. The two things are
#: simply different questions — *what did that round declare* (historical) and
#: *what does the tree contain now* (current) — and this table is the join
#: between them. An entry is only admissible when the round that performed the
#: move declares the destination, which the assertion below enforces.
#: **The map must be COMPLETE, not only as complete as git's rename
#: detection.** Every one of these moves happened in the 2026-09-25 topology
#: migration, but only `depth.py` was recorded — because git was pairing the
#: other five as renames and `--name-only` reports a rename as its destination
#: alone, so nothing ever asked where they went. The moment this round edited
#: `attention/gqa/activation_importance.py` enough to drop its similarity to
#: `attention_activation.py` to 4%, git stopped pairing them and reported a
#: delete, and the omission surfaced across 27 parametrisations at once.
#:
#: A heuristic deciding whether a bookkeeping entry is required is not a
#: contract. All six are listed, so no future edit's similarity score can
#: change what this file knows.
MOVED_BY_A_LATER_ROUND: dict[str, tuple[str, ...]] = {
    "src/aadistill/initialization/operators/depth.py": (
        "src/aadistill/initialization/operators/depth/_common.py",
        "src/aadistill/initialization/operators/depth/positional.py",
        "src/aadistill/initialization/operators/depth/causal_kl_greedy.py",
    ),
    "src/aadistill/initialization/operators/attention_activation.py": (
        "src/aadistill/initialization/operators/attention/gqa/"
        "activation_importance.py",
    ),
    "src/aadistill/initialization/operators/attention.py": (
        "src/aadistill/initialization/operators/attention/gqa/_common.py",
        "src/aadistill/initialization/operators/attention/gqa/weight_proxy.py",
    ),
    "src/aadistill/initialization/operators/ffn.py": (
        "src/aadistill/initialization/operators/ffn/dense/"
        "activation_importance.py",
    ),
    "src/aadistill/initialization/operators/width.py": (
        "src/aadistill/initialization/operators/width/residual/global_pca.py",
    ),
    "src/aadistill/initialization/operators/composite.py": (
        "src/aadistill/initialization/operators/composite/stage1_sandwich.py",
    ),
}


def declared_from(round_index: int) -> dict[str, str]:
    """Every semantic change declared by this round and every later one.

    Measured from an older base, a later round's declared change is also in the
    diff -- so the expected set for round i is the union from i onward, and
    nothing else is admissible.

    A path a later round moved away is dropped, because the tree cannot report
    it any more; its successors are declared by the round that moved it and are
    checked like any other entry.
    """
    out: dict[str, str] = {}
    for _tip, _label, changes in ROUNDS[round_index:]:
        out.update(changes)
    for gone, successors in MOVED_BY_A_LATER_ROUND.items():
        if gone in out and not Path(gone).exists():
            missing = [s for s in successors if s not in out]
            assert not missing, (
                f"{gone} was moved but its successors are undeclared: {missing}. "
                "A move is only accounted for when the round that performed it "
                "declares where the content went.")
            out.pop(gone)
    return out


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True,
                          text=True, check=True).stdout


@pytest.fixture(scope="module")
def changed_core() -> list[str]:
    out = git("diff", "--name-only", REVIEWED_TIP).split()
    return [f for f in out if f.startswith("src/aadistill/") and f.endswith(".py")]


def strip_docstrings(tree: ast.AST) -> ast.AST:
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                          ast.ClassDef)):
            body = getattr(n, "body", None)
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                n.body = body[1:] or [ast.Pass()]
    return tree


def shape(source: str) -> str:
    """Everything except the prose."""
    return ast.dump(strip_docstrings(ast.parse(source)))


def at_base(base: str, path: str) -> str | None:
    """A core file's source at `base`, or None if it did not exist there."""
    out = subprocess.run(["git", "show", f"{base}:{path}"], cwd=REPO,
                         capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else None


def is_semantic(base: str, path: str) -> bool:
    """Did this file's executable shape change since `base`?

    A file ABSENT at the base is semantic by construction: new executable core
    is a semantic change whatever its contents, and there is no previous shape
    to compare it to.

    A file absent **now** is a deletion, and a deletion has no shape to compare.
    It is accounted for by :data:`MOVED_BY_A_LATER_ROUND`, which drops it from
    the expected set for exactly the rounds whose diff still reports it, and by
    :func:`test_every_deleted_core_file_is_accounted_for` below, which refuses a
    disappearance nothing explains. So this answers False rather than raising.

    **Both branches exist because this function used to raise instead of
    answering, and it has now done so twice.** The first time it called
    `git show` unchecked, so the round that ADDED a core module took every
    parametrisation of this check down with a `CalledProcessError`. The second
    was subtler and is why the deleted-now branch is here: a path git had been
    reporting as a RENAME reappeared as a separate delete+add the moment the
    destination file was edited enough to fall under git's similarity
    threshold. Nothing about the deletion changed — only how `git diff` chose to
    describe it — and the check died on a `FileNotFoundError` across 27
    parametrisations. A guard that errors instead of answering is a guard whose
    answer nobody has.
    """
    if not (REPO / path).is_file():
        return False
    before = at_base(base, path)
    if before is None:
        return True
    return shape(before) != shape((REPO / path).read_text())


def deleted_core_since(base: str) -> list[str]:
    """Core files `git diff` reports against `base` that no longer exist."""
    return sorted(f for f in git("diff", "--name-only", base).split()
                  if f.startswith("src/aadistill/") and f.endswith(".py")
                  and not (REPO / f).is_file())


def test_every_deleted_core_file_is_accounted_for():
    """A core module may not simply vanish between rounds.

    `is_semantic` answers False for a path that no longer exists, which is
    correct — there is no shape to compare — but on its own it would let a
    silently deleted core module pass unnoticed. This is the other half: every
    disappearance has to be named in `MOVED_BY_A_LATER_ROUND` together with
    where its content went.
    """
    unexplained = sorted(set(deleted_core_since(ROUNDS[0][0]))
                         - set(MOVED_BY_A_LATER_ROUND))
    assert unexplained == [], (
        f"core files deleted since {ROUNDS[0][0][:8]} with no entry in "
        f"MOVED_BY_A_LATER_ROUND: {unexplained}. A move is only accounted for "
        "when the round that performed it says where the content went.")


# --- 1. the two CUDA validations, kept apart --------------------------------

@pytest.mark.parametrize("path", HISTORICAL_CUDA_VALIDATED_SURFACE)
def test_the_historical_surface_is_either_intact_or_explicitly_not_revalidatable(path):
    """One assertion, two admissible outcomes, and no third.

    A path the migration did not touch must still be byte-identical to the
    commit the GPU evidence names -- that claim is unchanged and still checked.

    A path the migration MOVED cannot satisfy that and must not pretend to: the
    file is gone, its content lives somewhere the 2026-09-10 run never executed,
    and the honest current statement is that the historical validation is not
    revalidatable against this tree. What is forbidden is the middle case -- a
    file still sitting at its historical path with different bytes, which would
    let `7027a8f4` appear to validate code it never saw.
    """
    live = REPO / path
    successor = HISTORICAL_SURFACE_SUCCESSORS.get(path)
    if not live.is_file():
        assert successor is not None, (
            f"{path} is on the historical CUDA surface, is absent from the tree, "
            "and no successor is recorded. An unexplained absence is exactly "
            "what this check exists to refuse.")
        assert (REPO / successor).is_file(), (
            f"{path} was moved to {successor}, which does not exist either")
        assert git("show", f"{HISTORICAL_EXECUTION_SHA}:{path}"), (
            "the historical bytes must remain retrievable from the commit the "
            "evidence names, which is what keeps the old fact true")
        return
    if path in HISTORICAL_SURFACE_CHANGED_PENDING_REVALIDATION:
        #: Changed on purpose, declared, and owed a NEW validation. The old
        #: evidence is explicitly NOT claimed for it -- which is the whole
        #: point of saying so here instead of quietly widening the tuple.
        assert path in CURRENT_CUDA_SURFACE
        return
    assert live.read_text() == git("show", f"{HISTORICAL_EXECUTION_SHA}:{path}"), (
        f"{path} still sits at its historical path but its bytes differ from "
        f"execution SHA {HISTORICAL_EXECUTION_SHA[:8]}. Either restore it or "
        "move it and record a successor; do not let the old evidence appear to "
        "cover new code.")


def test_the_historical_validation_is_not_repointed_at_the_new_code():
    """The specific misreport item 4 forbids.

    No file the migration created may be listed on the historical surface. If
    one ever were, `7027a8f4` would be claimed to have validated code written
    weeks after it ran.
    """
    born_after = {
        "src/aadistill/initialization/calibration/batching.py",
        "src/aadistill/initialization/execution.py",
        *HISTORICAL_SURFACE_SUCCESSORS.values(),
    }
    assert not (born_after & set(HISTORICAL_CUDA_VALIDATED_SURFACE)), (
        "the historical CUDA surface names code that did not exist when it ran")


def test_the_current_surface_is_derived_from_the_batched_execution_path():
    """Minimal but truthful: every file on it exists and actually participates."""
    for path in CURRENT_CUDA_SURFACE:
        assert (REPO / path).is_file(), f"current CUDA surface names {path}"
    # The two operators that run no calibration forward are deliberately absent.
    for absent in ("operators/attention/gqa/weight_proxy.py",
                   "operators/depth/positional.py"):
        assert f"src/aadistill/initialization/{absent}" not in CURRENT_CUDA_SURFACE, (
            f"{absent} performs no calibration forward; batching cannot change "
            "its result, so it does not belong on the batched-execution surface")
    # ... and every operator that DOES run one is present.
    for required in ("attention/gqa/activation_importance",
                     "depth/causal_kl_greedy",
                     "ffn/dense/activation_importance",
                     "width/residual/global_pca",
                     "composite/stage1_sandwich"):
        assert any(required in p for p in CURRENT_CUDA_SURFACE), required
    assert "src/aadistill/initialization/calibration/batching.py" in CURRENT_CUDA_SURFACE


def test_no_declared_change_hides_behind_the_historical_surface(changed_core):
    """A file still at a historical path must not be edited silently."""
    still_there = [p for p in HISTORICAL_CUDA_VALIDATED_SURFACE
                   if (REPO / p).is_file()]
    overlap = sorted(set(changed_core) & set(still_there)
                     - set(declared_from(len(ROUNDS) - 1)))
    assert overlap == [], (
        f"historical surface touched without declaring it: {overlap}")


# --- 2. every other change is prose-only, or declared ----------------------

@pytest.mark.parametrize("index", range(len(ROUNDS)),
                         ids=[r[1] for r in ROUNDS])
def test_every_other_core_change_is_prose_only_or_declared(index):
    """The check that reading dozens of diffs by eye would not reliably make.

    Run once per review round, from that round's own reviewed tip. From an older
    base a later round's declared change is also in the diff, so the admissible
    set is the union from that round onward -- and nothing else. An edit that
    rode along with a docstring sweep appears here as an unexplained entry.
    """
    base = ROUNDS[index][0]
    changed = [f for f in git("diff", "--name-only", base).split()
               if f.startswith("src/aadistill/") and f.endswith(".py")]
    semantic = {f for f in changed if is_semantic(base, f)}
    expected = set(declared_from(index))
    assert semantic == expected, (
        f"from {base[:8]} ({ROUNDS[index][1]}), core semantic changes disagree "
        "with what is declared:\n"
        + "\n".join(f"  {f}" for f in sorted(semantic ^ expected)))


def test_this_rounds_declaration_is_not_empty():
    """A round that declares nothing while changing behaviour would pass the
    check above only by making the expected set match a wrong observation."""
    assert ROUNDS[-1][2], "the current round declares no semantic change"


#: (core path, the round that declared it). Each named semantic change is
#: checked against ITS OWN round, not against whichever round happens to be
#: last: this test read `ROUNDS[-1]` and broke the moment a later round was
#: appended, which would have pushed someone toward deleting it rather than
#: binding it correctly.
NAMED_SEMANTIC_CHANGES = (
    ("src/aadistill/runtime/pod_environment.py",
     "b2ecdff83ee0a7653eea7872b5af6739a4de4381"),
    ("src/aadistill/infrastructure/session_runner.py",
     "0103467384ca0013ddc0caa9dc18c92aadfa5c78"),
    #: The one a logs reorganisation could most easily have been called a
    #: docstring sweep: its diff is a default-empty field and two path
    #: compositions, and it went undeclared for exactly that reason.
    ("src/aadistill/runtime/run_layout.py",
     "8a6bbcaafa761ffca0b2697c5f68182798a2709d"),
    #: The one most easily called a performance refactor: its diff is a device
    #: argument and an accumulator that stays where it was computed, and the
    #: numbers it produces MOVE. A round that described this as leaving the
    #: arithmetic alone would be reporting a numerics change as a no-op.
    ("src/aadistill/initialization/statistics/contribution.py",
     "7b376424f45924b8745184b4bc9bf98fe5463d4b"),
    #: The one whose executable diff is TWO LINES under a docstring that grew
    #: by fifteen -- `save()` gaining the `mkdir` for its own parent. That is
    #: precisely the shape this file exists to catch, so it is named: a round
    #: reporting it as prose would be reporting an evidence-path change, on the
    #: save that runs right after a pod starts billing, as a no-op.
    ("src/aadistill/infrastructure/session_runner.py",
     "b342861f0771084c5191210cede553cced139c7c"),
)


@pytest.mark.parametrize("path,tip", NAMED_SEMANTIC_CHANGES,
                         ids=lambda v: v.split("/")[-1])
def test_a_named_change_is_declared_as_semantic_not_prose(path, tip):
    """Describing either as a docstring sweep is the misreport this file exists
    to prevent, so each is named and each is measured."""
    round_ = next(r for r in ROUNDS if r[0] == tip)
    declared = round_[2]
    assert path in declared, f"{tip[:8]} does not declare {path}"
    assert "SEMANTIC CHANGE" in declared[path]
    # And it really is one, measured rather than asserted.
    assert shape(git("show", f"{tip}:{path}")) != shape((REPO / path).read_text())


def test_the_prose_sweep_actually_covered_the_core():
    """A guard on the guard above: if almost nothing changed in prose,
    the parametrized check would pass close to vacuously."""
    changed = [f for f in git("diff", "--name-only", ROUNDS[0][0]).split()
               if f.startswith("src/aadistill/") and f.endswith(".py")]
    prose_only = set(changed) - set(declared_from(0))
    assert len(prose_only) >= 20, (
        f"only {len(prose_only)} core files changed in prose; the ownership "
        "sweep was expected to reach far more than that")


#: Historical-surface files this round deliberately changed, each owing the NEW
#: CUDA validation rather than claiming cover from the old one. Kept as an
#: explicit, reviewable list: a file may not drift onto the validated surface
#: silently, and the test below requires every entry to be declared by the
#: current round and to appear on the current validation surface.
HISTORICAL_SURFACE_CHANGED_PENDING_REVALIDATION = (
    "src/aadistill/initialization/planning/fixed_path.py",
    "src/aadistill/initialization/adapters/qwen3.py",
)
