#!/usr/bin/env python3
"""Canonical inventory of every checkpoint and weight artifact, wherever it lives.

    PYTHONPATH=src:scripts python scripts/maintenance/consolidation/build_checkpoint_registry.py \
        --hash --relay --out logs/maintenance/inventories/checkpoint_registry.json

Nothing is deleted here. This produces the registry a deletion pass may act on,
and the rule is that no file is removed before it appears in this file with a
class, a hash and a justification.

Three storage areas, because "is there another copy?" cannot be answered from one:

    local        artifacts/ in the repo AND /home/ecs-user/aad-artifacts, the
                 out-of-tree store every pod session collects into. The second one
                 holds the overwhelming majority of the bytes and was invisible to
                 the first version of this script, which is why it is named here
    relay        AlphaAvatar/aadistill-artifacts — the artifact store pods fetch from
    repository   anything git actually tracks. Expected to be empty (AGENTS.md 2.5)

Retention classes, from the consolidation brief:

    canonical                the accepted result of a completed experiment
    control                  a baseline another accepted result is measured against
    behavioral_anchor        the current best behaviour, or a reference for it
    diagnostic               produced to answer a question, not to be promoted
    reproducibility_required needed to reproduce an accepted endpoint
    superseded               a later checkpoint replaced its role
    duplicate                byte-identical or trivially reconstructable copy
    failed_or_partial        an interrupted or OOM-killed run
    deletable                safe to remove once a tombstone records it

A checkpoint is `deletable` only when it is none of the protective classes, its
scientific status is captured elsewhere, and its hash survives in this registry.

**Deleting from the relay is not a way to reclaim relay storage**, and this
script never proposes it. On a Hugging Face repository at its LFS limit, removing
a file from the current revision frees nothing — the object stays referenced by
history — and the operations that would free it are exactly the ones that must
not run unattended. `by_prefix` in the relay section is therefore a map for a
human decision, not a deletion plan.

**A hash-verified relay copy does not by itself make a local copy deletable.** A
canonical initialization, a permanent control, a finalist, an artifact the
experiment index or a living recovery path names, and anything unique stays local
whatever the relay holds. The relay column exists so that fact is *checked*
rather than assumed; the `relay_verified` flag says a second copy exists, and
`disposition` says whether that matters.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))
#: `scripts` too: the logical identities below are DERIVED from application
#: modules (`stages.d_series.incumbent`), and the documented invocation sets
#: only PYTHONPATH=src. Without this the incumbent derivation failed on an
#: import and was recorded as "undetermined" — a registry quietly missing
#: the identity of the checkpoint every later round challenges.
sys.path.insert(0, str(REPO_ROOT / "scripts"))

RELAY_REPO = "AlphaAvatar/aadistill-artifacts"
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt")

#: Local storage roots. The second is out of tree: pod sessions collect into it,
#: nothing in the repository points at it, and it is where the bytes actually are.
LOCAL_ROOTS = ((REPO_ROOT / "artifacts", "repo_artifacts"),
               (Path("/home/ecs-user/aad-artifacts"), "external_store"))

#: Shared by every D-series row the programme closure made consumer-less.
D_SERIES_CLOSED = (
    "The D-series is CLOSED (maintainer decision 2026-10-17, "
    "logs/stages/stage-1/families/d_series/closeout/programme_closeout.json): "
    "every consumer is terminal and the measurement evidence is durable in "
    "the run records")

#: path suffix -> classification. `disposition` is the proposal a deletion pass
#: reads; `never_delete` records which clause of the retention rule protects it.
CLASSIFY: dict[str, dict] = {
    #: RI-S1's groups (DW before D: "groups/D" is a substring of "groups/DW"). Their weights were retired 2026-11-19
    #: (maintainer; tombstones devbox_20261119_ri_s1_{D,W,DW}, logs/maintenance/storage/devbox_cleanup_20261119.json):
    #: what is left in each directory is its config, MANIFEST and hashes -- evidence, kept.
    "stage1_reasoning_inheritance/913433664fce0fed/groups/DW": dict(
        experiment="RI-S1", role="DW (the packed Top-1 1f5e4b42): config and hashes; the weights are retired",
        retention="evidence", status="retired_weights",
        why="the identity of a retired checkpoint (RI-S1 closed 2026-11-14; tombstone devbox_20261119_ri_s1_DW)",
        never_delete="evidence beside retired weights: the config, manifest and hashes stay",
        reconstruction="driver.py's mapping and groups steps from the teacher and the frozen mapping; RI-S1 rebuilt it "
                       "to the journal Top-1's artifact digest",
        reconstruction_cost="one L40S, about 30 min", disposition="keep"),
    "stage1_reasoning_inheritance/913433664fce0fed/groups/W": dict(
        experiment="RI-S1", role="W: config and hashes; the weights are retired",
        retention="evidence", status="retired_weights",
        why="the identity of a retired checkpoint (RI-S1 closed 2026-11-14; tombstone devbox_20261119_ri_s1_W)",
        never_delete="evidence beside retired weights: the config, manifest and hashes stay",
        reconstruction="driver.py's mapping and groups steps from the teacher and the frozen mapping",
        reconstruction_cost="one L40S, about 30 min", disposition="keep"),
    "stage1_reasoning_inheritance/913433664fce0fed/groups/D": dict(
        experiment="RI-S1", role="D: config and hashes; the weights are retired",
        retention="evidence", status="retired_weights",
        why="the identity of a retired checkpoint (RI-S1 and RI-LM1 closed; tombstone devbox_20261119_ri_s1_D)",
        never_delete="evidence beside retired weights: the config, manifest and hashes stay",
        reconstruction="driver.py's groups step from the teacher and the frozen mapping (its kept blocks K); RI-LM1's "
                       "pod matched every tensor's digest (layer_merge/d_tensor_digests.json)",
        reconstruction_cost="one L40S, a few minutes", disposition="keep"),
    #: TPI1's products on the dev box (launch.py retain; logs/stages/stage-1/teacher_parent_initialization/storage/
    #: local_retention.json). The relay copies of the three weight files were retired 2026-11-18 (tombstones
    #: relay_20261118_tpi1_*); the mapping and the statistics are also on the relay. Both finals' weights were retired
    #: 2026-12-01 for dev-box disk (maintainer; tombstones devbox_20261201_tpi1_*): their configs stay here.
    "aad-artifacts/stage1_teacher_parent_init/A_teacher_parent-s": dict(
        experiment="TPI1", role="A_teacher_parent's final weights of one training seed (A-MIX-6cat-sr, step 9701, fp32)",
        retention="canonical", status="active",
        why="the measured endpoint of a completed study (analyses/teacher_parent.json: H-T NOT_DISTINGUISHED)",
        never_delete="the only copy (relay copy retired 2026-11-18); the endpoint the report's evaluations measured",
        reconstruction="retrain: launch.py --kind teacher_parent_train from the init (new weights, not these bytes)",
        reconstruction_cost="one L40S, about 9.2 h per seed", disposition="keep"),
    "aad-artifacts/stage1_teacher_parent_init/init/": dict(
        experiment="TPI1", role="A_teacher_parent's initialization (bf16), its frozen mapping and the teacher's "
                                "residual statistics",
        retention="reproducibility_required", status="active",
        why="the input of both TPI1 training seeds; the statistics are what the width PCA was built from (SOB1 "
            "phase 1's residual-width build read their relay copy, sha256 e4145e38...; that phase is COMPLETE and "
            "closed)",
        never_delete="the init's and the statistics' only copies (the init's relay copy retired 2026-11-18; the "
                     "statistics' relay copy retired 2026-11-20 as a redundant copy by the maintainer's decision, "
                     "tombstone relay_20261120_tpi1_teacher_residual_statistics); the mapping is also on the relay",
        reconstruction="init_driver.py from the teacher, selection.json and the replayed statistics (gated bit for "
                       "bit against the journal)",
        reconstruction_cost="one L40S, about 25 min", disposition="keep"),
    #: The Stage 1 depth initialization baseline (maintainer decision 2026-12-08: R, depth_margin_selection's real-margin
    #: arm; configs/stages/stage-1/depth_initialization_baseline.json): R's seed-20260726 final, on the dev box since
    #: storage option A (2026-12-05). Its init and its seed-20260801 final are on the relay (`depth_baseline_anchors`).
    "aad-artifacts/stage1_depth_margin_selection/depth_margin_real-s20260726/final": dict(
        experiment="depth_margin_selection", role="R's seed-20260726 trained final (fp32): the Stage 1 depth "
                                                  "baseline's seed-matched comparator at 20260726",
        retention="canonical", status="active",
        why="the Stage 1 depth initialization baseline's anchor (maintainer 2026-12-08; "
            "configs/stages/stage-1/depth_initialization_baseline.json :: post_training_comparators)",
        never_delete="the depth baseline's seed-20260726 comparator and its only copy (relay copy relocated to the dev "
                     "box 2026-12-05, tombstone relay_dms_option_a_dms_final_depth_margin_real_e8b05426a82b8dd5)",
        reconstruction="retrain: logs/stages/stage-1/depth_margin_selection/plans/training_plan_depth_margin_real.json "
                       "from R's init (new weights, not these bytes)",
        reconstruction_cost="one L40S training session, about $16", disposition="keep"),
    #: SOB1's three phase-1 initializations and mappings, retained from the relay (launch.py retain; logs/stages/stage-1/
    #: single_operator_budget/storage/local_retention.json), and phase 2's six finals (<arm>-s<seed>/final/;
    #: storage/local_retention_phase2.json): FFN + attention's two moved here from the relay on 2026-11-26 (maintainer
    #: 2026-11-27, storage option a; relocate_relay_finals.py), their relay copies retired as redundant. 2026-12-01
    #: (maintainer, dev-box disk): the three seed-20260801 finals' weights and the depth init's dev-box copy retired
    #: (tombstones devbox_20261201_sob1_*); their configs and completion records stay here. 2026-12-06 (maintainer,
    #: dev-box disk): the width and FFN + attention seed-20260726 finals' and initializations' weights retired
    #: (tombstones devbox_20261206_sob1_*); what remains is D (the depth init and its seed-20260726 final).
    "aad-artifacts/stage1_single_operator_budget/": dict(
        experiment="SOB1", role="a ~2B single-operator initialization (bf16) or its mapping, or a phase-2 final",
        retention="reproducibility_required", status="active",
        why="the initializations were the inputs of phase 2's six recovery runs (plans/training_plan_<arm>.json; "
            "phase 2 COMPLETE, its kind closed, so no run consumes them now); a final is a measured endpoint of the "
            "completed study (results/study_completion.json, 2026-11-25 COMPLETE)",
        never_delete="D's init and seed-20260726 final weights were retired 2026-12-08 (maintainer: R became the depth "
                     "baseline, D a historical control read from its evidence; tombstones devbox_20261208_sob1_*): no "
                     "SOB1 weight file is left here, only configs, records and sealed sets. Before that: D's "
                     "seed-20260726 final was its only copy (relay copy retired, tombstones relay_sob1_train_*) and "
                     "D's init was here since its relocation from the relay (2026-12-05). Retired (maintainer, dev-box "
                     "disk): the three seed-20260801 finals' weights 2026-12-01 (tombstones devbox_20261201_sob1_*); "
                     "the width and FFN + attention seed-20260726 finals' and initializations' weights 2026-12-06 "
                     "(tombstones devbox_20261206_sob1_*), their configs, records and sealed sets stay. DECLARED CONSUMERS (DMR1, prepared 2026-11-26): the depth "
                     "initialization is variant 1's base (its tensor digests, configs/stages/stage-1/depth_merge/"
                     "depth_init_tensor_digests.json) and the KEPT path's training-pre initialization of variants 2 "
                     "and 3 (its relay copy; configs/stages/stage-1/depth_recurrence/design.json :: base.kept_init); "
                     "the depth finals were the retained weights of comparison 1's and the KEPT path's comparison "
                     "2's control (their sealed sets are what the comparisons read; maintainer 2026-11-26: keep); "
                     "seed 20260726's is kept, seed 20260801's weights retired 2026-12-01 (maintainer), its sealed "
                     "sets stay",
        reconstruction="phase1_driver.py's build of the arm from the teacher and selection.json (journal-gated)",
        reconstruction_cost="one L40S, 0.2-1.5 h per arm", disposition="keep"),
    #: RI-LM1's candidates were kept as span-block deltas over D; both deltas (and their second hard links) were retired
    #: 2026-11-19 with D (tombstones devbox_20261119_rilm1_*): whatever is left under the prefix is evidence
    "aad-artifacts/stage1_layer_merge/": dict(
        experiment="RI-LM1", role="what remains of a retired layer-merge candidate (its delta retired 2026-11-19)",
        retention="evidence", status="retired_weights",
        why="RI-LM1 closed 2026-11-15; its deltas retired with their base D",
        never_delete="evidence beside retired weights",
        reconstruction="layer_merge_driver.py build from the teacher and the run's statistics",
        reconstruction_cost="one L40S, about 10 min with the statistics kept", disposition="keep"),
    "stages/stage-1/qwen3_0p6b_init_v0/checkpoint": dict(
        experiment="E1-E8", role="positional Stage-1 initialization (FP lineage)",
        retention="canonical", status="active",
        why="the pinned control initialization every E1/E4/E6/E7/E8 arm descends "
            "from; reproducing any accepted result needs it, and it is the "
            "Phase-A probe base",
        never_delete="canonical initialization; named by the experiment index and "
                     "by a living recovery path",
        reconstruction="PYTHONPATH=src python scripts/init/build_stage1_init.py "
                       "against the pinned Stage-0 activation cache aaeb2e4c…",
        reconstruction_cost="$0 (CPU)", disposition="keep"),
    "stages/stage-1/e8_contribution_init_v1/checkpoint": dict(
        experiment="E8a",
        role="contribution-guided fully-compressed initialization (FC)",
        retention="canonical", status="active",
        why="E8a's accepted treatment initialization, single-variable against the "
            "control",
        never_delete="canonical initialization; named by the experiment index",
        reconstruction="the E8a initialization recipe against the same Stage-0 "
                       "cache and the frozen depth map",
        reconstruction_cost="$0 (CPU)", disposition="keep"),
    "stages/stage-3/rescued/e1_r2960k_sb_pca": dict(
        experiment="E1/E6", role="2.96M rung, seed sb",
        retention="canonical", status="active",
        why="part of the accepted E1 scale curve",
        never_delete="accepted experiment checkpoint; the relay holds its "
                     "evaluations but NOT its weights, so this is the only copy",
        reconstruction="a paid recovery run of configs/stages/stage-3/e1/e1_r2960k_sb_pca.json",
        reconstruction_cost="paid GPU (a full 2.96M-token recovery)",
        disposition="keep"),
    "stages/stage-0/qwen3_4b_thinking_v1": dict(
        experiment="Stage 0", role="teacher activation statistics cache",
        retention="reproducibility_required", status="active",
        why="every structural initialization in the project is a deterministic "
            "function of this cache; it is the input the tombstoned "
            "initializations name as their reconstruction recipe",
        never_delete="living recovery path: the reconstruction recipe of four "
                     "tombstoned checkpoints reads it",
        reconstruction="a full teacher statistics pass over the pinned corpus",
        reconstruction_cost="paid GPU (teacher inference)", disposition="keep"),
    "shared/validation/dryrun/canonical_control": dict(
        experiment="AutoInitializer dry run", role="toy control materialization",
        retention="duplicate", status="superseded",
        why="a 32-wide 6-layer toy model built by a $0 CPU dry run; its identity "
            "is recorded in artifacts/shared/validation/dryrun/search/states.jsonl and in "
            "logs/shared/validations/dryrun/autoinit_dryrun_fresh.json",
        never_delete=None,
        reconstruction="PYTHONPATH=src python scripts/shared/validation/dry_run_search.py "
                       "--out artifacts/shared/validation/dryrun",
        reconstruction_cost="$0 (CPU, minutes)", disposition="delete"),
    "shared/validation/dryrun/search/states": dict(
        experiment="AutoInitializer dry run", role="rejected/searched toy leaf",
        retention="duplicate", status="superseded",
        why="a materialized beam leaf of the $0 toy search. Its complete lineage — "
            "arch spec hash, artifact digest, config hash, parameter count, score "
            "and prune decision — is in search/states.jsonl and in "
            "logs/shared/validations/dryrun/autoinit_dryrun_fresh.json / _resume.json",
        never_delete=None,
        reconstruction="PYTHONPATH=src python scripts/shared/validation/dry_run_search.py "
                       "--out artifacts/shared/validation/dryrun",
        reconstruction_cost="$0 (CPU, minutes)", disposition="delete"),

    # ---- the out-of-tree store -----------------------------------------
    "aad-artifacts/wheelhouse_vllm_cp312": dict(
        experiment="infrastructure", role="vLLM wheelhouse build cache",
        retention="duplicate", status="superseded",
        why="196 wheels, every one hash-verified against the tracked manifest "
            "wheelhouse_vllm_sha256.json AND against the relay copy at "
            "transfer/wheelhouse_vllm_cp312 (123 by LFS oid, 73 downloaded and "
            "hashed). Pods fetch from the relay, never from this machine",
        never_delete=None,
        reconstruction="hf download AlphaAvatar/aadistill-artifacts "
                       "transfer/wheelhouse_vllm_cp312, or rebuild with "
                       "scripts/shared/pod/build_wheelhouse.py --from-pins "
                       "--requirements requirements-vllm.txt",
        reconstruction_cost="$0 (download)", disposition="delete"),
    "aad-artifacts/autoinit/preflight_ctl_r0860k": dict(
        experiment="Stage 3", role="permanent control (0.86M rung)",
        retention="control", status="active",
        why="one of the two permanent controls Stage 3 completed on; the frozen "
            "thresholds were materialized against them",
        never_delete="permanent control — named explicitly in the retention rule",
        reconstruction="a paid recovery run; the model is also on the relay at "
                       "permanent_controls/, the optimizer state is not",
        reconstruction_cost="paid GPU", disposition="keep"),
    "aad-artifacts/p2_ceheavy": dict(
        experiment="P2 / E4 / E5", role="CE-heavy 0.86M start checkpoint",
        retention="reproducibility_required", status="active",
        why="the initialization E4's 1.60M arms and E5's arm-C/arm-R recoveries "
            "start from; configs/stages/stage-3/{e4,e5}/*.json name it",
        never_delete="living recovery path: downstream experiment configs start "
                     "from it. Its relay copy at e5_start/ is hash-verified, which "
                     "makes it eligible under the stale-cache clause and the "
                     "never-delete clause overrides that",
        reconstruction="hf download AlphaAvatar/aadistill-artifacts e5_start/",
        reconstruction_cost="$0 (download)", disposition="keep"),
    "aad-artifacts/e7/": dict(
        experiment="E7", role="FineWeb-Edu KD arm or its matched control",
        retention="canonical", status="active",
        why="E7's four accepted arms. The relay holds no copy of these weights",
        never_delete="accepted experiment checkpoint, and the only copy anywhere",
        reconstruction="a paid recovery run of the E7 arm config",
        reconstruction_cost="paid GPU", disposition="keep"),
    "aad-artifacts/e6b/": dict(
        experiment="E6b", role="P2 CE-heavy 2.96M arm",
        retention="canonical", status="active",
        why="the evidence behind the accepted objective x scale interaction. The "
            "relay holds no copy of these weights",
        never_delete="accepted experiment checkpoint, and the only copy anywhere",
        reconstruction="a paid recovery run of the E6b arm config",
        reconstruction_cost="paid GPU", disposition="keep"),
    "aad-artifacts/e4/": dict(
        experiment="E4", role="P2 CE-heavy 1.60M arm",
        retention="canonical", status="active",
        why="the CE-heavy side of the accepted KD-vs-CE comparison. The relay "
            "holds no copy of these weights",
        never_delete="accepted experiment checkpoint, and the only copy anywhere",
        reconstruction="a paid recovery run of configs/stages/stage-3/e4/*.json",
        reconstruction_cost="paid GPU", disposition="keep"),
    "aad-artifacts/e2p1/": dict(
        experiment="E2 phase 1", role="0.86M diagnostic arm",
        retention="diagnostic", status="closed",
        why="E2 is a diagnostic whose conclusion is recorded in EXPERIMENTS.md 12 "
            "and does not depend on the weights; phases 2-3 were never authorized. "
            "Four step checkpoints are kept per arm where one is the endpoint",
        never_delete=None,
        reconstruction="a paid recovery run of the E2 phase-1 arm config",
        reconstruction_cost="paid GPU", disposition="review"),
    "aad-artifacts/autoinit/phase_a/fe9683e6a9c783bbc6fe276a78c851c6": dict(
        experiment="phase_a / phase_c1",
        role="C1's INCUMBENT arm (attention.weight_proxy_v0) — the arm C1 "
             "measured and BEAT; NOT the promoted treatment",
        retention="reproducibility_required", status="closed",
        why="Phase-A's leader, which C1 used as its incumbent arm. C1 returned "
            "GO at +0.013725 against a SESOI of 0.010, so what C1 PROMOTED is "
            "its treatment arm (see `scientific_artifacts.standing_incumbent_B`, "
            "digest 53e30566…), not this. Reproducing C1's comparison needs both "
            "arms, which is why this is retained; it is not the standing "
            "incumbent and no later round's control arm is these bytes. The "
            "2026-10-09 review caught this entry claiming otherwise.",
        never_delete=None,
        reconstruction="byte-exact replay from the committed Phase-A search record",
        reconstruction_cost="paid GPU", disposition="keep"),
    "aad-artifacts/autoinit/phase_a/": dict(
        experiment="phase_a", role="retained Phase-A search leaf",
        retention="reproducibility_required", status="closed",
        why="the Phase-A search's retained leaves; their lineage, probe "
            "results and selection evidence are committed, and the leaves "
            "back every later incumbent comparison",
        never_delete=None,
        reconstruction="byte-exact replay from the committed search record",
        reconstruction_cost="paid GPU", disposition="keep"),
    "aad-artifacts/phase_d1/d1_search_20261006_210210/products": dict(
        experiment="phase_d1", role="D1 behavioural finalist or retained search leaf",
        retention="diagnostic", status="closed",
        why="the completed D1 search's retained products: finalists q1 and q3 "
            "of the frozen quality-order top-4, plus the search's own "
            "lineage-retained leaves; identities bound by "
            "logs/stages/stage-1/phase_d1/decisions/post_search_finalist_retention.json. "
            + D_SERIES_CLOSED + ". Not the forward baseline's reference "
            "(that is q2). Retirement-eligible under AGENTS.md 2.5",
        never_delete=None,
        reconstruction="byte-exact replay from the committed search record "
                       "(proved twice by the finalist-rematerialization campaign)",
        reconstruction_cost="paid GPU (~$0.5-1 per finalist)", disposition="retire"),
    "aad-artifacts/phase_d1/d1_search_20261006_210210/oob_products": dict(
        experiment="phase_d1", role="out-of-band duplicate of the D1 search products",
        retention="duplicate", status="active",
        why="a second transport copy of the same product set; the canonical "
            "copy is products/ one level up, hash-verified. " + D_SERIES_CLOSED,
        never_delete=None, reconstruction="byte-identical to products/",
        reconstruction_cost="$0 (copy)", disposition="retire"),
    #: q2 BEFORE its directory: `classify` takes the first match, and q2 is the
    #: one product in that directory with a live consumer.
    "aad-artifacts/phase_d1/d1_replay_002/products/afd50c9ff0e3d20542bb5473ea745b55": dict(
        experiment="phase_d1",
        role="the forward baseline's HISTORICAL reference initialization: "
             "D1 finalist q2, materialized under the all_v1 execution profile",
        retention="canonical", status="active",
        why="the maintainer selected D1 + scored_v1 as the official forward "
            "baseline (2026-10-17); configs/shared/baselines/"
            "initialization_forward_baseline_v1.json names this checkpoint as "
            "the existing reference initialization of the method. Reproduced "
            "EXACTLY by the finalist-rematerialization campaign. Its digest is "
            "NOT the expected digest of a scored_v1 materialization",
        never_delete="the selected forward baseline's historical reference "
                     "initialization (its only local copy)",
        reconstruction="byte-exact replay from the committed search record "
                       "(scripts/stages/stage-1/phase_d1/autoinit_d1_replay_driver.py)",
        reconstruction_cost="paid GPU (~$0.5-1)", disposition="keep"),
    "aad-artifacts/phase_d1/d1_replay_002/products": dict(
        experiment="phase_d1", role="D1 behavioural finalist (rematerialized)",
        retention="diagnostic", status="closed",
        why="finalist q4 of the frozen quality-order top-4, which the search "
            "did not retain; reproduced EXACTLY by the "
            "finalist-rematerialization campaign. Identities are bound by "
            "logs/stages/stage-1/phase_d1/decisions/post_search_finalist_retention.json. "
            + D_SERIES_CLOSED + ". Retirement-eligible under AGENTS.md 2.5",
        never_delete=None,
        reconstruction="byte-exact replay from the committed search record",
        reconstruction_cost="paid GPU (~$0.5-1 per finalist)", disposition="retire"),
    "aad-artifacts/phase_d1/d1_behavioural_20261011_135910": dict(
        experiment="phase_d1", role="D1 screening rung evidence store (no weights)",
        retention="reproducibility_required", status="active",
        why="the per-sample rows and raw generations of the ten D1 screening "
            "probes. The D-series shared evaluation protocol imports B's and "
            "q2's units from here (logs/stages/stage-1/families/d_series/plans/"
            "d_series_shared_eval_v1.json); its audit re-hashes them and "
            "re-scores the generations",
        never_delete="the only copy of the generations the shared protocol "
                     "pairs D2/D3 candidates with; the trained checkpoints are "
                     "retired, so nothing can regenerate them",
        reconstruction=None,
        reconstruction_cost="not reconstructible: retraining is a new draw",
        disposition="keep"),
    "aad-artifacts/phase_d1/d1_behavioural_20261012_064341": dict(
        experiment="phase_d1", role="D1 confirmation rung evidence store (no weights)",
        retention="reproducibility_required", status="active",
        why="the per-sample rows and raw generations of the six D1 "
            "confirmation probes, from which D1's verdict was computed and "
            "which the D-series shared evaluation protocol imports as B's and "
            "q2's confirmation units",
        never_delete="the only copy of the rows D2/D3 confirmations pair with; "
                     "the trained checkpoints are retired",
        reconstruction=None,
        reconstruction_cost="not reconstructible: retraining is a new draw",
        disposition="keep"),
    "aad-artifacts/phase_d2/d2_search_20261015_051722/products": dict(
        experiment="phase_d2", role="D2 v3 committed Top-4 initialization",
        retention="diagnostic", status="closed",
        why="the four initializations the D2 formal search committed "
            "(stage1_selection.json of d2_search_20261015_051722); every D2 "
            "behavioural probe trains FROM one of them. A second copy is on "
            "the relay under stage1/phase_d2/d2_search_20261015_051722/, "
            "round-trip verified "
            "(logs/stages/stage-1/phase_d2/runs/d2_search_20261015_051722/"
            "evidence/product_durability.json). D2 screening and c4's shared "
            "confirmation (NO_GO) are complete. " + D_SERIES_CLOSED
            + ". Retirement-eligible under AGENTS.md 2.5",
        never_delete=None,
        reconstruction="the relay copy (byte-exact, verified); otherwise a "
                       "replay of the search path under the D2 v3 objective",
        reconstruction_cost="$0 from the relay", disposition="retire"),
    "aad-artifacts/phase_d3/d3_structural_20261017_083554/products": dict(
        experiment="phase_d3",
        role="D3 initial checkpoint: q2's fixed path with teacher-referenced "
             "DEPTH",
        retention="diagnostic", status="closed",
        why="the product of d3_structural_20261017_083554 (STRUCTURAL_CHANGE, "
            "admitted, re-derived off-pod); the three-probe rung "
            "(d3_probes_20261017_110022, INCONCLUSIVE vs q2 and B) trained FROM "
            "it and is complete. The registration's carry-forward to a "
            "capability-aligned evaluation is NOT an authorized consumer: none "
            "is designed or authorized, and the adopted baseline keeps DEPTH's "
            "parent reference. " + D_SERIES_CLOSED + ". Retirement-eligible "
            "under AGENTS.md 2.5. A second copy is on the relay under "
            "stage1/phase_d3/d3_structural_20261017_083554/, round-trip "
            "verified (logs/stages/stage-1/phase_d3/runs/"
            "d3_structural_20261017_083554/evidence/product_durability.json)",
        never_delete=None,
        reconstruction="the relay copy (byte-exact, verified); otherwise the "
                       "registered fixed path, whose step 0 reproduced q2's "
                       "pinned digest",
        reconstruction_cost="$0 from the relay; otherwise one structural "
                            "session (about $0.56)",
        disposition="retire"),
    "aad-artifacts/phase_d2/d2_search_20261015_051722/store": dict(
        experiment="phase_d2", role="D2 search evidence store (no weights)",
        retention="reproducibility_required", status="active",
        why="the session archive whose states.jsonl (118 MB, sha256 1a91541d...) "
            "carries every state's selection, FFN kept-neuron and attention "
            "head masks and DEPTH candidate tables; the run's manifest pins "
            "it and the relay holds the archive too",
        never_delete="the only full state journal of the D2 search",
        reconstruction=None,
        reconstruction_cost="not reconstructible without a new paid search",
        disposition="keep"),
    "stages/stage-1/families/d_series/batteries/d_series_behavioural_v1": dict(
        experiment="d_series", role="D-series behavioural battery family v1 (42 batteries)",
        retention="reproducibility_required", status="active",
        why="the realized battery family every D-series screening and "
            "confirmation consumes; its immutable identity is "
            "logs/shared/analyses/autoinit_d_series_family_manifest.json "
            "(family_content_id 1e3445f1...) and the per-battery digests are "
            "verified by scripts/stages/stage-1/families/d_series/verify_batteries.py",
        never_delete="the family manifest pins these exact bytes",
        reconstruction="scripts/stages/stage-1/families/d_series/build_batteries.py "
                       "over the frozen pools, then verify_batteries.py",
        reconstruction_cost="$0 (CPU)", disposition="keep"),
    #: the maintainer's retention decisions of 2027-01-01 (MOI round 2 CLOSED -- INCONCLUSIVE;
    #: logs/stages/stage-1/multi_operator_initialization/budget/decisions.md); each record under its experiment's
    #: storage/ is the owner of the place and the hashes (finals_<arm>.json / init_<arm>.json)
    "aad-artifacts/stage1_module_output_supervision/mos_q24-s20260726/final": dict(
        experiment="MOS", role="Q24 + MOS final (~2.029B, fp32; lambda 3.8; A-MIX-6cat-sr, step 9701)",
        retention="behavioral_anchor", status="active",
        why="the current best baseline (maintainer 2027-01-01: kept long term; 294 / 243 of 570)",
        never_delete="the only copy; the current baseline every later structure is read against",
        reconstruction="retrain: mos_train from FAA's untrained Q24 init (new weights, not these bytes)",
        reconstruction_cost="one L40S, about 20 h", disposition="keep"),
    "aad-artifacts/stage1_ffn_attention_allocation/faa_ffn3200_q24/init/": dict(
        experiment="FAA", role="FAA's untrained Q24 init (bf16; 24 query heads, FFN 3,200, 36 blocks)",
        retention="reproducibility_required", status="active",
        why="the common start of later structure studies (maintainer 2027-01-01): MOS and MOI round 2 start from it",
        never_delete="the only copy of these bytes; the start the kept finals were trained or sliced from",
        reconstruction="rebuild: faa_build from the teacher and the frozen selection (byte identity not verified)",
        reconstruction_cost="one L40S build session, about $0.6", disposition="keep"),
    "aad-artifacts/stage1_ffn_attention_allocation/faa_ffn3200_q24-s20260726/final": dict(
        experiment="FAA", role="FAA's Q24 final after CE + KD recovery (fp32, step 9701)",
        retention="control", status="active",
        why="the existing recovery recipe's control (CE + KD without MOS; maintainer 2027-01-01: kept)",
        never_delete="the only copy; MOS's registered comparison was measured against it",
        reconstruction="retrain: faa_train from the Q24 init (new weights)",
        reconstruction_cost="one L40S, about 18 h", disposition="keep"),
    "aad-artifacts/stage1_multi_operator_initialization_r2/moi_r2_": dict(
        experiment="MOI round 2", role="a ~1.66B candidate's final (W24 / W16 / D24; fp32, step 9701)",
        retention="canonical", status="active",
        why="a measured endpoint of MOI round 2 (CLOSED -- INCONCLUSIVE 2027-01-01; W24 the ~1.66B exploratory first "
            "choice); maintainer 2027-01-01: kept with its init (on the relay)",
        never_delete="the only copy of the final; the endpoint both modes' evaluations measured",
        reconstruction="retrain: moi_r2_train from the candidate's init (new weights, not these bytes)",
        reconstruction_cost="one L40S, about 16-18 h ($20-22)", disposition="keep"),
    "aad-artifacts/e5/": dict(
        experiment="E5", role="per-attempt side artifacts",
        retention="diagnostic", status="closed",
        why="side bundles collected from five E5 attempts, four of which failed on "
            "infrastructure. No weights: evaluation output, configs and logs",
        never_delete=None, reconstruction=None, reconstruction_cost=None,
        disposition="review"),
}

PROTECTED = {"canonical", "control", "behavioral_anchor", "reproducibility_required"}

#: Bulk non-weight artifacts that are byte-identical to a copy that survives.
#: Weights are the subject of this registry; these are inventoried alongside
#: because they occupy the same local storage and need the same discipline.
BULK_DUPLICATE_NOTES = {
    "artifacts/audit/ladder_uniform_rebuild": (
        "the rebuilt ladder from scripts/stages/stage-3/e1/audit_e1_mixture_rebuild.py. Its "
        "blocks.npz and audit.jsonl are byte-identical to the historical pack it "
        "was compared against; the audit's value is the recorded match "
        "(artifacts/audit/e1_mixture_rebuild.json, logs/stages/stage-3/history/EXPERIMENTS.md), not the "
        "second copy of the bytes"),
    "artifacts/stages/stage-3/ladder_uniform": (
        "the trainer-side name of the frozen training pack. Byte-identical to "
        "artifacts/shared/instruments/ladder_uniform_probe, which the test suite reads, and "
        "refetched from the relay at stage3_recovery_corpus_v2/ladder_uniform by "
        "every pod setup script against the pinned hash 6f324cb0…"),
    "artifacts/_audit_nested_bak": (
        "residue of the 2026-08-15 pod-simulator nesting defect: two copies of "
        "artifacts/audit/autoinit_preflight/frozen_asset_verification.json saved "
        "while the real audit tree was being recovered. The verifier regenerates "
        "that file on every run. NOTE: the simulator quarantines a recreated "
        "artifacts/audit on every sweep by design — never deleting is what fixed "
        "the 2026-08-15 data-loss scare — so this residue REGENERATES. Retiring "
        "it is recurring housekeeping, not a one-time repair"),
}


def sha256_file(p: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def classify(rel: str) -> dict:
    for suffix, meta in CLASSIFY.items():
        if rel.endswith(suffix) or suffix in rel:
            return meta
    return dict(experiment="unknown", role="unclassified", retention="diagnostic",
                status="unreviewed",
                why="not matched by the classification table — review before any "
                    "deletion",
                never_delete="unclassified", reconstruction=None,
                reconstruction_cost=None, disposition="review")


D1_RETENTION_DECISION = ("logs/stages/stage-1/phase_d1/decisions/"
                         "post_search_finalist_retention.json")


def d1_finalist_identities() -> dict[str, dict]:
    """state_id -> the finalist identity the retention decision froze.

    DERIVED from the decision record, never retyped: the registry carries the
    identity so a reader standing here can find q1-q4 without knowing D1's log
    layout, and `--hash` cross-checks the stored single-shard sha256 against
    the bytes on disk. The decision record stays the owner of the figures.
    """
    p = REPO_ROOT / D1_RETENTION_DECISION
    if not p.is_file():
        return {}
    out = {}
    for m in json.loads(p.read_text())["the_frozen_behavioural_finalists"]["members"]:
        out[m["state_id"]] = {
            "artifact_id": f"d1_finalist_q{m['finalist']}",
            "finalist": m["finalist"],
            "state_id": m["state_id"],
            "operator_path": m["path"],
            "artifact_digest": m["artifact_digest"],
            "weights_digest": m["weights_digest"],
            "single_shard_sha256": m["single_shard_sha256"],
            "arch_signature": m["arch_signature"],
            "identity_owner": D1_RETENTION_DECISION,
            "creating_run": ("d1_search_20261006_210210" if "SECURED" in m["availability"]
                             else "d1_replay_002 (rematerialized, exact)"),
            "consumers": ["phase_d1 screening (paused; "
                          "logs/stages/stage-1/phase_d1/current.json)"],
        }
    return out


#: What `identity_verified` on a physical entry MEANS, stated once so a reader
#: cannot over-read it. It compares the sha256 of the unit's PRIMARY WEIGHT
#: SHARD against the `single_shard_sha256` the owning scientific record
#: declares. It does NOT recompute `artifact_digest` (which folds config and
#: tokenizer identity) or `weights_digest` (a tensor-level digest): those are
#: carried from the owner as declarations, and recomputing them needs the
#: model loaded, not the file hashed.
IDENTITY_VERIFIED_MEANS = (
    "sha256(primary weight shard) == single_shard_sha256 declared by the "
    "owning scientific record. artifact_digest and weights_digest are CARRIED "
    "from that record, not recomputed here.")


TOMBSTONES_REL = "logs/maintenance/inventories/checkpoint_tombstones.json"


FORWARD_SELECTION_REL = "configs/shared/baselines/selection.json"


def forward_baseline_references() -> dict[str, dict]:
    """semantic state id -> the forward baseline's record of that artifact.

    DERIVED from the selected baseline record through the one resolver every
    forward consumer uses, so the registry protects exactly what the baseline
    names and states the execution profile it was materialized under. Raises
    if the selection does not resolve: a registry that silently dropped the
    baseline's protection would be the worse failure.
    """
    from shared.forward_baseline import selected

    b = selected(REPO_ROOT)
    return {a.semantic_state_id: {
        "baseline": b.qualified_id,
        "selection": FORWARD_SELECTION_REL,
        "record_sha256": b.record_sha256,
        "materialized_under": a.execution.as_trace() | {
            "prediction_rows": a.execution.prediction_rows},
        "numerical_execution_fingerprint": a.numerical_execution_fingerprint,
        "forward_profile_fingerprint": b.execution_fingerprint,
        "is_the_forward_profile_artifact": (
            a.numerical_execution_fingerprint == b.execution_fingerprint),
    } for a in b.reference_artifacts}


def _tombstones() -> dict[str, dict]:
    """Deleted-weight records, keyed by every digest they name.

    Reused rather than duplicated: a retired checkpoint's provenance already
    has an owner, and a second inventory of the same fact is a second thing
    that can disagree.
    """
    p = REPO_ROOT / TOMBSTONES_REL
    if not p.is_file():
        return {}
    out: dict[str, dict] = {}
    for row in json.loads(p.read_text()).get("tombstones", []):
        for key in ("weights_sha256", "config_sha256", "canonical_id"):
            if row.get(key):
                out[row[key]] = row
    return out


def scientific_artifacts(entries: list[dict]) -> dict:
    """One entry per LOGICAL artifact, derived from its scientific owner.

    **Owner first, copies second.** The identities come from the records that
    own them — D1's retention decision, C1's verdict and measured arm
    identities, the D-series family manifest — and the physical inventory is
    then matched against them by digest. The earlier version built the
    finalist rows by iterating `entries`, so a finalist with zero local
    copies vanished from the registry on the next regeneration: exactly the
    artifact whose identity most needs to survive, because nothing else on
    the machine still carries it.

    A zero-copy artifact therefore stays discoverable here with its digests,
    its creating run, its consumers, its owner, its retention state, its
    tombstone when one exists, and how it would be reconstructed.
    """
    out: dict[str, dict] = {}
    by_shard: dict[str, list[dict]] = {}
    for e in entries:
        if e.get("weights_sha256"):
            by_shard.setdefault(e["weights_sha256"], []).append(e)
    tombs = _tombstones()

    def attach(row: dict, shard: str, reconstruction: str) -> dict:
        """Physical copies and lifecycle state for one logical identity."""
        copies = sorted(e["path_local"] for e in by_shard.get(shard, []))
        row["local_copies"] = copies
        row["copies"] = len(copies)
        row["all_copies_identity_verified"] = bool(copies) and all(
            e.get("weights_sha256") == shard for e in by_shard.get(shard, []))
        tomb = tombs.get(shard)
        row["tombstone"] = (
            {"record": TOMBSTONES_REL,
             "canonical_id": tomb.get("canonical_id"),
             "deleted_utc": tomb.get("deleted_utc"),
             "reason": tomb.get("reason_physical_weights_deleted")}
            if tomb else None)
        if copies:
            row["lifecycle"] = "retained_local"
        elif tomb:
            row["lifecycle"] = "weights_retired_tombstoned"
        else:
            row["lifecycle"] = "no_local_copy"
        row["reconstruction"] = reconstruction
        row["_identity_survives_zero_copies"] = (
            "this entry is derived from its scientific owner, not from the "
            "physical inventory, so it remains here when the bytes do not")
        return row

    # --- the standing incumbent, from C1's verdict and MEASURED identities ---
    #: An import failure here is a WIRING bug and must not be recorded as a
    #: scientific one: only `IncumbentUndetermined` — C1's records not
    #: determining an incumbent — is a legitimate "undetermined".
    from stages.d_series.incumbent import (IncumbentUndetermined,
                                           standing_incumbent)
    try:
        b = standing_incumbent(REPO_ROOT)
    except IncumbentUndetermined as exc:
        out["standing_incumbent_B"] = {
            "artifact_id": "standing_incumbent_B",
            "undetermined": str(exc),
            "identity_owner": ("logs/stages/stage-1/phase_c1/runs/attempt18/"
                               "evidence/c1_arm_identities.json"),
            "_why_this_is_not_an_error": (
                "C1's own records do not determine an incumbent. That is a "
                "scientific state, reported rather than guessed."),
        }
    else:
        row = {
            "artifact_id": "standing_incumbent_B",
            "label": b["label"],
            "role": "the checkpoint every later round challenges (C1's "
                    "promoted TREATMENT arm)",
            "identity": {k: b[k] for k in
                         ("impl_id", "profile_id", "kind", "num_parameters",
                          "config_sha256", "artifact_digest", "weights_digest",
                          "single_shard_sha256", "arch_signature")},
            "state_id": None,
            "_state_id_is_null": (
                "C1's arms were built as FIXED PATHS; the promoted treatment "
                "has no search state id. A consumer keying its control on a "
                "state id is keying on something this arm does not have."),
            "identity_owner": b["measured_by"],
            "verdict_owner": b["verdict_from"],
            "derived_by": "stages.d_series.incumbent.standing_incumbent()",
            "selected_because": b["selected_because"],
            "retention": "reproducibility_required",
            "status": ("ARCHIVED scientific comparator: the historical "
                       "incumbent every C2/C3/D-series record names. Not the "
                       "forward baseline (configs/shared/baselines/)"),
            "consumers": ["phase_c2 / phase_c3 behavioural baselines (closed)",
                          "phase_d1 / phase_d2 / phase_d3 comparator arm B "
                          "(D-series closed 2026-10-17)"],
            "open_consumers": [],
        }
        out["standing_incumbent_B"] = attach(
            row, b["single_shard_sha256"],
            "RECONSTRUCTED on the pod from its frozen construction spec "
            "`stages.phase_c2.baseline.frozen_baseline_spec` — the same "
            "four-step fixed path C2's and C3's behavioural sessions rebuilt "
            "it from.")
        if row["copies"]:
            out["standing_incumbent_B"]["materialization"] = (
                "local bytes present; see local_copies")
        else:
            out["standing_incumbent_B"]["materialization"] = row["reconstruction"]

    # --- the four D1 finalists, from the retention decision ---
    retention_rel = ("logs/stages/stage-1/phase_d1/decisions/"
                     "post_search_finalist_retention.json")
    rp = REPO_ROOT / retention_rel
    forward = forward_baseline_references()
    if rp.is_file():
        block = json.loads(rp.read_text())["the_frozen_behavioural_finalists"]
        for m in block["members"]:
            key = f"d1_finalist_q{m['finalist']}"
            secured = "SECURED" in m["availability"]
            row = {
                "artifact_id": key,
                "role": f"D1 behavioural finalist q{m['finalist']} "
                        f"(quality position {m['quality_position']})",
                "identity": {
                    "state_id": m["state_id"],
                    "operator_path": m["path"],
                    "artifact_digest": m["artifact_digest"],
                    "weights_digest": m["weights_digest"],
                    "single_shard_sha256": m["single_shard_sha256"],
                    "arch_signature": m["arch_signature"],
                },
                "identity_owner": retention_rel,
                "creating_run": ("d1_search_20261006_210210" if secured
                                 else "d1_replay_002 (rematerialized, exact)"),
                "availability_at_decision": m["availability"],
                "retention": "diagnostic",
                "consumers": ["phase_d1 screening and confirmation: COMPLETE "
                              "(D-series closed 2026-10-17)"],
                "open_consumers": [],
            }
            ref = forward.get(m["state_id"])
            if ref is not None:
                row["retention"] = "canonical"
                row["role"] += (" -- the forward baseline's HISTORICAL "
                                "reference initialization")
                row["forward_baseline"] = ref
                row["open_consumers"] = [
                    f"forward baseline {ref['baseline']}: its historical "
                    "reference initialization"]
            out[key] = attach(
                row, m["single_shard_sha256"],
                "byte-exact replay from the committed search record; both "
                "unretained finalists were reproduced EXACTLY by the "
                "finalist-rematerialization campaign "
                "(logs/stages/stage-1/phase_d1/validations/"
                "finalist-rematerialization/v1/campaign.json)")
            out[key]["materialization"] = (
                "local bytes retained; replay is the fallback"
                if row["copies"] else out[key]["reconstruction"])

    # --- the D2 committed Top-4, from the search's selection record ---
    d2_run = "d2_search_20261015_051722"
    d2_sel_rel = (f"logs/stages/stage-1/phase_d2/runs/{d2_run}/evidence/"
                  "stage1_selection.json")
    d2_sel = REPO_ROOT / d2_sel_rel
    if d2_sel.is_file():
        durability_rel = (f"logs/stages/stage-1/phase_d2/runs/{d2_run}/"
                          "evidence/product_durability.json")
        durable = REPO_ROOT / durability_rel
        relay_ok = set()
        if durable.is_file():
            relay_ok = {r["state_id"] for r in json.loads(durable.read_text())[
                "relay_verification"]["restored_checkpoints"] if r.get("matched")}
        for i, m in enumerate(json.loads(d2_sel.read_text())["selected"], 1):
            key = f"d2_candidate_c{i}"
            row = {
                "artifact_id": key,
                "role": f"D2 v3 committed candidate c{i} (quality order {i})",
                "identity": {k: m[k] for k in (
                    "state_id", "path", "artifact_digest", "weights_digest",
                    "single_shard_sha256", "arch_signature")},
                "identity_owner": d2_sel_rel,
                "creating_run": d2_run,
                "relay_copy": (f"stage1/phase_d2/{d2_run}/products/"
                               f"{m['state_id']}/" if m["state_id"] in relay_ok
                               else None),
                "durability_record": durability_rel if durable.is_file() else None,
                "retention": "diagnostic",
                "consumers": [
                    "phase_d2 screening: COMPLETE "
                    "(d2_screening_20261015_203346); c4 advanced",
                    ("phase_d2 shared confirmation: COMPLETE, NO_GO "
                     "(d2_confirmation_20261016_105802)" if i == 4 else
                     "phase_d2 shared confirmation: not this candidate")],
                "open_consumers": [],
            }
            out[key] = attach(
                row, m["single_shard_sha256"],
                "restore the relay copy (round-trip verified); a replay of the "
                "search path is the fallback")
            out[key]["materialization"] = (
                "local bytes retained; the relay copy is the second source"
                if row["copies"] else out[key]["reconstruction"])

    # --- the D3 initial checkpoint, from the structural run's closeout ---
    d3_run = "d3_structural_20261017_083554"
    d3_rel = f"logs/stages/stage-1/phase_d3/runs/{d3_run}/closeout/outcome.json"
    d3_close = REPO_ROOT / d3_rel
    if d3_close.is_file():
        doc = json.loads(d3_close.read_text())
        product = doc.get("product") or {}
        ident = product.get("identities") or {}
        if ident:
            relay = product.get("relay") or {}
            row = {
                "artifact_id": "d3_initial_checkpoint",
                "role": ("D3 initial checkpoint: q2's fixed path with "
                         "teacher-referenced DEPTH (STRUCTURAL_CHANGE)"),
                "identity": {k: ident[k] for k in (
                    "artifact_digest", "weights_digest",
                    "single_shard_sha256", "arch_signature")},
                "identity_owner": d3_rel,
                "creating_run": d3_run,
                "relay_copy": (f"{relay['prefix']}/"
                               if product.get("relay_verified") else None),
                "durability_record": (f"logs/stages/stage-1/phase_d3/runs/"
                                      f"{d3_run}/evidence/"
                                      "product_durability.json"),
                "retention": "diagnostic",
                "consumers": ["phase_d3 three-probe rung: COMPLETE "
                              "(d3_probes_20261017_110022)"],
                "open_consumers": [],
                "_no_carried_forward_consumer": (
                    "the registration's carry-forward to a capability-aligned "
                    "evaluation is not an authorized consumer: none is designed "
                    "or authorized, and the adopted forward baseline keeps "
                    "DEPTH's parent reference (D-series closed 2026-10-17)"),
            }
            out["d3_initial_checkpoint"] = attach(
                row, ident["single_shard_sha256"],
                "restore the relay copy (round-trip verified); the registered "
                "fixed path is the fallback")
            out["d3_initial_checkpoint"]["materialization"] = (
                "local bytes retained; the relay copy is the second source"
                if row["copies"] else out["d3_initial_checkpoint"][
                    "reconstruction"])

    # --- the D-series battery family, from the canonical manifest ---
    fam_rel = ("logs/stages/stage-1/families/d_series/analyses/"
               "autoinit_d_series_family_manifest.json")
    fam_path = REPO_ROOT / fam_rel
    if fam_path.is_file():
        fam = json.loads(fam_path.read_text())
        bytes_dir = ("artifacts/stages/stage-1/families/d_series/batteries/"
                     "d_series_behavioural_v1")
        present = (REPO_ROOT / bytes_dir).is_dir()
        out["d_series_behavioural_v1"] = {
            "artifact_id": "d_series_behavioural_v1",
            "role": "the realized D-series behavioural battery family",
            "identity": {
                "family_id": fam["family_id"],
                "family_content_id": fam["family_content_id"],
                "allocation_rule_id": fam["allocation_rule_id"],
                "allocation_rule_version": fam.get("allocation_rule_version"),
                "roles": list(fam["role_order"]),
                "n_roles": len(fam["roles"]),
                "n_output_files": len(fam["output_files"]),
                "per_role_item_ids_sha256": {
                    r: fam["roles"][r]["item_ids_sha256"]
                    for r in fam["role_order"]},
            },
            "identity_owner": fam_rel,
            "_identity_owner_is_canonical": (
                "`family_content_id` binds the 42 realized item files by the "
                "sha256 of their actual bytes; the per-role `item_ids_sha256` "
                "is a readable secondary identity. This registry carries the "
                "identities and points at that manifest — it does not restate "
                "the per-file digests, which have one owner."),
            "verifier": ("scripts/stages/stage-1/families/d_series/"
                         "verify_batteries.py"),
            "local_copies": [bytes_dir] if present else [],
            "copies": 1 if present else 0,
            "lifecycle": "retained_local" if present else "no_local_copy",
            "tombstone": None,
            "retention": "reproducibility_required",
            "reconstruction": (
                "rebuildable at $0 on CPU by "
                "scripts/stages/stage-1/families/d_series/build_batteries.py "
                "over the frozen pools, then verify_batteries.py"),
            "materialization": (
                "rebuildable at $0 on CPU by "
                "scripts/stages/stage-1/families/d_series/build_batteries.py "
                "over the frozen pools, then verify_batteries.py"),
            "consumers": ["phase_d1 screening + confirmation (paused)",
                          "phase_d2 (complete)",
                          "phase_d3 three-probe rung (d1_confirmation; "
                          "complete)"],
            "_identity_survives_zero_copies": (
                "derived from the family manifest, not from the bytes"),
        }
    out.update(stage0_calibration_volume(attach))
    out.update(depth_baseline_anchors(attach))
    return out


DEPTH_BASELINE_REL = "configs/stages/stage-1/depth_initialization_baseline.json"


def depth_baseline_anchors(attach) -> dict[str, dict]:
    """The Stage 1 depth initialization baseline's three weight anchors -- R's untrained init and its two seeds'
    finals -- DERIVED from the baseline record through its own resolver, so the registry protects exactly what the
    baseline names, wherever the bytes are (two of the three are on the relay only). Raises if the record does not
    resolve: a registry that silently dropped the baseline's protection would be the worse failure."""
    from stages.depth_margin_selection import baseline as DB
    doc = DB.resolve(REPO_ROOT)
    ini = doc["initialization"]
    consumers = [f"the Stage 1 depth initialization baseline ({DEPTH_BASELINE_REL}, {doc['baseline_id']})"]
    out: dict[str, dict] = {}
    #: each anchor's relay copy only while it is kept there NOW (a verified relocation moves the place, never the
    #: protection: the local copies are found by sha256 and protected through this row)
    il = DB.init_location(REPO_ROOT)
    rows = [("stage1_depth_baseline_init", ini["model_safetensors_sha256"],
             f"{il['prefix']}/init/model.safetensors" if il["kept_on"] == "relay" else None,
             "R's untrained 36 -> 16 init (bf16): reused directly by same-teacher 36 -> 16 depth experiments",
             "rebuild from the root teacher's kept blocks (the init record's checkpoint.kept); byte identity not "
             "verified")]
    for seed in doc["post_training_comparators"]["seeds"]:
        c = DB.comparator(seed, REPO_ROOT)
        loc = c.get("location") or {}
        rows.append((f"stage1_depth_baseline_s{seed}_final", c["final_sha256"],
                     f"{loc['prefix']}/model.safetensors" if c["kept_on"] == "relay" and loc.get("prefix") else None,
                     f"R's seed-{seed} trained final (fp32): the seed-matched comparator at {seed}",
                     f"retrain {c['training_plan']['path']} (new weights, not these bytes)"))
    rows += protected_model_rows()
    other = {"stage1_v3_mse_r": (["V3-MSE-R-FL and V3-MSE-U-FL's direct control (maintainer brief 2026-12-15)"],
                                 "a protected model (maintainer brief 2026-12-15, section 3)"),
             #: 2026-12-23 (maintainer decision, logs/maintenance/decisions.md): the U-FL baseline's init is kept;
             #: U-FL's and U-FL-Next's records name it; its place is the dev box since its verified relocation
             "stage1_fl_init": (["the U-FL baseline (the fixed structural reference, maintainer 2026-12-22): U-FL's "
                                 "recurrent init record (logs/stages/stage-1/depth_recurrence/inits/UFL), and "
                                 "U-FL-Next's, which names the same object"],
                                "the U-FL baseline's initialization (the maintainer's keep of 2026-12-23)")}
    for key, sha, relay_copy, role, recon in rows:
        cons, why = next(((c, w) for k, (c, w) in other.items() if key.startswith(k)),
                         (consumers, "the baseline's anchor (maintainer decision 2026-12-08)"))
        row = {"artifact_id": key, "role": role,
               "identity": {"model_safetensors_sha256": sha},
               "identity_owner": DEPTH_BASELINE_REL, "relay_copy": relay_copy,
               "retention": "canonical", "protected": True,
               "consumers": cons, "open_consumers": cons, "_kept_for": why}
        owners = {k: r for k, r, *_ in PROTECTED_MODELS} | {k: r for k, r, *_ in FL_INITS}
        row["identity_owner"] = owners.get(key, DEPTH_BASELINE_REL)
        row = attach(row, sha, recon)
        #: how a consumer gets these bytes NOW: staged from the relay copy, or the dev-box copy re-uploaded first
        row["materialization"] = (
            f"the relay copy {relay_copy}: staged to a pod as a relay input, verified by sha256" if relay_copy else
            "the dev-box copy (local_copies; placed by a verified relocation, its retention record): re-uploaded to "
            "the relay and verified by a fresh download before a pod needs it" if row["local_copies"] else
            "no copy found: see lifecycle and tombstone")
        out[key] = row
    return out


#: models the maintainer named protected by decision (2026-12-15 brief, section 3), with the retention record that
#: says where each is kept now: (artifact id, retention record, product, weights file, role, reconstruction)
#: 2026-12-23 (maintainer decision, logs/maintenance/decisions.md): the depth-selection exploration ended; V3-MSE-R's
#: seed-20260726 final (8eef0301...) is no longer protected -- retired with its tombstone
#: (devbox_20261223_v3_mse_r_s20260726_final; logs/maintenance/storage/depth_retirement_20261223.json)
PROTECTED_MODELS: tuple = ()
#: the kept inits of the depth research: U-FL-16's untrained init, the U-FL baseline's (the maintainer's keep of
#: 2026-12-23; U-FL-Next's records name the same LFS object). R-FL's init (e5f9947a...) was retired the same day
#: (tombstone relay_20261223_rfl_init)
#: (artifact id, its init record, role, the retention record a verified relocation writes, its product)
FL_INITS = (("stage1_fl_init_depth_uniform_fl", "logs/stages/stage-1/depth_margin_selection/inits/"
             "depth_uniform_fl/init_record.json", "U-FL-16's untrained init (bf16): the U-FL baseline's initialization",
             "logs/stages/stage-1/depth_margin_selection/storage/init_depth_uniform_fl.json", "depth_uniform_fl/init"),)


def protected_model_rows() -> list[tuple]:
    """(id, sha256, relay copy NOW or None, role, reconstruction) for the decision-protected models and the current
    inits, each from the record that owns its place."""
    out = []
    for key, rec, product, weights, role, recon in PROTECTED_MODELS:
        p = REPO_ROOT / rec
        if not p.is_file():
            continue
        prod = json.loads(p.read_text())["products"][product]
        sha = prod["files_sha256"][weights]
        relay = f"{prod['prefix']}/{weights}" if prod.get("kept_on") == "relay" else None
        out.append((key, sha, relay, role, recon))
    for key, rec, role, retention, product in FL_INITS:
        p = REPO_ROOT / rec
        if not p.is_file():
            continue
        r = json.loads(p.read_text())
        ri = r["relay"]["init"]
        relay = f"{ri['prefix']}/init/model.safetensors"
        rp = REPO_ROOT / retention
        if rp.is_file():                            #: a verified relocation owns its place now
            prod = json.loads(rp.read_text())["products"].get(product) or {}
            if prod.get("kept_on") == "dev_box" and ((prod.get("relocated") or {}).get("relay_copy") or {}) \
                    .get("retired") is True:
                relay = None
        out.append((key, r["checkpoint"]["files_sha256"]["model.safetensors"], relay,
                    role, "rebuild from the root teacher's kept blocks (inits.build; byte identity not verified)"))
    return out


STAGE0_CALVOL_RUNS = "logs/stages/stage-0/calibration_volume/runs"


def stage0_calibration_volume(attach) -> dict[str, dict]:
    """The Stage-0 volume study's initialization candidates and its recovered
    students, from the records that own them.

    Candidates: each dose's distinct Top-4, from the finalists manifests that
    pinned them on the relay. They are the initialization assets a later stage
    may start from, so they are PROTECTED here. Students: one row per distinct
    recovered model (`recovery_products.json`); their weights were retired with
    the study's network volumes and the tombstone inventory names them.
    """
    runs = REPO_ROOT / STAGE0_CALVOL_RUNS
    if not runs.is_dir():
        return {}
    out: dict[str, dict] = {}
    for man in sorted(runs.glob("*/evidence/*/finalists/finalists_manifest.json")):
        doc = json.loads(man.read_text())
        relay = {(f["treatment"], f["state_id"]): f["path"]
                 for f in doc["files"] if f["name"] == "model.safetensors"}
        for dose, cands in doc["candidates"].items():
            for c in cands:
                key = f"stage0_calvol_{dose}_top{c['rank']}_{c['state_id'][:8]}"
                row = {
                    "artifact_id": key,
                    "role": (f"Stage-0 volume study, dose {dose}: rank {c['rank']} of "
                             "the distinct Top-4 of its D1 full search "
                             "(initialization candidate)"),
                    "identity": {k: c[k] for k in (
                        "state_id", "path", "checkpoint_sha256", "artifact_digest",
                        "weights_digest", "num_parameters")},
                    "identity_owner": man.relative_to(REPO_ROOT).as_posix(),
                    "creating_run": man.parts[-5],
                    "relay_copy": relay.get((dose, c["state_id"])),
                    "retention": "reproducibility_required",
                    "protected": True,
                    "consumers": ["Stage-0 Top-4 recovery extension (complete)"],
                    "open_consumers": [],
                    "_kept_for": ("the initialization candidates a later stage may "
                                  "start from; no later consumer is authorized yet"),
                }
                out[key] = attach(row, c["checkpoint_sha256"],
                                  "restore the relay copy (sha256-pinned)")
    tombs = json.loads((REPO_ROOT / TOMBSTONES_REL).read_text())["tombstones"]
    retired = {sha: t["canonical_id"] for t in tombs
               for sha in (t.get("member_sha256") or {}).values()}
    seen = set()
    for rec in sorted(runs.glob("*/evidence/**/recovery_products.json")):
        doc = json.loads(rec.read_text())
        sha = doc.get("model_sha256")
        if not sha or sha in seen:
            continue
        seen.add(sha)
        #: The A100 dose records name their candidate `top1_state` and keep the
        #: seed in the recovery config beside them; the probe records state both.
        state = doc.get("state_id") or doc["top1_state"]
        seed = doc.get("seed")
        if seed is None:
            seed = json.loads((rec.parent / "recovery_config.json").read_text())["seed"]
        doc = {**doc, "state_id": state, "seed": seed}
        key = f"stage0_calvol_student_{state[:8]}_s{seed}"
        out[key] = {
            "artifact_id": key,
            "role": (f"Stage-0 volume study: the recovered student of candidate "
                     f"{doc['state_id']} at seed {doc['seed']}"),
            "identity": {"model_sha256": sha, "config_sha256": doc.get("config_sha256"),
                         "state_id": doc["state_id"], "seed": doc["seed"]},
            "identity_owner": rec.relative_to(REPO_ROOT).as_posix(),
            "creating_run": rec.relative_to(runs).parts[0],
            "retention": "diagnostic",
            "local_copies": [],
            "copies": 0,
            "lifecycle": ("weights_retired_tombstoned" if sha in retired
                          else "no_local_copy"),
            "tombstone": ({"record": TOMBSTONES_REL, "canonical_id": retired[sha]}
                          if sha in retired else None),
            "reconstruction": ("not bit-for-bit: re-run the frozen recovery recipe "
                               "on the candidate at the seed"),
            "consumers": ["design/formal_analysis.json or design/extension_analysis.json "
                          "(complete; measured on all of eval-set-1)"],
        }
    return out


def load_corpus() -> dict[str, str]:
    corpus = {}
    for r in ("logs", "configs", "tests", "scripts", "src", "docs", "README.md"):
        base = REPO_ROOT / r
        files = [base] if base.is_file() else [
            f for f in base.rglob("*") if f.is_file()
            and "__pycache__" not in f.parts
            and f.suffix in (".md", ".json", ".py", ".txt", ".sh")]
        for f in files:
            try:
                corpus[str(f.relative_to(REPO_ROOT))] = f.read_text(errors="ignore")
            except Exception:
                continue
    return corpus


#: A name that identifies one unit in a record: a content id (12+ hex characters, as every final, init and mapping
#: directory carries) or a run stamp (an 8-digit date, as `<arm>-s20260726` or `a_search_20261101_153803`).
_IDENTIFYING = re.compile(r"[0-9a-f]{12,}|[0-9]{8}")


def identifying_name(rel: str, name: str) -> str | None:
    """The most specific name a record would cite this unit by: its own name if it identifies it, else its nearest
    ancestor directory that does, else None (then only its path is matched).

    A generic name ("init", "top1", "store", "tensors.safetensors") is in hundreds of unrelated files, and matching it
    listed README.md and the shared baselines as referencing each of SOB1's three initializations."""
    for part in (name, *reversed(Path(rel).parts[:-1])):
        if _IDENTIFYING.search(part):
            return part
    return None


def referenced_by(corpus: dict[str, str], rel: str, name: str) -> list[str]:
    token = identifying_name(rel, name)
    hits = [k for k, text in corpus.items() if rel in text or (token is not None and token in text)]
    return sorted(set(hits))[:12]


def discover_units() -> list[tuple[str, str, Path, list[Path]]]:
    """(store, kind, unit path, weight files). A checkpoint unit is a directory
    with a config beside its weights; anything else weight-shaped stands alone —
    which is how a bare trainer_state.pt gets counted rather than hidden inside
    the checkpoint it sits next to."""
    units, claimed = [], set()
    for root, store in LOCAL_ROOTS:
        if not root.is_dir():
            continue
        weights = sorted(p for p in root.rglob("*")
                         if p.is_file() and p.suffix in WEIGHT_SUFFIXES)
        for w in weights:
            if w in claimed:
                continue
            d = w.parent
            if (d / "config.json").is_file():
                group = sorted(x for x in d.iterdir()
                               if x.is_file() and x.suffix in WEIGHT_SUFFIXES)
                claimed.update(group)
                units.append((store, "checkpoint", d, group))
            else:
                claimed.add(w)
                units.append((store, "tensor_file", w, [w]))
    return units


def rel_to_repo(p: Path) -> str:
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def declared_trees(matched: set[str]) -> list[tuple[str, str, Path, list[Path]]]:
    """Trees named in CLASSIFY that hold no weight file — the vLLM wheelhouse is
    3.6 GiB of local storage under the same retention rules, and a registry that
    only sees `.safetensors` would report it as absent rather than as kept."""
    out = []
    for suffix in CLASSIFY:
        for root, store in LOCAL_ROOTS:
            cand = root.parent / suffix if suffix.startswith("aad-artifacts/") \
                else root / suffix
            if not cand.is_dir() or rel_to_repo(cand) in matched:
                continue
            if any(p.suffix in WEIGHT_SUFFIXES for p in cand.rglob("*")
                   if p.is_file()):
                continue
            out.append((store, "artifact_tree", cand, []))
    return out


def relay_listing(use_network: bool, previous: dict | None) -> dict:
    if not use_network:
        if previous and previous.get("relay", {}).get("files"):
            r = dict(previous["relay"])
            r["source"] = "carried forward from the previous registry (--relay not given)"
            return r
        return {"repo": RELAY_REPO, "queried": False, "files": [],
                "source": "not queried; rerun with --relay"}
    from huggingface_hub import HfApi                      # noqa: PLC0415
    info = HfApi().repo_info(RELAY_REPO, repo_type="model", files_metadata=True)
    files = []
    for f in info.siblings or []:
        lfs = f.lfs
        files.append({"path": f.rfilename,
                      "size_bytes": (lfs.size if lfs else f.size) or 0,
                      "sha256": lfs.sha256 if lfs else None})
    by_prefix = collections.Counter()
    bytes_prefix = collections.Counter()
    for f in files:
        k = f["path"].split("/")[0]
        by_prefix[k] += 1
        bytes_prefix[k] += f["size_bytes"]
    return {"repo": RELAY_REPO, "queried": True,
            "queried_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_files": len(files),
            "total_bytes": sum(f["size_bytes"] for f in files),
            "by_prefix": {k: {"files": by_prefix[k], "bytes": bytes_prefix[k]}
                          for k in sorted(bytes_prefix, key=bytes_prefix.get,
                                          reverse=True)},
            "note": ("an LFS object's oid IS the sha256 of its content, so a local "
                     "copy can be verified against the relay without downloading it"),
            "files": files,
            "source": "huggingface_hub repo_info(files_metadata=True)"}


def mirror_verifications() -> dict[str, dict]:
    """What scripts/maintenance/consolidation/verify_relay_mirror.py has actually proved, keyed
    by local tree. A `verified_stale_cache` deletion cites this, so the registry
    reads the evidence rather than repeating a claim about it."""
    p = REPO_ROOT / "logs/shared/validations/relay-mirror/relay_mirror_verification.json"
    if not p.is_file():
        return {}
    out = {}
    for v in json.loads(p.read_text()).get("verifications", []):
        out[v["local_tree"].rstrip("/")] = {
            "verified": v["verified"],
            "relay_prefix": v["relay_prefix"],
            "n_files": v["n_local_files"],
            "by_lfs_oid": v["verified_by_lfs_oid"],
            "by_download": v["verified_by_download"],
            "generated_utc": v["generated_utc"],
            "evidence": "logs/shared/validations/relay-mirror/relay_mirror_verification.json",
        }
    return out


def repository_visible() -> dict:
    """Weight artifacts git actually tracks. AGENTS.md 2.5 says: none."""
    out = subprocess.run(["git", "ls-files"], cwd=REPO_ROOT, capture_output=True,
                         text=True, check=False).stdout.splitlines()
    tracked = [p for p in out if Path(p).suffix in WEIGHT_SUFFIXES or
               Path(p).suffix in (".npz", ".npy")]
    return {"rule": "AGENTS.md 2.5 — checkpoints, optimizer states, activation "
                    "caches and large datasets are never committed",
            "tracked_weight_artifacts": tracked,
            "violations": len(tracked)}


def bulk_duplicates() -> list[dict]:
    """Byte-identical non-weight artifacts under artifacts/, largest first."""
    art = REPO_ROOT / "artifacts"
    if not art.is_dir():
        return []
    by_size = collections.defaultdict(list)
    for p in art.rglob("*"):
        if p.is_file() and p.suffix not in WEIGHT_SUFFIXES and p.stat().st_size > 4096:
            by_size[p.stat().st_size].append(p)
    groups = collections.defaultdict(list)
    for size, ps in by_size.items():
        if len(ps) > 1:
            for p in ps:
                groups[(size, sha256_file(p))].append(str(p.relative_to(REPO_ROOT)))
    out = []
    for (size, digest), members in groups.items():
        if len(members) < 2:
            continue
        note = next((v for k, v in BULK_DUPLICATE_NOTES.items()
                     if any(m.startswith(k) for m in members)), None)
        out.append({"sha256": digest, "size_bytes": size,
                    "members": sorted(members),
                    "reclaimable_bytes": size * (len(members) - 1),
                    "note": note})
    return sorted(out, key=lambda g: -g["reclaimable_bytes"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="logs/maintenance/inventories/checkpoint_registry.json")
    ap.add_argument("--hash", action="store_true",
                    help="compute weight sha256 (slow; the registry is not "
                         "authoritative for deletion without it)")
    ap.add_argument("--relay", action="store_true",
                    help="query the artifact store; without it the previous "
                         "listing is carried forward")
    args = ap.parse_args()

    out_path = REPO_ROOT / args.out
    previous = json.loads(out_path.read_text()) if out_path.is_file() else None
    relay = relay_listing(args.relay, previous)
    relay_by_sha = {f["sha256"]: f["path"] for f in relay["files"] if f["sha256"]}
    relay_by_size = collections.defaultdict(list)
    for f in relay["files"]:
        relay_by_size[f["size_bytes"]].append(f["path"])

    corpus = load_corpus()
    mirrors = mirror_verifications()
    d1_ids = d1_finalist_identities()
    entries = []
    units = discover_units()
    units += declared_trees({rel_to_repo(u) for _, _, u, _ in units})
    for store, kind, unit, weights in units:
        rel = rel_to_repo(unit)
        meta = classify(rel)
        cfg = (unit / "config.json") if kind == "checkpoint" else None
        arch = {}
        if cfg and cfg.is_file():
            c = json.loads(cfg.read_text())
            arch = {k: c.get(k) for k in
                    ("num_hidden_layers", "hidden_size", "intermediate_size",
                     "num_attention_heads", "num_key_value_heads", "vocab_size")}
        name = unit.name if unit.name != "checkpoint" else unit.parent.name
        primary = weights[0] if weights else None
        wsha = sha256_file(primary) if (args.hash and primary) else None
        size = (primary.stat().st_size if kind == "tensor_file"
                else dir_size(unit))
        relay_path = relay_by_sha.get(wsha) if wsha else None
        relay_size_only = (None if (relay_path or not primary) else
                           next(iter(relay_by_size.get(primary.stat().st_size, [])),
                                None))
        entries.append({
            "canonical_name": name,
            "kind": kind,
            "store": store,
            "path_local": rel,
            "weight_files": [rel_to_repo(w) for w in weights],
            "experiment": meta["experiment"],
            "role": meta["role"],
            "retention": meta["retention"],
            "status": meta["status"],
            "retention_reason": meta["why"],
            "architecture": arch,
            "size_bytes": size,
            "size_human": f"{size / 2**30:.3f} GiB",
            "weights_sha256": wsha,
            "config_sha256": (hashlib.sha256(cfg.read_bytes()).hexdigest()
                              if cfg and cfg.is_file() else None),
            "referenced_by": referenced_by(corpus, rel, name),
            "relay_path": relay_path,
            "relay_verified": bool(relay_path),
            "relay_same_size_unverified": relay_size_only,
            "relay_mirror_verification": mirrors.get(str(unit)),
            "canonical_location": (
                "relay + local" if (relay_path or mirrors.get(str(unit), {}).get("verified"))
                else "local only (no second copy)"),
            "reconstructable": meta["reconstruction"] is not None,
            "reconstruction_recipe": meta["reconstruction"],
            "reconstruction_cost": meta["reconstruction_cost"],
            "never_delete_clause": meta["never_delete"],
            "protected": meta["retention"] in PROTECTED or bool(meta["never_delete"]),
            "disposition": meta["disposition"],
        })
        ident = d1_ids.get(unit.name)
        if ident:
            entries[-1]["scientific_identity"] = ident
            if wsha is not None:
                entries[-1]["identity_verified"] = (
                    wsha == ident["single_shard_sha256"])

    entries.sort(key=lambda e: -e["size_bytes"])
    total = sum(e["size_bytes"] for e in entries)
    proposed = collections.Counter(e["disposition"] for e in entries)
    bulk = bulk_duplicates()
    by_store = collections.defaultdict(lambda: {"units": 0, "bytes": 0})
    for e in entries:
        by_store[e["store"]]["units"] += 1
        by_store[e["store"]]["bytes"] += e["size_bytes"]
    proposed_bytes = collections.Counter()
    for e in entries:
        proposed_bytes[e["disposition"]] += e["size_bytes"]

    report = {
        "schema": "aadistill.checkpoint_registry/v2",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "hashed": bool(args.hash),
        "scope": ("every checkpoint and weight artifact in the three storage areas: "
                  "local artifacts/, the relay, and anything git tracks"),
        "deletion_rule": ("a checkpoint may be deleted only if it is not protected, "
                          "no never_delete clause applies, its scientific status is "
                          "recorded elsewhere, its hash is in this registry, and a "
                          "tombstone is written to logs/maintenance/inventories/checkpoint_tombstones.json"),
        "retention_classes": sorted({e["retention"] for e in entries}),
        "protected_classes": sorted(PROTECTED),
        "identity_verified_means": IDENTITY_VERIFIED_MEANS,
        #: LOGICAL artifacts: one entry per scientific identity, with its
        #: owner, its copies (possibly none) and its consumers. This is the
        #: part that survives a deletion; `checkpoints` below is the physical
        #: inventory and a logical artifact may map to 0, 1 or n of its rows.
        "scientific_artifacts": scientific_artifacts(entries),
        "local": {
            "n_units": len(entries),
            "n_weight_files": sum(len(e["weight_files"]) for e in entries),
            "total_bytes": total,
            "total_human": f"{total / 2**30:.3f} GiB",
            "artifacts_tree_bytes": dir_size(REPO_ROOT / "artifacts"),
            "external_store_tree_bytes": dir_size(Path("/home/ecs-user/aad-artifacts")),
            "by_store": {k: dict(v) for k, v in sorted(by_store.items())},
            "proposed_disposition": dict(sorted(proposed.items())),
            "proposed_disposition_bytes": dict(sorted(proposed_bytes.items())),
        },
        "relay": relay,
        "repository_visible": repository_visible(),
        "non_weight_artifact_duplicates": bulk,
        "checkpoints": entries,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"{len(entries)} weight units, {total / 2**30:.3f} GiB local; "
          f"artifacts/ tree {report['local']['artifacts_tree_bytes'] / 2**30:.3f} GiB")
    for e in entries[:12]:
        flag = "PROTECTED" if e["protected"] else e["disposition"].upper()
        print(f"  {flag:10s} {e['retention']:24s} {e['size_human']:>11s}  "
              f"{e['path_local']}")
    if len(entries) > 12:
        print(f"  … {len(entries) - 12} more (see the file)")
    print(f"  relay: {relay.get('n_files', len(relay['files']))} files, "
          f"{relay.get('total_bytes', 0) / 2**30:.2f} GiB")
    print(f"  git-tracked weight artifacts: "
          f"{report['repository_visible']['violations']}")
    print(f"  non-weight byte-identical groups: {len(bulk)}, reclaimable "
          f"{sum(g['reclaimable_bytes'] for g in bulk) / 2**20:.2f} MiB")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
