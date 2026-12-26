# mos_diag_20261226_100626: stopped at the driver's preflight (before any measurement)

- **Pod:** `6ng48h108ju0kg`, one L40S, US-MO-1, $1.09/h; created 10:09:31Z, setup done 10:13:50Z (4.3 min), deleted
  10:16:25Z; the provider confirms it gone. **Cost:** $0.1271 (6.91 min; GPU $0.1255, Container Disk $0.0016).
- **What failed:** `driver.run` called `design.design_problems()`, which re-derives the whole design, including
  `pack_rows`: it read the A-MIX pack at its repository path
  (`/workspace/aad/artifacts/stages/stage-2/teacher_modes/packs_6cat/A-MIX-6cat-sr/blocks.npz`). A custom kind has no
  relay inputs; the driver fetches the pack into its work directory only after the preflight. `FileNotFoundError`
  8 s after `SETUP_DONE` (`store/out/module_output_supervision/error.json`).
- **Measurement:** none started (no batch statistics, record or engineering step). An ordinary engineering failure
  before measurement (AGENTS.md P12.1): repaired and retried inside the cumulative ceiling ($1.8291).
- **Cause (verified):** the CPU tests stubbed `design_problems` in the driver's world, so the one check that read a
  dev-box-only file never ran there.
- **Repair:** the driver no longer re-derives the design (setup checks the design's sha256, bound by the artifact,
  from the pod's checkout); after the load it checks that the FETCHED pack gives the registered batches and
  worst-case pair under the same rule (`design.registered_batches`, shared with the design's derivation). The test
  world now fails any read of the repository pack or any design re-derivation inside the driver; a regression shows a
  pack whose batches differ is refused.
- **Retry:** a new one-use artifact at what the ceiling leaves ($1.8291 − $0.1271 = $1.7020), its driver window cut to
  35 min so the all-in ($1.6856 at $1.11/h) fits; the driver keeps its own deadline and resumes by batch.
