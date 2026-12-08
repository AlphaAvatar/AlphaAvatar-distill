# dms_mix_select_20261208_204404 (v1.1-mix selection, attempt 2): the selection COMPLETE; the runner's terminal RUN_FAILED

## Session

- Launched 20:45Z after attempt 1's repair (7a1db417). Pod `lctib05v6d8pnq`, one NVIDIA L40S at $1.09/h in US-TX-4;
  setup 20:57:56-20:59:58Z; driver detached 21:00:04Z.
- Every gate passed (`evidence/records/gates.json`): base 178/178 tensors equal to the teacher at R's mapping, head
  tied; J(R) twice 0.09427410996121227, bit for bit; the standalone R init and depth_margin_selection's recorded J of
  R both at |dJ| = 0.0 (registered bound 5e-5); statistics 79 / 231,242 (208.6 s); 19 alignments (3,536.2 s).
- 10 segments decided 22:09:42-22:28:01Z; final saved, reloaded and scored (|dJ| = 0.0 against the last accepted
  candidate and against J(R) + the increments); init put on the relay, re-downloaded and re-hashed on the pod, handed
  off (22:29:51Z, `MARKER:SELECTION_COMPLETE`).
- Pod deleted 22:31:22Z; the provider confirms it gone; the account holds no other resource. 98.1 min, **$1.8162**
  all in ($1.7826 GPU, $0.0336 container disk). The authorization was $5.36.

## What the records say, and why they disagree

- `closeout/outcome.json`: INCOMPLETE, terminal RUN_FAILED, "products not secured (driver done: False)".
- `closeout/session_completion.json`: COMPLETE, nothing unfinished -- `mix_driver.completion_problems` re-derived on
  the secured evidence (every reading, both cross-execution gates, the init record COMPLETE): `{}`.

The session wrapper (`depth_merge.session`, the build command) appends `MARKER:RUN_FAILED` when the driver wrote
neither `ALL_DONE` nor `RUN_FAILED`. The mix driver ended with `SELECTION_COMPLETE` and exit 0 but never wrote
`ALL_DONE` (V1-mix's driver and DMS's own driver do), so the wrapper marked RUN_FAILED 3 s later and the runner
treated the products as unsecured. They were not: the runner's last poll (22:31:08Z, "secured 2 file(s) (37 held)")
pulled `selection_record.json` and `init_record.json` before the pod was deleted; all 37 files are on the dev box.

## Verified after the session (dev box, $0)

- `completion_problems` on the secured `out`: `{}`.
- The relay's `init/model.safetensors` LFS sha256 = 71a5930d... and `init/config.json` downloaded and re-hashed =
  58e415c0..., both the record's (16 layers, tied head, bf16).
- The statistics file's sha256 = the recorded `tensors_sha256`.

## Repair

`mix_driver.main` writes `ALL_DONE` on COMPLETE and `RUN_FAILED` otherwise (and on an exception);
`tests/test_mix.py::test_the_driver_writes_the_wrappers_terminal_marker`. No rerun: the result and the init are
complete and verified; a rerun would only re-buy the marker.
