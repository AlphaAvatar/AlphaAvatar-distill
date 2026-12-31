# moi_r2_train_20261231_130753: D24 (moi_r2_ffn3200_q24_u28) -- failed, retry

- **What ran:** ABORT at $0 at 13:12:59Z before any create: the live position refused W16's live, not-yet-posted pod (`mixed_governance.position`: 'pod zabp7rbfnu5lvw is not confirmed gone and not posted'); the position had no way to expect a concurrent session's pod. Fixed at $0: `study_engineering.live_position(expect_pods=...)` and `depth_merge.session.expected_pods` (the other ACTIVE sessions' pods of the concurrent kind, whose caps the kind's own gate holds); any other pod still refuses. The artifact is consumed; nothing billed.
- **Why:** the position read before the create treated another concurrent session's pod as unknown.
- **Fix:** Also affected by the module-name defect above had it launched (same session commit).
- **Retry:** yes -- a new attempt inside the candidate's cumulative cap (the science unchanged: the same init, plan, lambda and exclusion).
