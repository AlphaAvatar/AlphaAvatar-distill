# P15. Protect secrets, licenses, and sensitive data

> Agent contract, section 1 (Development Principles). Indexed by [`AGENTS.md`](../../../AGENTS.md), which lists every clause cited by number.

Agents must never commit API keys, tokens, credentials, private datasets, user data, paid service credentials, or sensitive rollout traces.

Before adding a dataset, checkpoint, teacher output corpus, or external artifact, agents must check and record license constraints, redistribution rules, and privacy risks.

If a task may expose secrets, personal data, or restricted data, ask the user before proceeding.
