# P16. Maintain repository hygiene before generating artifacts

> Agent contract, section 1 (Development Principles). Indexed by [`AGENTS.md`](../../../AGENTS.md), which lists every clause cited by number.

Agents must protect the repository before creating code, environments, caches, logs, datasets, checkpoints, or experiment artifacts.

At bootstrap, `.gitignore` is an allowed safety file even if the repository otherwise starts with only `AGENTS.md` and `README.md`. Creating `.gitignore` does not count as pre-generating project structure.

Before running commands that may generate local files, the agent should ensure `.gitignore` covers common local and heavy artifacts, including Python environments, caches, build outputs, editor files, logs when appropriate, datasets, model checkpoints, optimizer states, activation caches, wandb or similar tracking directories, Hugging Face caches, downloaded model weights, temporary experiment outputs, secrets, and local environment files.

Do not commit generated artifacts unless they are intentionally small, reviewable, and useful for reproducibility, such as code, configs, manifests, small metadata, small plots, documentation, model card drafts, or reproducibility records.

If the agent introduces a new artifact location, cache directory, training output path, logging backend, dataset path, or model download path, it must also check whether `.gitignore` and artifact documentation need to be updated.

Repository hygiene is part of the definition of done: the final summary should mention whether new generated files were created, whether they are tracked or ignored, and whether any large or sensitive artifacts were avoided.
