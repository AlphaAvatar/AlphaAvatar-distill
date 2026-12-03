# P6. Fixed budgets before comparisons

> Agent contract, section 1 (Development Principles). Indexed by [`AGENTS.md`](../../../AGENTS.md), which lists every clause cited by number.

A comparison is only meaningful when the budget is fixed before the run.

Always record:

- wall-clock budget;
- optimizer steps;
- tokens processed;
- teacher calls allowed;
- activation cache budget;
- GPU/CPU type and count;
- batch size;
- sequence length;
- evaluation suite;
- target metric.

Do not compare methods using different compute budgets unless cost is explicitly part of the metric.
