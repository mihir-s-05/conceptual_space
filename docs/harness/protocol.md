# P1.5 • Isolated harness validation

This is a feasibility comparison. We want to know whether a standard coding
agent can use the evaluator reliably and whether it uses its extra freedom.
It cannot establish an effect on creativity or language modeling quality.

## Design

Run one independent ordinary research job per harness in each of the eight
[resource environments](../pressure/README.md). Match starting source,
recipe, task manifest, baseline costs, user objective, reasoning effort, model,
turn ceiling, evaluator version, seeds, submission requirements and official
check allowance. There are 16 assignments in total. Use isolated sessions,
no peer traffic, archive retrieval, conceptual-space lessons or training data.
Do not rerun a started assignment. Keep interruptions and failures in the table.

- Pi 1.10.0 uses its CLI system prompt, native editing, Bash and automatic
  compaction. Only four evaluator tools are exposed via the local research MCP
  server. Its private filesystem has CPU PyTorch and no credentials or external
  network interface. Local scratch work is allowed and logged separately.
- Mini-SWE-agent 2.4.6 uses the existing DefaultAgent, research tools, private
  drafts and Responses compaction. Both see the starting source inline.
- Both use GPT-6.1 Terra high via Responses with all-turn reasoning, a 128,000
  output-token ceiling per request, up to 50 generation turns, five shared
  official CPU draft checks and a 272,000 input-token guard. Record actual
  token usage. The host fixes model settings. Pi's own summary calls count
  against its bridge request ceiling. Mini's standalone compactions are logged
  separately. Review any compactions before comparing usage.
- Both must record a hypothesis before official checks. A changed file
  invalidates its passing result. An ablation is optional and shares the
  recipe. A valid over-target submission counts as a completed job.
- Run the tight parameter pair first to check the transport and archive. Include
  it in all totals. Require a checked submission from each before automatic
  fan-out. Stop on a transport failure. Start the remaining pairs in a fixed
  shuffled order with up to six simultaneous workers. Each official check uses
  a separate WSL Bubblewrap process with the same four-slot executor.

## Decision

The primary outcome is the share of assigned jobs yielding a retrievable
submission that matches its successful check. Audit harness errors separately.
Keep mini as the reference. Recommend a larger Pi comparison if at least seven
of eight Pi jobs succeed, Pi trails by at most one completion, all scores
reconcile, and Pi uses local execution for substantive diagnostics in at least
two different task types. A broken isolation or evidence check blocks adoption.
Flag a median output-token cost over twice mini's for review.

Report paired wins, ties and losses for meeting the resource target, counting
non-submissions as misses. Include main and ablation checks, revisions, tool
use, request counts, measured token usage, compactions and wall time. Review
what agents actually tried before crediting a diagnostic or a mechanism.
A shell command alone does not establish an investigation. Runner contention
affects elapsed time. This compares two practical workflows with different
tool access and prompts. It does not isolate an effect of the orchestration
loop. One draw per cell cannot establish superiority. Keep the later three
research conditions and any GPU work separate.
