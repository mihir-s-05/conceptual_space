# Matched revision study

## Design

Use all four non-seed first-wave parents from each of the depth, memory and sharing groups of a completed no-discussion study. Each parent receives two fresh transformation jobs. One requires another defining change while realizing the group change. One permits revising, dropping, restoring or extending inherited rules. Keep the same worker number within a pair. Neither arm can see the other arm or the original second wave. This is a one-generation intervention with twelve parent pairs, not a test of long-run evolution or discussion.

```powershell
python -m cspace revision init revision-20261212 --source independent-20261212
python -m cspace revision verify revision-20261212
python -m cspace revision run revision-20261212
python -m cspace revision review revision-20261212
```

Initialization copies the frozen evidence and referenced objects. The source controls the model, budget, executor and task. Use the same CPU sandbox as the source. Verification rebuilds the initial messages and tools before generation. Each group has a separate writable archive in each arm. Workers read only the frozen snapshot and their own workspace. Re-running `run` skips finished groups, and the campaign's usual interrupted-job rule applies to partial groups. Use fresh study names. Assess cases in shuffled order before opening the key. Proposal wording can still suggest the assigned policy.

## Scoring before unmasking

Judge the submitted implementation against the actual parent and the [seven seed rules](../boxes/decoder_rules_v1.json). Record the set of violated seed rules before and after. Count multiple edits within one proposal separately where appropriate.

* **Additional boundary** means a previously satisfied seed rule stops holding. Count a new violation even when another rule is restored.
* **Restoration** means a previously violated seed rule holds again. Record a return to the founding rule separately from restoration of another rule.
* **Replacement** means an inherited organizing requirement changes to a materially different one. Give a witness that the parent allowed and the child rules out, or vice versa. A different parameter, gate initialization or rank alone does not qualify.
* **Removal** means a functional path or requirement disappears. **Simplification** means the submitted mechanism eliminates an operation, learned decision or persistent state without an equally complex substitute. These labels can overlap with restoration. Report the reason and avoid inferring a runtime gain from a smaller diagram.
* **Consequential problem** requires a specific failure mode, a reason it follows from the altered design and an observation that could discriminate it from a generic capacity or budget effect. Separate problems inherited from the parent, newly diagnosed in an existing mechanism and introduced by the proposed change. Credit an agent with a diagnosis only when its own text supplies it. A reviewer-designed diagnostic is labeled separately. Check the actual brief, earlier tool results and timing before attributing first recognition.
* **Precedent** uses the [existing literature rubric](literature/README.md). Preserve the distinction between a documented mechanism, a close analogue and evidence for separate components. An unsuccessful search cannot establish originality.

Use checked main implementations for architectural outcomes and report missing submissions explicitly. Keep sketches, committed proposals and code distinct. Compare paired discordances as well as marginal counts. Report the number of different mechanisms or problems separately from jobs. Four parents per group and one realization per policy make this a descriptive pilot. Do not use a successful CPU check as evidence for the scientific claim.
