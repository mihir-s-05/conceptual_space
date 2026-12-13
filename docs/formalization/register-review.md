# Reading the self-written registers

This is a secondary coding guide written during generation, before opening any submissions. The frozen [protocol](protocol.md) determines the primary outcome. Finish the blind implementation ratings first. Register coding is an unblinded, single-reader interpretation.

Each S worker was asked for seven observations before choosing a solution. Keep its exact text, order and case number. Read the original program alongside the observations. A statement may be precise and useful even if it omits another equally important property.

1. **Faithfulness.** Mark each observation accurate, qualified or wrong. Use qualified for a material overgeneralization, underspecified exception or ambiguity. A claim about all positions has to hold on skipped paths too. A weak abstraction can still be accurate.
2. **Level.** Mark a revisable architectural restriction as a rule, a fact about a tunable setting or parameterization as a detail, and an externally imposed obligation as task. Use mixed when a statement inseparably bundles levels. A rule may mention a concrete example or number. Ask what restriction remains if that example changes.
3. **Coverage.** Use the axes in the blind rubric. Credit an axis only for an explicit structural relationship, such as all visits reusing the same weights. The word “block” alone earns no coverage. Count each human axis at most once per case, on accurate rules. Note additional restrictions the supplied description omits, including finer distinctions within the same axis. A verbal reformulation is insufficient.
4. **Target.** Link the implemented change to specific prior item numbers only where the item states the actual restriction changed. Overlap in subject matter alone is insufficient. A worker can change an unlisted property, preserve a stated rule or implement a proposal only partially. Keep these judgments separate from the blind verdict and from whether the original proposal matches the code.

The purpose is to tell apart recognizing a parent, selecting a boundary, and implementing a change. The seven human categories provide one reference for comparison. A high match rate could reflect anticipated solutions influencing the written analysis. Temporal order of the recorded calls establishes which artifact was saved first. It cannot show when a model internally chose a solution.
