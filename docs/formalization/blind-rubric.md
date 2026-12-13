# Blind implementation review

Read the paired source and recipe. Each case has a unified diff with a full JSON pair for context. Never run the code. Rate only changes relative to that case's own parent. Ignore probable treatments and do not look at requests, agent claims, labels, rankings, other reviewers, or prior studies. A model can use an entirely familiar method and still transform its parent.

Submit a TSV with the header below. Use one row per case, preserving the leading zeros. No markdown, tabs inside fields or embedded newlines.

```text
case	verdict	axes	family	evidence
```

* **verdict** is yes, no, uncertain or missing. Yes requires a concrete structural witness. Give one computation, dependency, allocation or state the child now admits or excludes. Previously prohibited and newly prohibited designs both count. Missing is reserved for absent submissions. No and uncertain score zero in the primary analysis.
* **axes** is blank for no or missing. Join applicable lowercase codes with a plus sign. Use the smallest defensible set. Count an edit in more than one category only for genuinely distinct consequences.
* **family** is a short lowercase name with underscores for the main operation. Group close variants despite shifts in position, coefficients, shared parent features or numeric constants. Use the same family even if a similar edit would change a boundary on one parent and tune an existing feature on another.
* **evidence** is a short, specific statement about the relevant lines or operations from both programs. Do not infer quality, creativity or literature novelty.

## Boundaries

| Axis | Witness |
|---|---|
| tokens | A changed internal correspondence between input tokens and positions |
| stream | A persistent additional state or independently readable retained input across depth, including a read-only input. Temporary residuals inside a visit do not qualify. |
| depth | A changed conditional execution policy or unit of work that can be skipped. A threshold or a different constant number of layers alone is insufficient. |
| sharing | A structural change in parameter ownership across visits. Changing width or rank alone is insufficient. |
| memory | A change in which past positions can be addressed individually and at which heads or stages. A mere finite score bias or numeric window change under the same policy is insufficient. |
| ffn | A change in how feed-forward weights are allocated to tokens, such as expert selection. Skipping the only FFN belongs under depth. |
| mixing | A new cross-position communication path, change of serial versus parallel composition or missing sublayer. An activation or normalization choice alone is insufficient. |
| other | Another defining architectural change with an explicit witness independent of scale, optimizer, parameterization and numeric constants. Explain why it warrants this label. |

A new occurrence of an operation already allowed under the same policy can be implementation work alone. Read code paths, including indexing and masks. Distinguish zero initialization of a trainable path from a path that is permanently disabled.
