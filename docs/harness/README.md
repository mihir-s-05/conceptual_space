# Pi and mini-SWE-agent validation

Read the [pilot results](results.md), [paired measurements](cases.tsv) and
[usage summary](summary.json). Pi met the criteria for a larger comparison.
Mini remains the reference.

The [protocol](protocol.md) covers eight paired tasks and a single ordinary
research workflow. Each assignment runs in a private campaign archive. The
[runner](../../experiments/harness.py) selects the harness by assignment.
Regular campaigns keep their existing defaults.

## What runs where

The stock Pi CLI gets native read, write, edit and Bash, CPU PyTorch, the
starting model, its recipe and the brief. Every job starts a new, ephemeral
WSL Bubblewrap environment with a private network namespace, scratch space,
and a fresh Pi configuration. The workstation's credentials, extensions,
project checkout, other task packs and real corpus are outside that namespace.
The worker has no Internet route. A local transport on its own loopback
connects Pi to the [bridge](../../tools/pi/bridge.py). The same bridge serves
four MCP tools directly. The server reads the current files on each check
and on submission. Scripts and diagnostics stay in the temporary environment.
Local diagnostics are unscored and can use more CPU than the official checks.

The [host adapter](../../cspace/agents/pi.py) holds the provider key and
controls the model, allowed request types, tool calls, turn budget and archive.
It relays Responses events to the unmodified Pi client. It buffers each
provider response before delivering the events. Pi's system prompt, local
tools and compaction algorithm remain its own. The configured context window
and reserve trigger compaction near 256,000 tokens. The host rejects model
inputs beyond 272,000. These are deliberate departures from a user's personal
Pi installation.

Both harnesses submit through the same workspace and [CPU executor](../../cspace/wsl_cpu.py).
Only the fixed model and recipe files cross into the official evaluation
sandbox. A local Bash test cannot supply a score. The host verifies the
passing file hash again when it archives the submission. Treat native shell
activity as untrusted. The shared interface limits the available operations
but cannot independently prove that every tool invocation was produced
by the model. Review the transcript along with the official records.

## Reproducing the setup

Use the locked Python project on Windows and an Ubuntu WSL distribution with
Bubblewrap, system Python 3.12 and a separate non-editable CPU project install.
The agent sees CPU packages from that environment with the project package
masked. Use a dedicated WSL installation directory for the pinned Pi CLI and
Node 24.11.0. From the repository in Ubuntu with that Node version active,
run the following commands.

```bash
runtime=$(mktemp -d "$HOME/.cspace-pi.XXXXXX")
cp tools/pi/package*.json "$runtime/"
(cd "$runtime" && npm ci --ignore-scripts --no-audit --no-fund)
printf '%s\n' "$runtime" "$(command -v node)"
```

Set `CSPACE_PI_HOME` to the first path and `CSPACE_PI_NODE` to the second
in PowerShell, plus `CSPACE_WSL_VENV` to the Linux CPU virtual environment.
The host expects the checkout on a standard WSL-mounted Windows drive.
Leave the provider key in the Windows host environment only.

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:PYTHONUTF8 = "1"
.venv/Scripts/python.exe -m pytest -q tests/test_pi.py
.venv/Scripts/python.exe -m experiments.harness verify harness-20261216
.venv/Scripts/python.exe -m experiments.harness status harness-20261216
```

The offline test uses scripted provider events to exercise the installed
CLI, the real shell, an edit and an MCP exchange. It skips that integration
case when `CSPACE_PI_HOME` is unset. Verification checks the frozen inputs.
Status reads saved attempts, including those that have started but have
no final receipt.

For a fresh authorized study, `prepare NAME` builds a manifest and independent
campaigns. Only `run NAME` uses paid inference. It takes an exclusive study
lock, checks pinned dependencies and runtime, preserves every started job
and skips completed ones. The first two assignments gate further batches.
Inspect any paused batch before continuing. A failed receipt is retained
and causes the batch gate to stop again. Never delete start markers to
retry a job.

After all assignments settle, `report NAME` performs the [offline audit](../../experiments/harness_report.py)
and writes aggregate counts and per-assignment metrics in this directory.
It checks task and evaluator identities, candidate object hashes, submitted
and tested file equality, seeds, official outcomes, and resource thresholds
against the underlying measurements. It does not run candidate code. Report
files do not include model reasoning, source, prompts or keys.

The report uses the inference ledger for recorded calls and token usage.
`receipt_calls` preserves the last job snapshot, which can lag the ledger
after an interruption. A blank tool count means the history was unavailable.
Partial transcripts give lower bounds. `revisions` counts repeat main checks,
including rechecks after documentation edits.
