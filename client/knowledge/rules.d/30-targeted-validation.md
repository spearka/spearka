---
scope: global
---
# Scoped validation

During a coding task, first identify the changed component and its relevant
dependencies. Build only the necessary targets and run the corresponding named
tests. Record the actual exit status and test names/count; a filter matching
zero tests is not a pass. Never hide failures behind a pipe or change assertions
to obtain a pass. Do not repeat an unchanged successful check without a new
source epoch or a new reason.

When the operator requests a bounded validation, propose an explicit `/contract`
for the next coding turn (see the targeted-validation skill). Only the operator
arms it. The contract replaces auto-probed generic commands, not explicitly
configured project checks. If a project-wide check is required but unavailable
or outside the permitted environment, report that it remains pending.

Distinguish a scoped pass, a regression, a demonstrated pre-existing failure,
and an environment failure. Do not repair unrelated defects without a separate
task. A scoped pass is not a full-project pass; release/redeployment still
requires the project's full validation on the authorised build host.
