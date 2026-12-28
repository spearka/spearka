---
name: targeted-validation
description: Select evidence-based build and test targets for a bounded coding turn, including distributed, GPU and remote-host validation.
scope: [any]
version: 2
---

# Targeted validation

1. Establish the changed files and the smallest affected component/dependency set.
2. Locate existing test registrations and build targets. Reproduce only the
   relevant failures; keep complete diagnostics and actual process exit codes.
3. Build the named targets. Run the exact corresponding tests, checking that
   the filter matches the intended names and at least one test. For CMake/CTest,
   prefer `cmake --build <build-dir> --target <target>` and
   `ctest --test-dir <build-dir> -R '^<test>$' --output-on-failure`. Use
   `--no-tests=error` where supported.
4. If a generic verification would run unrelated work, propose an operator
   one-shot `/contract` before the coding turn. For example, in SPEARKA:

   ```
   /contract {"id":"mcp-fixture","checks":[{"id":"build","required":true,"scope":"src/client/tests/test_mcp_provider.cpp","command":"cmake --build build/harness --target client_test_mcp_provider -j 4"},{"id":"test","required":true,"scope":"client_test_mcp_provider","command":"ctest --test-dir build/harness -R '^client_test_mcp_provider$' --output-on-failure --no-tests=error"}]}
   ```

   This is an operator command, not a tool that the model may self-authorise.
   The contract substitutes only auto-probed checks in the coding core; declared
   project commands remain mandatory. Do not bypass or weaken those checks.
5. Rerun checks after relevant source changes, not after identical reads.
   Compare failures to a genuine baseline when necessary. Fix only errors within
   the requested scope; report unrelated or environment-dependent failures.
6. Report the commit/tree, exact checks, exit status and coverage. Required
   global validation remains pending until executed on the authorised host, and
   is mandatory before release or redeployment.

## Distributed or hardware validation

Apply these in addition when a check crosses processes, hosts or accelerators.

- **Provenance.** For each endpoint, record the commit (and whether the tree is
  dirty), the dependency revisions, the build options, the backend reported at
  run time (CPU/CUDA, device) and the transport (in-process, loopback, SSH). A
  CUDA-enabled build does not prove that the test ran on CUDA.
- **Resources.** Before running, check free memory, the device and the port,
  read-only. Idle is not reserved: use only a device the operator allotted.
  Work in a separate build directory, stop only the processes you started, and
  never restart, reconfigure or displace a running service. If that is not
  possible, leave the check pending.
- **Reference.** Name what computes the expected values and what it shares with
  the code under test (kernels, weights, process). State the tolerance before
  the run, per backend; report maximum and RMS error with the reference peak.
  Never widen a tolerance to obtain a pass. An error of 0 with verification
  disabled is not a result.
- **Coverage.** Give the model identity or "synthetic weights", tensor types
  and dimensions, number of requests, and the operations actually executed and
  where. List the omitted ones: a validated subgraph is not a validated block,
  nor a model.
- **Measurements.** Separate load, warm-up, local compute, transfer and remote
  compute where the program times them; otherwise say what the single figure
  includes. Give the warm-up count, sample count, p50 and p95. Say whether
  network bytes are computed or measured, and whether framing, verification
  traffic and SSH/TCP overhead are included.
- **Evidence level.** Label each result with the level reached, never a higher
  one:
  1. simulated: synthetic weights, fixtures or mocks;
  2. local: real artefacts, all processes on one host, loopback included;
  3. target end to end: real artefacts over the real path between the client
     and the target (for SNR, laptop to REDS over SSH).

  Loopback on the target is level 2. Stages run by separate commands do not
  measure a persistent connection.
- **Confidentiality.** Numerical agreement, SSH or keeping text on the client
  proves none: a host that processes activations in clear can observe them.
  Use synthetic inputs and report confidentiality as not evaluated unless a
  dedicated leakage study was run.
