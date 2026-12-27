---
name: targeted-validation
description: Select evidence-based build and test targets for a bounded coding turn.
scope: [any]
version: 1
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
