# Harness benchmark

`bench.py` runs the real spearka-chat on 13 synthetic tasks with a known
answer, scores them without asking a model, and times every turn.

```sh
bench=scripts/tests/harness/bench.py
python3 $bench run build/bench/before
python3 $bench run build/bench/after --chat PATH/spearka-chat --client PATH/snr-generate-client
python3 $bench compare build/bench/after --before build/bench/before
```

`--case NAME`, repeatable, limits a run to some tasks. `compare` exits with
status 1 if a task that passed now fails. The SNR settings come from
`local.conf`, and the output directory must be new.

- All the tasks share one process and are separated by `/clear`. The warm-up
  turn carries the weight loading and the cold prefill (`cold_seconds`).
- A pass requires a completed turn, the exact answer apart from Markdown
  quoting, and files that changed only as the task asks. `fix` is also
  compiled and run against a check the model does not see.
- `wasted_tools` counts the calls made by tasks that need none.
- The chat runs with `--auto --no-network` under bubblewrap and can write only
  below its output directory. The cases and the previous runs of the same
  parent directory are hidden from it. Retrieval is off.
- The workspace is a git repository whose state changes with each edit, since
  the prompt describes it.
- Run one benchmark at a time, with no other chat open: they share the GPUs
  and one worker. Small timing differences need repeated runs.

`python3 -B test_bench.py` checks the scoring rules without a model.
