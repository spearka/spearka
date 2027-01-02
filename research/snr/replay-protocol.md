# Checkpoint replay at changing widths

Each trial saves one target after four input rows and replays the next
four rows with advancing peers. The reference continuation is computed
at the original width. Serial FIFO is the second reference. The paper
uses one run per variant and counts byte equality on complete returned
rows. There are no prompts, token sequences or customer records in the
score files.

## Recompute the figure offline

Run `python3 summarize_replay.py` from this directory. Rows of each
matrix index original widths 1 to 3 and columns index replay widths 1
to 3. Each cell is a count out of twelve. The JSON identifies the
executable by SHA-256 and contains nine trials. The three fixed input
streams and adjacent continuation positions are dependent.

## Reproduce the worker protocol

Use the existing isolated shared-worker fixture from
`../../src/server/snr/tests/shared_decode_batch.py` and its matching
three-stream `synthetic-fifo` reference directory. A FIFO file contains
32 residuals followed by a replay of row five. The three files compared
byte for byte between the two archived reference directories.
The experimental V1 executable has no independently buildable revision
in this directory. Reproducing the V1 observation requires that archived
executable. V3 derives from the selective scheduler at `c135f6a0`.

Use a dedicated CUDA worker with the same model assets, 39 remote blocks,
three sessions, 32,768 context positions, a 50,000 MiB worker limit,
`--decode-batch 3` and `--batch-wait-us 10000`. Start the isolated worker
and pass its directory and the existing serial fixture to the driver.
Shut it down before the log check. Use the matching worker directory
with its own socket, log and weights configuration.

```sh
python3 replay_width.py "$WORKER" "$FIFO" > scores.json
# After shutdown, check the dedicated worker log.
python3 replay_width.py "$WORKER" "$FIFO" --check-log "$WORKER/worker.log"
```

Both retained logs reported 87 single, 60 double and 60 triple dispatches.
A different count invalidates this schedule comparison. These totals do
not measure throughput. Timing measurements and their workloads are in
[results.md](results.md). Public release still requires authorship and
artifact review.
