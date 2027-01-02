# SNR research programme

The [four-page research manuscript](SNR-white-paper.tex) is the current
internal white paper. Its central experiment varies batch width while one
session restores a checkpoint and peers keep advancing. It contrasts replay
against a session's own continuation with replay against serial execution.
The [protocol](replay-protocol.md) explains the figures, resources and limits.
The older outlines and notes document the broader research programme.

Build the paper from this directory.

```sh
mkdir -p ../../build/snr-article
latexmk -pdf -halt-on-error -outdir=../../build/snr-article SNR-white-paper.tex
python3 summarize_replay.py
```

## Research question

How can a distributed, stateful inference engine for hybrid autoregressive
LLMs preserve local control over agentic interactions while minimizing
communication, redundant prefill, and the cost of serving multiple users
on heterogeneous CPU/GPU systems?

## Contents

- [Paper outline](paper.md): draft abstract, contributions and scope.
- [Technical white paper](white-paper.md): working report for a wider engineering audience.
- [Related work](related-work.md) and [bibliography](references.bib):
  initial literature review, to be extended systematically.
- [Experimental protocol](experiments.md): baselines, workloads, metrics,
  ablations, reproducibility and validation criteria.
- [Existing observations](results.md): prior qualification figures, provenance
  and important limitations. Raw logs must be checked before citation.
- [Continuous batching design](continuous-batching.md): proposed research
  and engineering milestone, not an implemented feature.

The reference implementation remains the native SPEARKA Neural Runtime (SNR).
Research experiments should remain on develop and leave existing deployments,
unrelated projects and users unaffected. Preserve the previously qualified
40-block state semantics and CPU fallback. Keep raw captures containing
prompts, code or credentials out of public artifacts. Publish only sanitized,
authorized experimental data.

## Work sequence

1. Freeze a reference commit and inventory qualification evidence.
2. Characterize the one-request scheduler with the existing shared worker.
3. Implement and qualify session-aware selective batching in isolation.
4. Measure real throughput before full regression qualification.
5. Run the pre-registered comparison matrix, including privacy analysis.
6. Complete the paper and artifact; review claims with research collaborators.

Dr Daniel Rossier, REDS Institute, HEIG-VD. Draft dated 2 January 2027. The target venue remains open.
