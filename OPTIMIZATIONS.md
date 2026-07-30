# Optimization record

This document is the complete, user-visible record of performance changes in
S2 Speech Playground. It distinguishes product behavior, retained
optimizations, and rejected experiments so benchmark figures can be interpreted
honestly. None of these changes modifies model weights or claims to improve
voice quality.

## How to read the benchmark profiles

The CUDA and Apple MLX benchmarks use the same fixed seeded prompt and three
warm runs within each platform. Every profile pair holds model revisions,
hardware, reference-audio presence, and benchmark input constant; a profile
isolates only the runtime behavior named in its row.

| Platform | Profile | Enabled specifically for this profile | Intended use | Important trade-off |
| --- | --- | --- | --- | --- |
| CUDA | `baseline` | No optional CUDA environment tuning; no upstream `--compile` flag | A conservative comparison and short sessions | Slower repeated generations on the measured RTX 4090 |
| CUDA | `optimized` | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `CUDA_MODULE_LOADING=LAZY`, and the upstream Fish Speech `--compile` flag | Sustained, repeated generation with a selected model kept warm | The first load/generation compiles and can take substantially longer |
| Apple MLX | `baseline` | Upstream per-request AR compilation and full requested-token KV allocation | A direct control for the retained MLX runtime changes | Extra compiler-wrapper work and larger short-request cache allocation |
| Apple MLX | `optimized` | Compiled AR callable retained per loaded model and grow-on-demand KV cache | Sustained interactive MLX use and short generations | The first request creates the retained callable; a long response can pay a cache-growth cost |

`FISH_LAB_OPTIMIZATIONS=1` enables the two CUDA environment settings.
`FISH_LAB_COMPILE=1` independently enables `--compile`. The documented
optimized experiment uses both. They are opt-in environment variables, not the
default launch behavior.

`FISH_LAB_MLX_OPTIMIZATIONS=0` selects the Apple baseline and
`FISH_LAB_MLX_OPTIMIZATIONS=1` selects the Apple optimized profile. Apple
defaults to the optimized profile to preserve normal playground performance;
use the exact paired commands in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)
when reporting a comparison.

The RTX 4090 prototype figures and exact command lines are in
[`benchmarks/RESULTS_CUDA.md`](benchmarks/RESULTS_CUDA.md). They are hardware-
and revision-specific, must not be presented as universal performance claims,
and should be rerun before a release.

## Retained runtime improvements

| Area | Change | Scope | Why it is retained | Cost / limit |
| --- | --- | --- | --- | --- |
| CUDA model lifetime | The local supervisor starts one CUDA Fish Speech worker only when its model is first requested, keeps it resident, and replaces it only after a model switch. | CUDA | Avoids loading every model into a 24 GB GPU and makes later requests warm. | First use and switching still incur model load time; only one CUDA worker is active. |
| CUDA compiler cache | `TORCHINDUCTOR_CACHE_DIR` is under local `runtime/torchinductor`. | CUDA | Keeps compiler artifacts local and reusable for the optional compile experiment. | Cache occupies local disk; `scripts/uninstall.sh` previews/removes it as runtime data. |
| CUDA allocation/module settings | `expandable_segments:True` and `CUDA_MODULE_LOADING=LAZY`. | CUDA, opt-in profile only | Intended to reduce allocator fragmentation and defer unused CUDA module loading. | Driver/PyTorch dependent; benchmark again after a driver, runtime, or profile change. |
| Upstream compilation | Passes Fish Speech's supported `--compile` option. | CUDA, opt-in profile only | The measured 4090 warm runs improved substantially. | Large initial compile/load time; unsuitable for a one-off output. |
| MLX AR compilation | Keeps a compiled MLX autoregressive-head callable on each loaded MLX runtime instead of constructing the wrapper for every request. | Apple MLX | The M5 Pro experiment measured about 3–6% warmer direct runtime improvement. | First call initializes the compiled callable; codec compilation was tested and rejected. |
| MLX KV allocation | Starts the KV cache at the prompt plus up to 64 new tokens and grows it only when required, while preserving the requested maximum-token ceiling. | Apple MLX | Avoids allocating a long response buffer for short replies. | Cache growth has a cost on a genuinely long reply; it does not lower the output limit. |
| Prepared MLX reference cache | Stores up to 8 prepared reference-token objects, keyed by the SHA-256 of the uploaded audio and exact transcript. | Apple MLX | Reusing the same voice skips reference encoding. | Process-local and cleared on restart; memory use is deliberately bounded. |
| Prepared WAV cache | Stores up to 4 prepared WAV payloads in the browser bridge. | CUDA bridge | Repeat uploads skip audio conversion work. | Process-local and cleared on restart; it is not a persistent voice library. |
| Long-form orchestration | Splits a large script at sentence/word boundaries, keeps the compatible model warm, and joins compatible WAV chunks into one file. | CUDA | Prevents a single token-limited request from silently truncating long text. | It is reliability work, not a raw per-token speed claim; long-form WAV cannot stream. |

## Experiments not shipped as speed defaults

The following MLX experiments were tested and deliberately not enabled as
defaults. Keeping this list public matters more than reporting only successful
changes.

| Experiment | Result | Decision |
| --- | --- | --- |
| Reference-prefix KV reuse | Improved reference prefill timing but changed deterministic generated codec positions. | Disabled because output equivalence was not preserved. |
| Incremental codec streaming | Independent codec chunks did not match full decoding and risk audible boundaries. | Rejected. |
| Codec `mx.compile` | MLX could not evaluate validation inside the codec decode path; the codec was already a small part of short runs. | Rejected. |
| Candidate-only top-p sampling | No measurable autoregressive improvement. | Rejected. |
| Lower fixed token ceiling | Truncated normal output. | Rejected; dynamic cache growth keeps the requested cap. |
| Speculative decoding or distillation | No compatible draft model, training data, or supported runtime exists in this project. | Deferred to a separate research/training project. |

The detailed Apple experiment log, including inputs and observed timings, is in
[`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

## Reproducing and reporting results

Run a fresh local benchmark from the UI after installation, or use the
documented command lines in the benchmark records. Record all of the following
with a performance result:

- selected model and exact model/runtime revisions;
- GPU or Apple chip, OS, driver, CUDA/PyTorch or MLX version;
- baseline or optimized profile and the two `FISH_LAB_*` variables;
- cold load/switch time separately from warm generation time;
- prompt, seed, reference-audio presence/duration, warm-run count, and output
  audio duration.

Local results are intentionally ignored by Git in `benchmarks/results/`. Do not
publish reference audio, generated speech, model files, runtime logs, or a
benchmark figure without enough context to reproduce it.
