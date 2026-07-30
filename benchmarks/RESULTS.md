# Fish S2 Pro MLX 4-bit experiment log

This log records the experiments run against the local 4-bit MLX model. The
tests use MLX-only mode on the M5 Pro test machine, the compact script `A short
four bit speed check.`, and the browser bridge. All benchmarks use the same
benchmark script and report end-to-end WAV response time.

## Retained improvements

| Change | Result | Status |
|---|---|---|
| MLX-only launch mode | Keeps the full PyTorch/MPS model out of unified memory during MLX tests. | Kept |
| Reused compiled AR head | Saved about 3–6% in direct, warm runtime timing. | Kept |
| Grow-on-demand KV cache | A warm 1024-token-cap run fell from 4.44 s to 2.43 s in the comparable pre/post experiment, without lowering the actual cap. A 225-token long response completed successfully after cache growth. | Kept |
| Prepared reference cache | The first new reference spent about 0.61 s encoding voice tokens; repeat requests skip it. | Kept |
| Prepared WAV cache | Repeat browser uploads skip M4A-to-WAV conversion. | Kept |
| Phase headers and seeded benchmark | Reports prompt, prefill, autoregressive, codec, serialization, cache states, and a short WAV hash. | Kept |

With the current retained path and `--seed 42`, two warm no-reference runs at
the normal 1024-token ceiling averaged **1.64 s** for 1.811 s of WAV. Two warm
runs with the cached 21-second reference averaged **4.10 s** for 2.833 s of
WAV. Reference duration matters: a cached 5-second clip averaged 2.97 s in a
separate two-run test, versus 4.36 s for the 21-second clip under the same
unseeded workload.

## Rejected or deferred experiments

| Experiment | Finding | Decision |
|---|---|---|
| Reference-prefix KV cache | Reduced reference prefill from about 0.32 s to 0.085 s, but a deterministic greedy comparison changed 184 of 240 generated codec positions. | Disabled by default; do not use for quality comparisons. |
| Incremental codec streaming | Decoding independent 8-token chunks produced an RMS waveform error of about 0.061 versus full decoding. | Rejected; audible boundary artifacts are likely. |
| Codec `mx.compile` | The codec performs value validation inside its decode method, which MLX cannot evaluate during compilation. Codec time is only about 0.1–0.2 s on short runs. | Rejected. |
| Candidate-only Top-P sampler | Replacing the full sampler's sort with a top-k candidate path produced no measurable AR speedup. | Rejected. |
| Lower fixed token ceiling | A 24-token ceiling truncated the short test. The model often stops itself near 40–60 tokens, so lowering the true cap is not a safe default speedup. | Rejected; dynamic cache capacity solves the allocation cost instead. |
| Speculative decoding / distillation | No Fish S2-compatible draft model, training corpus, or supported runtime path is present locally. | Deferred; it requires a separate training project. |

## Run the canonical benchmark

```bash
FISH_LAB_MODE=mlx bash scripts/start.sh
python3 benchmarks/benchmark_mlx_4bit.py \
  --warmup 1 --runs 3 --tokens 1024 --seed 42
```

Add `--reference-audio` and `--reference-text` to exercise cloning. A 5–10
second clean reference is the best speed/voice-detail starting point.
