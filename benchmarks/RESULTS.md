# Fish S2 Pro MLX benchmark record

This is the current publishable Apple benchmark record. The test ran through
the browser bridge on a MacBook Pro with an Apple M5 Pro (18-core CPU), 64 GB
unified memory, and macOS 26.5.2. It uses the pinned MLX 0.32.0 / mlx-speech
0.4.3 runtime, the MLX model revisions in
[MODEL_PROVENANCE.md](../MODEL_PROVENANCE.md), and reports end-to-end WAV
response time.

## Baseline and optimized results — 2026-07-30

The fixed no-reference input was:

```text
This is a steady Fish Speech benchmark line, spoken clearly at a natural pace.
```

The seed was `20260730`. Each model has one cold request followed by three
warm requests. `server_total_seconds` includes all browser-bridge and model
generation work; `real_time_factor` is total time divided by generated WAV
duration. The two sessions used the same installed models, input, and
MLX-only launch mode; only the AR-callable and KV-cache profile changed.

| Profile | Model | Request | Total s | Audio s | RTF |
| --- | --- | --- | ---: | ---: | ---: |
| Baseline | MLX 4-bit | Cold | 9.860 | 5.248 | 1.879 |
| Baseline | MLX 4-bit | Warm 1 | 9.630 | 5.341 | 1.803 |
| Baseline | MLX 4-bit | Warm 2 | 8.930 | 5.341 | 1.672 |
| Baseline | MLX 4-bit | Warm 3 | 8.880 | 5.341 | 1.663 |
| Baseline | MLX 4-bit | Warm mean | 9.147 | 5.341 | 1.713 |
| Optimized | MLX 4-bit | Cold | 6.940 | 5.248 | 1.322 |
| Optimized | MLX 4-bit | Warm 1 | 6.470 | 5.341 | 1.211 |
| Optimized | MLX 4-bit | Warm 2 | 6.450 | 5.341 | 1.208 |
| Optimized | MLX 4-bit | Warm 3 | 6.450 | 5.341 | 1.208 |
| Optimized | MLX 4-bit | Warm mean | 6.457 | 5.341 | 1.209 |
| Baseline | MLX 8-bit | Cold | 12.350 | 4.830 | 2.557 |
| Baseline | MLX 8-bit | Warm 1 | 11.700 | 5.573 | 2.099 |
| Baseline | MLX 8-bit | Warm 2 | 11.300 | 5.573 | 2.028 |
| Baseline | MLX 8-bit | Warm 3 | 11.200 | 5.573 | 2.010 |
| Baseline | MLX 8-bit | Warm mean | 11.400 | 5.573 | 2.046 |
| Optimized | MLX 8-bit | Cold | 9.210 | 4.830 | 1.907 |
| Optimized | MLX 8-bit | Warm 1 | 9.290 | 5.573 | 1.667 |
| Optimized | MLX 8-bit | Warm 2 | 8.690 | 5.573 | 1.559 |
| Optimized | MLX 8-bit | Warm 3 | 7.740 | 5.573 | 1.389 |
| Optimized | MLX 8-bit | Warm mean | 8.573 | 5.573 | 1.538 |

The optimized profile improves warm RTF by about 29% for MLX 4-bit (1.713 to
1.209) and 25% for MLX 8-bit (2.046 to 1.538). The optimized 4-bit profile is
closer to real time on this hardware; the 8-bit profile remains useful as the
higher-precision MLX comparison. These are hardware-specific results, not
universal performance guarantees.

## Reproduce the Apple profiles

Run the two profiles in separate MLX-only lab sessions, with no other workload
that materially consumes unified memory. Both commands test the same installed
models, prompt, seed, cold request, and three warm requests; only the retained
MLX AR-compile and KV-cache behavior changes.

### Baseline

```bash
FISH_LAB_MODE=mlx FISH_LAB_MLX_OPTIMIZATIONS=0 bash scripts/start.sh
python3 benchmarks/benchmark_models.py \
  --profile baseline --models mlx_4bit,mlx_8bit \
  --output benchmarks/results/apple-baseline.json
```

The baseline recreates the upstream per-request `mx.compile` AR callable and
allocates the complete requested-token KV cache before generation.

### Optimized

Stop the baseline session with `Ctrl-C`, then run:

```bash
FISH_LAB_MODE=mlx FISH_LAB_MLX_OPTIMIZATIONS=1 bash scripts/start.sh
python3 benchmarks/benchmark_models.py \
  --profile optimized --models mlx_4bit,mlx_8bit \
  --output benchmarks/results/apple-optimized.json
```

The optimized profile reuses the compiled AR callable while each model remains
loaded and starts with a compact KV cache that grows only if generation needs
it. Keep the two JSON artifacts with the release notes before replacing the
reference table above.

## Retained improvements

| Change | Result | Status |
|---|---|---|
| MLX-only launch mode | Keeps the full PyTorch/MPS model out of unified memory during MLX tests. | Kept |
| Reused compiled AR head | Saved about 3–6% in direct, warm runtime timing. | Kept |
| Grow-on-demand KV cache | A warm 1024-token-cap run fell from 4.44 s to 2.43 s in the comparable pre/post experiment, without lowering the actual cap. A 225-token long response completed successfully after cache growth. | Kept |
| Prepared reference cache | The first new reference spent about 0.61 s encoding voice tokens; repeat requests skip it. | Kept |
| Prepared WAV cache | Repeat browser uploads skip M4A-to-WAV conversion. | Kept |
| Phase headers and seeded benchmark | Reports prompt, prefill, autoregressive, codec, serialization, cache states, and a short WAV hash. | Kept |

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

Run **Run benchmark** from the browser to exercise every installed compatible
Apple model in the currently running profile. The JSON result is written locally
to `benchmarks/results/local-apple.json` and intentionally remains untracked.

For the legacy MLX 4-bit microbenchmark, use:

```bash
FISH_LAB_MODE=mlx bash scripts/start.sh
python3 benchmarks/benchmark_mlx_4bit.py \
  --warmup 1 --runs 3 --tokens 1024 --seed 42
```

Add `--reference-audio` and `--reference-text` to exercise cloning. A 5–10
second clean reference is the best speed/voice-detail starting point.
