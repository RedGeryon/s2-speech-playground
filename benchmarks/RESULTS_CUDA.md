# CUDA quantized benchmark record

This file is the publishable record template. Do not populate the comparison
table from a smoke test: run the exact two commands below on the same RTX 4090,
with no unrelated GPU workload, immediately before a public release.

The test is intentionally limited to the downloaded CUDA quantized models:
`cuda_8bit` (FP8) and `cuda_4bit` (NF4). It uses one fixed seeded prompt that
typically yields about five seconds of WAV audio. Each model has one cold
switch/load request followed by three warm requests. Warm runs measure the
requested persistent-model behavior.

## Baseline

```bash
FISH_LAB_OPTIMIZATIONS=0 bash scripts/start-cuda.sh
python3 benchmarks/benchmark_cuda_quantized.py --profile baseline --models cuda_8bit,cuda_4bit
```

Stop the lab after the run. The JSON output is written to
`benchmarks/results/cuda-baseline.json`.

## Optimized experiment

```bash
FISH_LAB_OPTIMIZATIONS=1 FISH_LAB_COMPILE=1 bash scripts/start-cuda.sh
python3 benchmarks/benchmark_cuda_quantized.py --profile optimized --models cuda_8bit,cuda_4bit
```

`FISH_LAB_OPTIMIZATIONS=1` enables the cross-model process settings
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and `CUDA_MODULE_LOADING=LAZY`.
`FISH_LAB_COMPILE=1` enables the upstream `--compile` path. Compilation is
expected to hurt the first request, so report cold-switch and warm results
separately. The persistent model supervisor, warmed reference cache, fixed
benchmark input, and per-model TorchInductor cache are used in both profiles;
they are part of the test harness, not a claimed quantization advantage.
See [the complete optimization record](../OPTIMIZATIONS.md) for scope,
trade-offs, and the MLX experiments that were not shipped as speed defaults.

## Prototype results — 2026-07-30

Measured on this repository's RTX 4090 during prototype development. Each warm
value is the mean of three seeded runs. The local JSON artifacts intentionally
remain untracked with other per-machine benchmark output, so these values are
contextual prototype measurements rather than independently reproducible final
release claims. Rerun the exact commands below and retain the resulting JSON
with the release notes before publishing a performance claim.

`engine_generation_seconds` excludes model process load/switch time;
`server_total_seconds` includes it. The model output duration varied slightly
between independent model processes despite the fixed seed, so real-time factor
(RTF) is the fairest cross-run speed indicator.

| Model | Profile | Cold total s | Cold switch s | Warm total s (mean) | Warm engine s (mean) | Audio s | Warm RTF |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 8-bit | baseline | 18.62 | 9.01 | 9.61 | 9.61 | 5.53 | 1.739 |
| NF4 4-bit | baseline | 50.79 | 43.02 | 7.62 | 7.62 | 6.97 | 1.094 |
| FP8 8-bit | optimized | 92.60 | 91.04 | 1.54 | 1.54 | 5.29 | 0.292 |
| NF4 4-bit | optimized | 131.65 | 129.05 | 2.40 | 2.40 | 6.78 | 0.354 |

### Findings

- With the baseline profile, NF4 was faster warm (7.62s) than FP8 (9.61s)
  for this prompt, but took 43.02s to switch/load versus FP8's 9.01s.
- The optimized profile (`FISH_LAB_OPTIMIZATIONS=1` and upstream
  `FISH_LAB_COMPILE=1`) reduced warm FP8 time by about 84% and warm NF4 time by
  about 68%. This comes with a large first-use compile cost: 91.04s for FP8 and
  129.05s for NF4. It is therefore appropriate for persistent warm use, not
  short-lived one-shot synthesis.
- The benchmark's persistent supervisor and reference-cache design are held
  constant in both profiles. The comparison isolates the optional runtime
  settings and `--compile` experiment; it does not claim quantization alone
  caused the improvement.

## Results to publish

Replace the prototype table with a fresh run from the two JSON artifacts before
making public performance claims.

## Test controls

- Use the same driver, CUDA extra, repository revision, prompt, seed, and
  `--warm-runs` count for both profiles.
- Run one model at a time through the lab. Selecting another model intentionally
  unloads the previous worker; this is how a 24 GB RTX 4090 can test all models
  without holding every checkpoint in VRAM.
- Do not compare a cold result to a warm result. State whether each number is
  total wall/server time or engine-only time.
- Keep the generated JSON artifacts with the release notes; they are the source
  of truth for this table.
