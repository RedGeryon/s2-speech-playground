# S2 Speech Playground

An unofficial, local browser playground for comparing Fish Audio S2 Pro models
on Apple Silicon and NVIDIA CUDA. It is built for model testing: choose the
models to download, switch the active model from one local page, benchmark the
models installed on that computer, and generate long-form WAV safely.

**Built with Fish Audio.** This project is independent and is not affiliated
with or endorsed by Fish Audio. See [model provenance and licensing](MODEL_PROVENANCE.md).

## What it does

- Automatically offers Apple Silicon or NVIDIA/CUDA model choices during setup.
- Keeps one selected CUDA model resident until you deliberately switch models.
- Shows only models installed on the current machine and benchmarks that same
  set.
- Supports reference audio, saved local reference IDs, inline expressive tags,
  local benchmark-based generation estimates, long-form WAV joining, and
  browser-side playback/downloads.
- Binds the user interface to `127.0.0.1` by default and sends no telemetry.

## Install and run

Requirements: Git, [`uv`](https://docs.astral.sh/uv/), and either an Apple
Silicon Mac with Homebrew or Ubuntu/Linux with a supported NVIDIA CUDA driver.

> **Third-party model safety notice:** The official model and every community
> quantization/conversion are maintained by their respective upstream authors.
> This repository only references and downloads the sources you select; it does
> not independently audit or guarantee their safety, security, quality, or
> availability. Review the model card, runtime repository, pinned revision, and
> license in [MODEL_PROVENANCE.md](MODEL_PROVENANCE.md) before installing.

```bash
git clone <this-repository-url>
cd s2-speech-playground
bash scripts/install.sh
```

The installer prints the system it detected, checks the local project for each
compatible model already ready to use, and then presents only compatible
choices:

| Platform | Choices |
| --- | --- |
| Apple Silicon | `full` (base PyTorch/MPS), `mlx-8bit`, `mlx-4bit`, or `all` |
| Linux / NVIDIA CUDA | `full` (BF16), `cuda-8bit` (FP8), `cuda-4bit` (NF4), or `all` |

For a scripted installation, pass a comma-separated list:

```bash
bash scripts/install.sh --models mlx-8bit,mlx-4bit
# or, on NVIDIA CUDA
bash scripts/install.sh --models cuda-8bit,cuda-4bit
```

The interactive prompt accepts the same comma-separated list directly. For
example, `mlx-8bit,mlx-4bit` installs both Apple MLX options and
`cuda-8bit,cuda-4bit` installs both CUDA comparison options. Re-running setup
with another selection adds missing models; it does not remove an already-ready
model. Use [the uninstall command](#uninstall) to remove managed resources.

### What the installer installs

The installer is intentionally explicit about its operating-system detection:

- `Darwin:arm64` selects the Apple Silicon path. Other Macs are rejected.
- `Linux:*` selects the NVIDIA/CUDA path, then verifies `nvidia-smi` before it
  installs CUDA-related dependencies. A detected GPU name is printed.
- Other systems are rejected without downloading packages or models.

| Selected option | System packages / Python environment | Downloaded runtime and model |
| --- | --- | --- |
| Apple, any selection | Installs missing Homebrew packages: `ffmpeg`, `sox`, `portaudio`; uses `uv` and Python 3.12/3.13 as needed | Only the selected model source below |
| Apple `full` | Upstream Fish Speech dependencies from its pinned `uv.lock` | Official `fishaudio/s2-pro` plus pinned `fishaudio/fish-speech` source |
| Apple `mlx-8bit` | `.mlx-speech-venv` synchronized from the committed `requirements-mlx.lock` | `appautomaton/fishaudio-s2-pro-8bit-mlx` and its matching codec |
| Apple `mlx-4bit` | Reuses the same `.mlx-speech-venv` and verified codec runtime | `majentik/fishaudio-s2-pro-MLX-4bit`; it also installs the required MLX 8-bit package/codec if absent |
| Linux, any selection | Ubuntu `apt` packages: `build-essential`, `curl`, `ffmpeg`, `git`, `libasound2-dev`, `libsox-dev`, `portaudio19-dev`, `python3-dev`; `uv` Python 3.12 | Only the selected model source below |
| Linux `full`, `cuda-8bit`, `cuda-4bit` | Each selected pinned upstream runtime is installed through its own `uv.lock` with the selected CUDA extra | Respectively: official BF16, community FP8, or community NF4 model/runtime source |

No model is included in this Git repository. Each downloaded source and model
is pinned to a revision recorded in [MODEL_PROVENANCE.md](MODEL_PROVENANCE.md);
the Apple MLX runtime is pinned in `requirements-mlx.lock`. Review those files
and the upstream sources before selecting an option.

Start the local lab:

```bash
# Apple Silicon
bash scripts/start.sh

# Linux / NVIDIA CUDA
bash scripts/start-cuda.sh
```

Open <http://127.0.0.1:8765>. The page displays only installed local models.
On CUDA, the first generation loads the selected model; it remains active until
you select a different model. On a Mac with only MLX models installed,
`scripts/start.sh` automatically uses MLX-only mode.

## Using the playground

Choose a model, write a script, then generate. Square-bracket directions such
as `[whisper]`, `[excited]`, and `[professional broadcast tone]` guide delivery
but are probabilistic—not deterministic speaker selectors. Use a consented
reference clip plus its exact transcript to anchor a particular voice.

For a script likely to exceed one generation's token limit, enable **Long-form
WAV**. It splits at sentence boundaries, keeps the selected compatible model
warm, and joins the complete chunks into one WAV file. The page warns before a
single request is likely to truncate.

Use **Run benchmark** after installation. It runs each installed, compatible
model with one cold load/switch and three warm short generations, stores the
result locally in `benchmarks/results/`, and uses it for the generation estimate
and elapsed-time display. Results stay on the machine.

## Reference benchmark profiles

These are prototype reference figures, not guarantees. Re-run the benchmark on
your own hardware; driver, revisions, model load state, reference audio, and
compile settings materially affect results.

For a complete record of every retained, optional, rejected, and deferred
performance experiment—including scope and trade-offs—read
[OPTIMIZATIONS.md](OPTIMIZATIONS.md). No model weights are modified by these
runtime changes.

### NVIDIA RTX 4090 / CUDA, quantized S2 Pro

Each value is the mean of three warm seeded runs on a roughly five-second WAV;
cold switching/loading is shown separately. See [the full CUDA methodology and
experiment record](benchmarks/RESULTS_CUDA.md).

| Model | Profile | Warm total | Audio | Warm RTF | Cold switch |
| --- | --- | ---: | ---: | ---: | ---: |
| FP8 8-bit | baseline | 9.61 s | 5.53 s | 1.739 | 9.01 s |
| NF4 4-bit | baseline | 7.62 s | 6.97 s | 1.094 | 43.02 s |
| FP8 8-bit | optimized | 1.54 s | 5.29 s | 0.292 | 91.04 s |
| NF4 4-bit | optimized | 2.40 s | 6.78 s | 0.354 | 129.05 s |

The optimized profile enables the retained CUDA allocation/module-loading
settings and the upstream compile option. Its first-use compile cost is large,
so it is appropriate for sustained warm testing rather than one-shot output.

### Apple Silicon / MLX

The retained Apple reference is an M5 Pro MLX 4-bit profile: two warm
no-reference runs averaged **1.64 s** for **1.811 s** of WAV (RTF about
**0.906**). Run **Run benchmark** after installing your selected Mac models;
the resulting local figures should become the next public Apple hardware-profile
table before release.

## Uninstall

Run `bash scripts/uninstall.sh` to preview the managed models, environments,
runtime source clones, logs, and caches it can remove. It preserves references,
generated audio, and local benchmark history by default; use its explicit
options only after reviewing the printed paths.

## Security and responsible use

Keep the lab local, do not commit generated models or private audio, and use
only reference voices you have permission to use. See [SECURITY.md](SECURITY.md)
for the network boundary and private reporting path.

## Credits and licensing

This is an MIT-licensed wrapper/UI only. Fish Audio S2 Pro, model weights, and
upstream code use the Fish Audio Research License and may have different terms,
including commercial-use restrictions. Read [NOTICE](NOTICE),
[MODEL_PROVENANCE.md](MODEL_PROVENANCE.md), and the selected Hugging Face model
card before using a model.
