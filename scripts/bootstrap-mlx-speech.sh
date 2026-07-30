#!/usr/bin/env bash
set -euo pipefail

lab_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
venv_dir="$lab_dir/.mlx-speech-venv"
model_dir="$lab_dir/checkpoints/s2-pro-mlx-8bit"
model_revision="29ab46393de21f696a82050d8594a677a5797f7e"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "The MLX S2 model is only supported on an Apple Silicon Mac."
  exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required. Install it, then rerun this script."
  exit 1
fi

uv python install 3.13
uv venv --python 3.13 "$venv_dir"
uv pip sync --python "$venv_dir/bin/python" "$lab_dir/requirements-mlx.lock"

mkdir -p "$lab_dir/checkpoints"
if [ ! -f "$model_dir/model.safetensors" ] || [ ! -f "$model_dir/codec-mlx/model.safetensors" ] || [ ! -f "$model_dir/.s2-speech-playground-revision" ] || [ "$(<"$model_dir/.s2-speech-playground-revision")" != "$model_revision" ]; then
  FISH_MLX_SPEECH_MODEL_DIR="$model_dir" FISH_MLX_SPEECH_MODEL_REVISION="$model_revision" "$venv_dir/bin/python" -c \
    'import os; from huggingface_hub import snapshot_download; snapshot_download("appautomaton/fishaudio-s2-pro-8bit-mlx", revision=os.environ["FISH_MLX_SPEECH_MODEL_REVISION"], local_dir=os.environ["FISH_MLX_SPEECH_MODEL_DIR"])'
  printf '%s\n' "$model_revision" > "$model_dir/.s2-speech-playground-revision"
fi

echo "MLX S2 8-bit with its matching codec is ready. Restart scripts/start.sh, then select it in the lab."
