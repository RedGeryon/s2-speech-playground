#!/usr/bin/env bash
set -euo pipefail

lab_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
venv_dir="$lab_dir/.mlx-speech-venv"
model_dir="$lab_dir/checkpoints/s2-pro-mlx-4bit"
model_revision="dda28aa6e33fe946826792e3feb643e9c463b75f"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "The MLX model is only supported on an Apple Silicon Mac."
  exit 1
fi
if [ ! -x "$venv_dir/bin/python" ]; then
  echo "The 4-bit model uses the MLX 8-bit package's verified codec and runtime. Preparing that shared runtime first."
  bash "$lab_dir/scripts/bootstrap-mlx-speech.sh"
fi

mkdir -p "$lab_dir/checkpoints"
if [ ! -f "$model_dir/config.json" ] || [ ! -f "$model_dir/.s2-speech-playground-revision" ] || [ "$(<"$model_dir/.s2-speech-playground-revision")" != "$model_revision" ]; then
  FISH_MLX_MODEL_DIR="$model_dir" FISH_MLX_MODEL_REVISION="$model_revision" "$venv_dir/bin/python" -c \
    'import os; from huggingface_hub import snapshot_download; snapshot_download("majentik/fishaudio-s2-pro-MLX-4bit", revision=os.environ["FISH_MLX_MODEL_REVISION"], local_dir=os.environ["FISH_MLX_MODEL_DIR"])'
  printf '%s\n' "$model_revision" > "$model_dir/.s2-speech-playground-revision"
fi

echo "MLX 4-bit text weights are ready with the shared verified S2 codec. Restart scripts/start.sh, then select the 4-bit option in the lab."
