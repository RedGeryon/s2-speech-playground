#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: bash scripts/install.sh [--models LIST]

Installs only models compatible with this computer:
  Apple Silicon: full, mlx-8bit, mlx-4bit, all
  Linux/NVIDIA CUDA: full, cuda-8bit, cuda-4bit, all

Use a comma-separated list to choose several options, for example:
  --models mlx-8bit,mlx-4bit
  --models cuda-8bit,cuda-4bit

Without --models, an interactive platform-specific prompt asks directly for a
single model name, a comma-separated list, or `all`.
EOF
}

status() {
  local label="$1"
  shift
  if "$@"; then
    printf '  [ready]   %s\n' "$label"
  else
    printf '  [missing] %s\n' "$label"
  fi
}

apple_status() {
  echo "Detected system: Apple Silicon macOS ($(uname -m))."
  echo "Compatible model installs already present:"
  status "full — S2 Pro base model (PyTorch / MPS)" test -d "$project_dir/vendor/fish-speech/.git" -a -f "$project_dir/checkpoints/s2-pro/codec.pth"
  status "mlx-8bit — S2 Pro MLX 8-bit with matching codec" test -x "$project_dir/.mlx-speech-venv/bin/python" -a -f "$project_dir/checkpoints/s2-pro-mlx-8bit/model.safetensors" -a -f "$project_dir/checkpoints/s2-pro-mlx-8bit/codec-mlx/model.safetensors"
  status "mlx-4bit — S2 Pro MLX 4-bit text model" test -f "$project_dir/checkpoints/s2-pro-mlx-4bit/config.json"
}

cuda_status() {
  echo "Detected system: Linux ($(uname -m))."
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA driver detected: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)."
  else
    echo "NVIDIA driver was not detected; setup will stop before installing CUDA dependencies."
  fi
  echo "Compatible model installs already present:"
  status "full — S2 Pro base model (BF16)" test -d "$project_dir/vendor/fish-speech/.git" -a -f "$project_dir/checkpoints/s2-pro/codec.pth"
  status "cuda-8bit — S2 Pro FP8" test -d "$project_dir/vendor/comfyui-fish-audio-s2/.git" -a -f "$project_dir/checkpoints/s2-pro-fp8/codec.pth"
  status "cuda-4bit — S2 Pro NF4" test -d "$project_dir/vendor/fish-speech-nf4/.git" -a -f "$project_dir/checkpoints/s2-pro-nf4/codec.pth"
}

case "${1:-}" in
  --help|-h) usage; exit 0 ;;
esac

cat <<'EOF'
Security notice: this Playground downloads models and runtime code maintained by
third parties, including community quantizations and conversions. Review each
model card, repository, revision, and license in MODEL_PROVENANCE.md before
installing. You are responsible for your due diligence; this project references
these sources but does not audit or guarantee their safety.

EOF

case "$(uname -s):$(uname -m)" in
  Darwin:arm64)
    apple_status
    exec bash "$project_dir/scripts/bootstrap.sh" "$@"
    ;;
  Linux:*)
    cuda_status
    exec bash "$project_dir/scripts/bootstrap-ubuntu-cuda.sh" "$@"
    ;;
  *)
    echo "S2 Speech Playground supports Apple Silicon Macs and Linux with NVIDIA CUDA." >&2
    exit 1
    ;;
esac
