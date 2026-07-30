#!/usr/bin/env bash
set -euo pipefail

lab_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runtime_dir="$lab_dir/runtime"
lab_port="${FISH_LAB_PORT:-8765}"
lab_host="127.0.0.1"
fish_port="${FISH_SPEECH_PORT:-8080}"

if [ "$(uname -s)" != "Linux" ]; then
  echo "This launcher is for Ubuntu/Linux CUDA. On macOS, use scripts/start.sh." >&2
  exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA's driver is not available. CUDA inference cannot start." >&2
  exit 1
fi

# The bridge discovers every checkpoint prepared by bootstrap-ubuntu-cuda.sh.
# It deliberately starts no model here: the first request loads the selected
# model and it then remains in GPU memory until a different model is selected.
if [ ! -f "$lab_dir/checkpoints/s2-pro/codec.pth" ] \
  && [ ! -f "$lab_dir/checkpoints/s2-pro-fp8/codec.pth" ] \
  && [ ! -f "$lab_dir/checkpoints/s2-pro-nf4/codec.pth" ]; then
  echo "No CUDA model is prepared. Run scripts/bootstrap-ubuntu-cuda.sh first." >&2
  exit 1
fi

mkdir -p "$runtime_dir/torchinductor"
export FISH_LAB_PLATFORM="cuda"
export FISH_LAB_CUDA_HOST="$lab_host"
export FISH_LAB_CUDA_PORT="$fish_port"
export FISH_LAB_CUDA_DEVICE="${FISH_LAB_CUDA_DEVICE:-0}"
export FISH_LAB_CUDA_EXTRA="${FISH_LAB_CUDA_EXTRA:-cu128}"
export FISH_LAB_COMPILE="${FISH_LAB_COMPILE:-0}"
export FISH_LAB_HALF="${FISH_LAB_HALF:-0}"
export FISH_LAB_OPTIMIZATIONS="${FISH_LAB_OPTIMIZATIONS:-0}"
export TORCHINDUCTOR_CACHE_DIR="$runtime_dir/torchinductor"

echo "Fish Speech Labs test is ready at http://$lab_host:$lab_port"
echo "Select any downloaded CUDA model in the browser. It loads on its first generation and stays loaded until you switch models."
if [ "$FISH_LAB_COMPILE" = "1" ]; then
  echo "torch.compile experiment is enabled; each model's first generation will include compilation time."
fi
exec python3 "$lab_dir/server.py" --host "$lab_host" --port "$lab_port"
