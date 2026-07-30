#!/usr/bin/env bash
set -euo pipefail

lab_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fish_dir="$lab_dir/vendor/fish-speech"
checkpoint_dir="$lab_dir/checkpoints/s2-pro"
runtime_dir="$lab_dir/runtime"
fish_port="${FISH_SPEECH_PORT:-8080}"
mlx_speech_port="${FISH_MLX_SPEECH_PORT:-8082}"
lab_port="${FISH_LAB_PORT:-8765}"
lab_mode="${FISH_LAB_MODE:-all}"
mlx_optimizations="${FISH_LAB_MLX_OPTIMIZATIONS:-1}"
mlx_speech_venv="$lab_dir/.mlx-speech-venv"
mlx_speech_model="$lab_dir/checkpoints/s2-pro-mlx-8bit"
mlx_4bit_model="$lab_dir/checkpoints/s2-pro-mlx-4bit"
full_model_installed=0
mlx_8bit_installed=0

if [ -d "$fish_dir/.git" ] && [ -f "$checkpoint_dir/codec.pth" ]; then
  full_model_installed=1
fi
if [ -x "$mlx_speech_venv/bin/python" ] && [ -f "$mlx_speech_model/model.safetensors" ] && [ -f "$mlx_speech_model/codec-mlx/model.safetensors" ]; then
  mlx_8bit_installed=1
fi

if [ "$lab_mode" != "all" ] && [ "$lab_mode" != "mlx" ]; then
  echo "FISH_LAB_MODE must be 'all' or 'mlx'."
  exit 1
fi

if [ "$mlx_optimizations" != "0" ] && [ "$mlx_optimizations" != "1" ]; then
  echo "FISH_LAB_MLX_OPTIMIZATIONS must be '0' or '1'."
  exit 1
fi

export FISH_LAB_MLX_OPTIMIZATIONS="$mlx_optimizations"

if [ "$lab_mode" = "all" ] && [ "$full_model_installed" -eq 0 ]; then
  if [ "$mlx_8bit_installed" -eq 1 ]; then
    lab_mode="mlx"
    echo "The S2 Pro base model is not installed; starting the installed MLX model(s) only."
  else
    echo "No Apple model is prepared yet. Run scripts/install.sh first."
    exit 1
  fi
fi

if [ "$lab_mode" = "mlx" ] && [ "$mlx_8bit_installed" -eq 0 ]; then
  echo "No MLX model is prepared yet. Run scripts/install.sh --models mlx-8bit or mlx-4bit first."
  exit 1
fi

mkdir -p "$runtime_dir"

fish_pid=""
mlx_speech_pid=""

if [ "$lab_mode" = "all" ]; then
  (
    cd "$fish_dir"
    exec env -u VIRTUAL_ENV uv run --python 3.12 python tools/api_server.py \
      --llama-checkpoint-path "$checkpoint_dir" \
      --decoder-checkpoint-path "$checkpoint_dir/codec.pth" \
      --listen "127.0.0.1:$fish_port"
  ) >"$runtime_dir/fish-speech.log" 2>&1 &
  fish_pid=$!
fi

if [ "$mlx_8bit_installed" -eq 1 ]; then
  for attempt in 1 2 3; do
    FISH_MLX_8BIT_MODEL_PATH="$mlx_speech_model" \
      FISH_MLX_4BIT_MODEL_PATH="$mlx_4bit_model" \
      FISH_MLX_CODEC_PATH="$mlx_speech_model/codec-mlx" \
      "$mlx_speech_venv/bin/python" "$lab_dir/mlx_speech_server.py" \
      --host 127.0.0.1 --port "$mlx_speech_port" \
      >"$runtime_dir/mlx-speech.log" 2>&1 &
    mlx_speech_pid=$!
    sleep 1
    if curl --fail --silent --max-time 2 "http://127.0.0.1:$mlx_speech_port/v1/health" >/dev/null; then
      echo "MLX S2 8-bit and any installed 4-bit model are available. Its log is at $runtime_dir/mlx-speech.log"
      break
    fi
    kill "$mlx_speech_pid" 2>/dev/null || true
    wait "$mlx_speech_pid" 2>/dev/null || true
    mlx_speech_pid=""
    if [ "$attempt" = "3" ]; then
      echo "MLX adapter did not start. Check $runtime_dir/mlx-speech.log"
    fi
  done
else
  echo "MLX S2 8-bit is optional. Run scripts/bootstrap-mlx-speech.sh to add it."
fi

cleanup() {
  if [ -n "$fish_pid" ]; then
    kill "$fish_pid" 2>/dev/null || true
  fi
  if [ -n "$mlx_speech_pid" ]; then
    kill "$mlx_speech_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

export FISH_SPEECH_URL="http://127.0.0.1:$fish_port/v1/tts"
export FISH_SPEECH_HEALTH_URL="http://127.0.0.1:$fish_port/v1/health"
export FISH_SPEECH_REFERENCE_DIR="$lab_dir/references"
export FISH_MLX_SPEECH_URL="http://127.0.0.1:$mlx_speech_port/v1/tts"
export FISH_MLX_SPEECH_HEALTH_URL="http://127.0.0.1:$mlx_speech_port/v1/health"
export FISH_LAB_MODE="$lab_mode"
export FISH_LAB_PLATFORM="apple"
export FISH_LAB_CUDA_MODEL_NAME="S2 Pro PyTorch / MPS"
export FISH_LAB_PYTORCH_INSTALLED="$full_model_installed"

if [ "$lab_mode" = "all" ]; then
  echo "Fish Speech is loading. Its log is at $runtime_dir/fish-speech.log"
else
  echo "MLX-only mode keeps the full MPS model out of memory for the fastest MLX runs."
fi
if [ "$mlx_optimizations" = "1" ]; then
  echo "MLX optimized profile is enabled (cached AR compile and grow-on-demand KV cache)."
else
  echo "MLX baseline profile is enabled (upstream AR compile and full KV allocation per request)."
fi
echo "Open http://127.0.0.1:$lab_port"
python3 "$lab_dir/server.py" --host 127.0.0.1 --port "$lab_port"
