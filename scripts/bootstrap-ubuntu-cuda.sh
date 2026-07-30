#!/usr/bin/env bash
set -euo pipefail

lab_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fish_dir="$lab_dir/vendor/fish-speech"
fp8_dir="$lab_dir/vendor/comfyui-fish-audio-s2"
nf4_dir="$lab_dir/vendor/fish-speech-nf4"
checkpoint_dir="$lab_dir/checkpoints/s2-pro"
fp8_checkpoint_dir="$lab_dir/checkpoints/s2-pro-fp8"
nf4_checkpoint_dir="$lab_dir/checkpoints/s2-pro-nf4"
cuda_extra="${FISH_LAB_CUDA_EXTRA:-cu128}"
selected_models="${FISH_LAB_MODELS:-}"
fish_speech_revision="e5e292632cb11e7a27b2b7487f58f612bc101e13"
fp8_runtime_revision="521f33fe79c081da314dc905ce399c62edb24749"
nf4_runtime_revision="fc4e1e24ff3b8d7d28fdd66e6789f23acb63c5bb"
s2_pro_revision="1de9996b6be38b745688de084d87a5633f714e4e"
fp8_model_revision="f4639232dd9081b8f9327fca20af73c272a207c7"
nf4_model_revision="0798beea73840e88718dd03ab838d56a3e31356c"

usage() {
  cat <<'EOF'
Usage: bash scripts/install.sh [--models LIST]

Download one or more comma-separated CUDA models:
  full          Official Fish S2 Pro (BF16)
  cuda-8bit     S2 Pro FP8, optimized for Ada/RTX 4090-class CUDA GPUs
  cuda-4bit     S2 Pro NF4, lower-VRAM bitsandbytes comparison model
  all           All three CUDA models

Examples:
  bash scripts/install.sh --models full
  bash scripts/install.sh --models cuda-8bit,cuda-4bit
EOF
}

choose_models_interactively() {
  echo "Choose one or more NVIDIA/CUDA models to install:"
  echo "  full         S2 Pro base model (BF16)"
  echo "  cuda-8bit    S2 Pro FP8 (CUDA 8-bit)"
  echo "  cuda-4bit    S2 Pro NF4 (CUDA 4-bit)"
  echo "  all          Every CUDA option"
  printf "Models (for example: cuda-8bit,cuda-4bit): "
  read -r selected_models
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --models)
      [ "$#" -ge 2 ] || { echo "--models needs a value." >&2; exit 2; }
      selected_models="$2"
      shift 2
      ;;
    --models=*) selected_models="${1#--models=}"; shift ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[ -n "$selected_models" ] || {
  if [ -t 0 ]; then
    choose_models_interactively
  else
    echo "No model selection was supplied. Use --models full, cuda-8bit, cuda-4bit, or all." >&2
    exit 2
  fi
}
[ -n "$selected_models" ] || { echo "Choose at least one model." >&2; exit 2; }
if [ "$selected_models" = "all" ]; then
  selected_models="full,cuda-8bit,cuda-4bit"
fi

want_full=0
want_cuda_8bit=0
want_cuda_4bit=0
original_ifs="$IFS"
IFS=',' read -r -a requested_models <<< "$selected_models"
IFS="$original_ifs"
for model in "${requested_models[@]}"; do
  case "$model" in
    full) want_full=1 ;;
    cuda-8bit|cuda-fp8) want_cuda_8bit=1 ;;
    cuda-4bit|cuda-nf4) want_cuda_4bit=1 ;;
    *) echo "Unknown CUDA model: $model" >&2; usage >&2; exit 2 ;;
  esac
done

if [ "$(uname -s)" != "Linux" ]; then
  echo "This setup script is for Ubuntu/Linux. Use scripts/bootstrap.sh on macOS."
  exit 1
fi

case "$cuda_extra" in
  cu126|cu128|cu129) ;;
  *)
    echo "FISH_LAB_CUDA_EXTRA must be cu126, cu128, or cu129 (received: $cuda_extra)."
    exit 1
    ;;
esac

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA's driver is not available. Install a current NVIDIA driver for the RTX 4090, reboot, and rerun this script."
  exit 1
fi

if ! nvidia-smi --query-gpu=name --format=csv,noheader | grep -qi "4090"; then
  echo "No RTX 4090 was detected. Continuing is possible, but Fish S2 Pro requires at least 24 GB of VRAM."
fi

if [ "${FISH_LAB_SKIP_APT:-0}" = "1" ]; then
  echo "Skipping Ubuntu package installation because FISH_LAB_SKIP_APT=1."
else
  if ! command -v apt-get >/dev/null 2>&1; then
    echo "Ubuntu's apt package manager is required to install audio prerequisites."
    exit 1
  fi

  if ! command -v sudo >/dev/null 2>&1; then
    echo "sudo is required to install the Ubuntu audio prerequisites."
    exit 1
  fi

  sudo apt-get update
  sudo apt-get install -y \
    build-essential \
    curl \
    ffmpeg \
    git \
    libasound2-dev \
    libsox-dev \
    portaudio19-dev \
    python3-dev
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh"
  echo "Open a new shell afterwards, then rerun this script."
  exit 1
fi

uv python install 3.12

mkdir -p "$lab_dir/vendor" "$lab_dir/checkpoints" "$lab_dir/runtime"

check_cuda() {
  local source_dir="$1"
  shift
  (
    cd "$source_dir"
    env -u VIRTUAL_ENV uv run --python 3.12 "$@" python -c '
import torch
assert torch.cuda.is_available(), "PyTorch cannot access CUDA. Check the NVIDIA driver and CUDA wheel selection."
major, minor = torch.cuda.get_device_capability(0)
assert (major, minor) >= (8, 0), f"Expected an Ampere-or-newer GPU, found compute capability {major}.{minor}"
print(f"CUDA ready: {torch.cuda.get_device_name(0)} ({torch.version.cuda})")
'
  )
}

checkout_source() {
  local destination="$1"
  local source_url="$2"
  local revision="$3"
  if [ -d "$destination/.git" ]; then
    if [ "$(git -C "$destination" rev-parse HEAD)" = "$revision" ]; then
      return 0
    fi
    if ! git -C "$destination" diff --quiet || ! git -C "$destination" diff --cached --quiet; then
      echo "Refusing to replace modified runtime source at $destination." >&2
      exit 1
    fi
    git -C "$destination" fetch --depth 1 origin "$revision"
    git -C "$destination" checkout --detach FETCH_HEAD
    return 0
  fi
  git init "$destination"
  git -C "$destination" remote add origin "$source_url"
  git -C "$destination" fetch --depth 1 origin "$revision"
  git -C "$destination" checkout --detach FETCH_HEAD
}

download_model() {
  local repo_id="$1"
  local revision="$2"
  local destination="$3"
  local required_file="$4"
  local marker="$destination/.s2-speech-playground-revision"
  if [ ! -f "$destination/$required_file" ] || [ ! -f "$marker" ] || [ "$(<"$marker")" != "$revision" ]; then
    env -u VIRTUAL_ENV FISH_LAB_CHECKPOINT_DIR="$destination" FISH_LAB_MODEL_REPO="$repo_id" FISH_LAB_MODEL_REVISION="$revision" \
      uv run --python 3.12 --with 'huggingface_hub[hf_xet]' python -c \
      'import os; from huggingface_hub import snapshot_download; snapshot_download(os.environ["FISH_LAB_MODEL_REPO"], revision=os.environ["FISH_LAB_MODEL_REVISION"], local_dir=os.environ["FISH_LAB_CHECKPOINT_DIR"])'
    printf '%s\n' "$revision" > "$marker"
  fi
}

repair_nf4_tokenizer() {
  # The community NF4 export's tokenizer_config names a Transformers backend
  # that does not exist in the CUDA runtime. Its tokenizer.json is compatible
  # with the official S2 Pro config, so retain the quantized weights and replace
  # only that incompatible metadata file from the original Hugging Face model.
  local destination="$1"
  if grep -q '"tokenizer_class": "TokenizersBackend"' "$destination/tokenizer_config.json"; then
    env -u VIRTUAL_ENV FISH_LAB_CHECKPOINT_DIR="$destination" \
      uv run --python 3.12 --with 'huggingface_hub[hf_xet]' python -c \
      'import os; from huggingface_hub import hf_hub_download; hf_hub_download("fishaudio/s2-pro", filename="tokenizer_config.json", local_dir=os.environ["FISH_LAB_CHECKPOINT_DIR"], force_download=True)'
  fi
}

if [ "$want_full" -eq 1 ]; then
  checkout_source "$fish_dir" "https://github.com/fishaudio/fish-speech.git" "$fish_speech_revision"
  (
    cd "$fish_dir"
    env -u VIRTUAL_ENV uv sync --python 3.12 --extra "$cuda_extra"
  )
  check_cuda "$fish_dir" --extra "$cuda_extra"
  download_model "fishaudio/s2-pro" "$s2_pro_revision" "$checkpoint_dir" "codec.pth"
fi

if [ "$want_cuda_8bit" -eq 1 ]; then
  checkout_source "$fp8_dir" "https://github.com/Saganaki22/ComfyUI-FishAudioS2.git" "$fp8_runtime_revision"
  (
    cd "$fp8_dir/fish_speech_src"
    env -u VIRTUAL_ENV uv sync --python 3.12 --extra "$cuda_extra"
  )
  python3 "$lab_dir/scripts/patch-fp8-runtime.py" "$fp8_dir/fish_speech_src"
  check_cuda "$fp8_dir/fish_speech_src" --extra "$cuda_extra"
  download_model "drbaph/s2-pro-fp8" "$fp8_model_revision" "$fp8_checkpoint_dir" "codec.pth"
fi

if [ "$want_cuda_4bit" -eq 1 ]; then
  checkout_source "$nf4_dir" "https://github.com/groxaxo/fish-speech-int4-patch.git" "$nf4_runtime_revision"
  (
    cd "$nf4_dir"
    env -u VIRTUAL_ENV uv sync --python 3.12 --extra "$cuda_extra" --extra bnb
  )
  check_cuda "$nf4_dir" --extra "$cuda_extra" --extra bnb
  download_model "groxaxo/s2-pro-BnB-4Bits" "$nf4_model_revision" "$nf4_checkpoint_dir" "codec.pth"
  repair_nf4_tokenizer "$nf4_checkpoint_dir"
fi

echo
echo "Requested CUDA models are ready. Start Fish Speech Lab with:"
echo "  bash scripts/start-cuda.sh"
echo "Choose a downloaded model in the browser; it stays loaded until you select another one."
