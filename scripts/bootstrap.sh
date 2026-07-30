#!/usr/bin/env bash
set -euo pipefail

lab_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fish_dir="$lab_dir/vendor/fish-speech"
checkpoint_dir="$lab_dir/checkpoints/s2-pro"
fish_speech_revision="e5e292632cb11e7a27b2b7487f58f612bc101e13"
s2_pro_revision="1de9996b6be38b745688de084d87a5633f714e4e"
selected_models="${FISH_LAB_MODELS:-}"

usage() {
  cat <<'EOF'
Usage: bash scripts/install.sh [--models LIST]

Download one or more comma-separated models:
  full       Official Fish S2 Pro (PyTorch/MPS)
  mlx-8bit   Self-contained MLX S2 8-bit model and matching codec
  mlx-4bit   MLX S2 4-bit text model (uses the 8-bit package's matching codec)
  all        All three models

Examples:
  bash scripts/install.sh --models full
  bash scripts/install.sh --models mlx-8bit,mlx-4bit
EOF
}

choose_models_interactively() {
  echo "Choose one or more Apple Silicon models to install:"
  echo "  full       S2 Pro base model (PyTorch / MPS)"
  echo "  mlx-8bit   S2 Pro MLX 8-bit"
  echo "  mlx-4bit   S2 Pro MLX 4-bit (also installs the required MLX codec package)"
  echo "  all        Every Apple option"
  printf "Models (for example: mlx-8bit,mlx-4bit): "
  read -r selected_models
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
    echo "No model selection was supplied. Use --models full, mlx-8bit, mlx-4bit, or all." >&2
    exit 2
  fi
}
[ -n "$selected_models" ] || { echo "Choose at least one model." >&2; exit 2; }
if [ "$selected_models" = "all" ]; then
  selected_models="full,mlx-8bit,mlx-4bit"
fi

want_full=0
want_mlx_8bit=0
want_mlx_4bit=0
original_ifs="$IFS"
IFS=',' read -r -a requested_models <<< "$selected_models"
IFS="$original_ifs"
for model in "${requested_models[@]}"; do
  case "$model" in
    full) want_full=1 ;;
    mlx-8bit) want_mlx_8bit=1 ;;
    mlx-4bit) want_mlx_4bit=1 ;;
    *) echo "Unknown model: $model" >&2; usage >&2; exit 2 ;;
  esac
done

# The 4-bit text weights use the verified codec shipped with the 8-bit S2
# conversion. Selecting 4-bit therefore installs that small required runtime
# dependency too, even when it was not named explicitly.
if [ "$want_mlx_4bit" -eq 1 ]; then
  want_mlx_8bit=1
fi

if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is required to install audio dependencies. Install it, then rerun this script."
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required. Install uv, then rerun this script."
  exit 1
fi

for dependency in ffmpeg sox portaudio; do
  if ! brew list --versions "$dependency" >/dev/null 2>&1; then
    brew install "$dependency"
  fi
done

uv python install 3.12

mkdir -p "$lab_dir/vendor" "$lab_dir/checkpoints" "$lab_dir/runtime"

if [ "$want_full" -eq 1 ]; then
  checkout_source "$fish_dir" "https://github.com/fishaudio/fish-speech.git" "$fish_speech_revision"

  (
    cd "$fish_dir"
    env -u VIRTUAL_ENV uv sync --python 3.12
  )

  download_model "fishaudio/s2-pro" "$s2_pro_revision" "$checkpoint_dir" "codec.pth"
fi

[ "$want_mlx_8bit" -eq 0 ] || bash "$lab_dir/scripts/bootstrap-mlx-speech.sh"
[ "$want_mlx_4bit" -eq 0 ] || bash "$lab_dir/scripts/bootstrap-mlx.sh"

echo
echo "Requested models are ready. Start Fish Speech Lab with:"
echo "  bash scripts/start.sh"
