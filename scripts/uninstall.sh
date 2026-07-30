#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
execute=0
assume_yes=0
remove_models=0
remove_runtime=0
remove_references=0
remove_benchmarks=0
selection_was_explicit=0

usage() {
  cat <<'EOF'
Usage: bash scripts/uninstall.sh [OPTIONS]

Preview is the default: no files are deleted until --execute is supplied.

Selection options:
  --models       Downloaded checkpoints
  --runtime      Downloaded upstream code, virtual environments, and logs
  --references   Saved local reference clips and transcripts
  --benchmarks   Local benchmark result files
  --all          Every managed category above

Execution options:
  --execute      Delete the selected paths after confirmation
  --yes          Do not ask for the final confirmation (requires --execute)
  --help         Show this help

With no selection options, the preview/execution covers --models and --runtime.
References and benchmark results are preserved unless explicitly selected.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --models) remove_models=1; selection_was_explicit=1 ;;
    --runtime) remove_runtime=1; selection_was_explicit=1 ;;
    --references) remove_references=1; selection_was_explicit=1 ;;
    --benchmarks) remove_benchmarks=1; selection_was_explicit=1 ;;
    --all) remove_models=1; remove_runtime=1; remove_references=1; remove_benchmarks=1; selection_was_explicit=1 ;;
    --execute) execute=1 ;;
    --yes) assume_yes=1 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if [ "$selection_was_explicit" -eq 0 ]; then
  remove_models=1
  remove_runtime=1
fi
if [ "$assume_yes" -eq 1 ] && [ "$execute" -eq 0 ]; then
  echo "--yes requires --execute." >&2
  exit 2
fi

targets=()
labels=()
add_target() {
  local label="$1"
  local path="$2"
  [ -e "$path" ] || return 0
  targets+=("$path")
  labels+=("$label")
}

if [ "$remove_models" -eq 1 ]; then
  add_target "downloaded model checkpoints" "$project_dir/checkpoints"
fi
if [ "$remove_runtime" -eq 1 ]; then
  add_target "downloaded upstream runtime code" "$project_dir/vendor"
  add_target "Apple MLX virtual environment" "$project_dir/.mlx-venv"
  add_target "Apple MLX Speech virtual environment" "$project_dir/.mlx-speech-venv"
  add_target "runtime logs and compiler cache" "$project_dir/runtime"
fi
if [ "$remove_references" -eq 1 ]; then
  add_target "saved reference clips and transcripts" "$project_dir/references"
fi
if [ "$remove_benchmarks" -eq 1 ]; then
  add_target "local benchmark results" "$project_dir/benchmarks/results"
fi

echo "S2 Speech Playground cleanup preview"
echo "Project: $project_dir"
if [ "${#targets[@]}" -eq 0 ]; then
  echo "Nothing in the selected categories exists locally."
  exit 0
fi

for index in "${!targets[@]}"; do
  size="$(du -sh "${targets[$index]}" 2>/dev/null | cut -f1 || true)"
  printf '%s: %s (%s)\n' "${labels[$index]}" "${targets[$index]}" "${size:-size unavailable}"
done

if [ "$execute" -eq 0 ]; then
  echo
  echo "Preview only: no files were removed. Re-run with --execute after reviewing these paths."
  exit 0
fi

if [ "$assume_yes" -eq 0 ]; then
  printf "Type REMOVE to delete the listed paths: "
  read -r confirmation
  if [ "$confirmation" != "REMOVE" ]; then
    echo "Cleanup cancelled; no files were removed."
    exit 0
  fi
fi

for target in "${targets[@]}"; do
  rm -rf -- "$target"
done
echo "Selected Playground resources were removed. Generated browser downloads outside this project were not touched."
