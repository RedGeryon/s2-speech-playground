#!/usr/bin/env python3
"""Make the FP8 companion server accept its current worker return type."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: patch-fp8-runtime.py PATH_TO_FISH_SPEECH_SOURCE")

    path = Path(sys.argv[1]) / "tools" / "server" / "model_manager.py"
    source = path.read_text(encoding="utf-8")
    replacement = """        if mode == \"tts\":
            queue_or_handle = launch_thread_safe_queue(
                checkpoint_path=checkpoint_path,
                device=device,
                precision=precision,
                compile=compile,
            )
            # Current ComfyUI-FishAudioS2 returns ``(queue, worker_thread)``;
            # older releases returned the queue directly.
            self.llama_queue = (
                queue_or_handle[0] if isinstance(queue_or_handle, tuple) else queue_or_handle
            )
"""
    original = """        if mode == \"tts\":
            self.llama_queue = launch_thread_safe_queue(
                checkpoint_path=checkpoint_path,
                device=device,
                precision=precision,
                compile=compile,
            )
"""
    if replacement in source:
        return
    if original not in source:
        raise RuntimeError(f"Unexpected FP8 model-manager layout: {path}")
    path.write_text(source.replace(original, replacement), encoding="utf-8")


if __name__ == "__main__":
    main()
