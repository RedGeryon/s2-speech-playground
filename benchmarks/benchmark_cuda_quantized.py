#!/usr/bin/env python3
"""Record reproducible cold-switch and warm TTS timings through Fish Speech Lab.

The lab server, not this script, owns model selection. It detects the models
installed on the current machine unless --models explicitly narrows the run.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
import wave
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

DEFAULT_TEXT = (
    "This is a steady Fish Speech benchmark line, spoken clearly at a natural pace."
)


def request_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.loads(response.read())


def synthesize(url: str, model: str, text: str, seed: int) -> dict[str, Any]:
    payload = json.dumps(
        {
            "fish_model": model,
            "text": text,
            "chunk_length": 300,
            "max_new_tokens": 512,
            "top_p": 0.8,
            "repetition_penalty": 1.1,
            "temperature": 0.8,
            "format": "wav",
            "normalize": True,
            "use_memory_cache": "off",
            "streaming": False,
            "seed": seed,
        }
    ).encode()
    request = urllib.request.Request(
        f"{url.rstrip('/')}/api/fish/tts",
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "audio/wav"},
        method="POST",
    )
    wall_started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=900) as response:
        audio = response.read()
        headers = dict(response.headers.items())
    wall_seconds = time.perf_counter() - wall_started
    with wave.open(BytesIO(audio), "rb") as wav:
        audio_seconds = wav.getnframes() / wav.getframerate()
    total_seconds = float(headers.get("X-Generation-Seconds", wall_seconds))
    switch_seconds = float(headers.get("X-Model-Switch-Seconds", "0"))
    return {
        "wall_seconds": round(wall_seconds, 3),
        "server_total_seconds": round(total_seconds, 3),
        "model_switch_seconds": round(switch_seconds, 3),
        "engine_generation_seconds": round(max(0.0, total_seconds - switch_seconds), 3),
        "audio_seconds": round(audio_seconds, 3),
        "real_time_factor": round(total_seconds / audio_seconds, 3) if audio_seconds else None,
        "bytes": len(audio),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765", help="Lab bridge URL")
    parser.add_argument("--profile", required=True, choices=("baseline", "optimized", "current"))
    parser.add_argument("--warm-runs", type=int, default=3)
    parser.add_argument("--models", help="Comma-separated installed model IDs; default: all compatible installed models")
    parser.add_argument("--seed", type=int, default=20260730)
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warm_runs < 1:
        parser.error("--warm-runs must be at least 1")

    health = request_json(f"{args.url.rstrip('/')}/api/health")
    platform_name = health.get("platform")
    if platform_name == "cuda":
        installed = {item["id"] for item in health.get("cuda_models", [])}
    elif platform_name == "apple":
        installed = set(health.get("mlx_speech_models", {}))
        if health.get("fish_ready") and health.get("lab_mode") != "mlx":
            installed.add("pytorch")
    else:
        parser.error("The Fish Speech Lab did not report a supported platform.")
    selected_models = tuple(args.models.split(",")) if args.models else tuple(sorted(installed))
    missing = set(selected_models) - installed
    if missing:
        parser.error(f"Missing benchmark model(s): {', '.join(sorted(missing))}")
    if not selected_models:
        parser.error("No compatible model is installed to benchmark.")
    optimization_setting = (
        health.get("cuda_optimizations")
        if platform_name == "cuda"
        else health.get("mlx_optimizations")
    )
    if args.profile != "current" and bool(optimization_setting) != (args.profile == "optimized"):
        environment_name = (
            "FISH_LAB_OPTIMIZATIONS"
            if platform_name == "cuda"
            else "FISH_LAB_MLX_OPTIMIZATIONS"
        )
        parser.error(
            "The server profile does not match --profile. Restart the lab with "
            f"{environment_name}={'1' if args.profile == 'optimized' else '0'}."
        )

    result: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "profile": args.profile,
        "server": {
            "platform": platform_name,
            "cuda_optimizations": health.get("cuda_optimizations"),
            "cuda_compile": health.get("cuda_compile"),
            "mlx_optimizations": health.get("mlx_optimizations"),
        },
        "input": {"text": args.text, "seed": args.seed, "warm_runs": args.warm_runs},
        "models": {},
    }
    for model in selected_models:
        print(f"Benchmarking {model}: cold switch + {args.warm_runs} warm run(s)…", flush=True)
        cold = synthesize(args.url, model, args.text, args.seed)
        warm = [synthesize(args.url, model, args.text, args.seed) for _ in range(args.warm_runs)]
        result["models"][model] = {"cold_switch": cold, "warm_runs": warm}
        print(json.dumps(result["models"][model], indent=2), flush=True)

    output = args.output or Path("benchmarks/results") / f"local-{platform_name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
