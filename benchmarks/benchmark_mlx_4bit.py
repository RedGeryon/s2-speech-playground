#!/usr/bin/env python3
"""Measure warm Fish S2 Pro MLX 4-bit request latency without saving audio.

The benchmark sends the same compact request repeatedly through the browser
bridge. It reports end-to-end latency, generated audio duration, and real-time
factor (wall-clock seconds divided by audio seconds).  An optional reference
clip measures the voice-cloning path as a user experiences it in the lab.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import statistics
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any


DEFAULT_URL = "http://127.0.0.1:8765/api/fish/tts"
DEFAULT_TEXT = "A short four bit speed check."


def percentile(values: list[float], fraction: float) -> float:
    """Return an interpolated percentile without requiring NumPy."""
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def wav_duration(data: bytes) -> float:
    with wave.open(io.BytesIO(data), "rb") as audio:
        return audio.getnframes() / audio.getframerate()


def request_audio(
    url: str,
    payload: dict[str, Any],
    timeout: float,
) -> tuple[float, bytes, dict[str, str]]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "audio/wav"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            headers = {key.lower(): value for key, value in response.headers.items()}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    return time.perf_counter() - started, body, headers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--reference-audio", type=Path)
    parser.add_argument("--reference-text")
    args = parser.parse_args()

    if args.tokens < 1 or args.runs < 1 or args.warmup < 0:
        parser.error("--tokens and --runs must be positive; --warmup cannot be negative")
    if bool(args.reference_audio) != bool(args.reference_text):
        parser.error("Use --reference-audio and --reference-text together")

    payload: dict[str, Any] = {
        "fish_model": "mlx_4bit",
        "text": args.text,
        "max_new_tokens": args.tokens,
        "format": "wav",
        "seed": args.seed,
    }
    if args.reference_audio:
        payload["references"] = [
            {
                "audio": base64.b64encode(args.reference_audio.read_bytes()).decode("ascii"),
                "text": args.reference_text,
            }
        ]

    for _ in range(args.warmup):
        request_audio(args.url, payload, args.timeout)

    samples = []
    for run in range(1, args.runs + 1):
        elapsed, audio, headers = request_audio(args.url, payload, args.timeout)
        duration = wav_duration(audio)
        samples.append(
            {
                "run": run,
                "seconds": round(elapsed, 3),
                "audio_seconds": round(duration, 3),
                "real_time_factor": round(elapsed / duration, 3) if duration else None,
                "audio_sha256": hashlib.sha256(audio).hexdigest()[:16],
                "generated_tokens": headers.get("x-generated-tokens"),
                "prompt_seconds": headers.get("x-prompt-seconds"),
                "prefill_seconds": headers.get("x-prefill-seconds"),
                "autoregressive_seconds": headers.get("x-autoregressive-seconds"),
                "codec_seconds": headers.get("x-codec-seconds"),
                "serialization_seconds": headers.get("x-serialization-seconds"),
                "reference_cache": headers.get("x-reference-cache"),
                "bridge_reference_cache": headers.get("x-bridge-reference-cache"),
                "reference_preparation_seconds": headers.get(
                    "x-reference-preparation-seconds"
                ),
            }
        )

    latencies = [sample["seconds"] for sample in samples]
    factors = [sample["real_time_factor"] for sample in samples if sample["real_time_factor"]]
    result = {
        "model": "Fish S2 Pro MLX 4-bit",
        "text": args.text,
        "max_new_tokens": args.tokens,
        "reference": args.reference_audio.name if args.reference_audio else None,
        "warmup_runs_excluded": args.warmup,
        "samples": samples,
        "summary": {
            "mean_seconds": round(statistics.mean(latencies), 3),
            "p50_seconds": round(percentile(latencies, 0.5), 3),
            "p95_seconds": round(percentile(latencies, 0.95), 3),
            "mean_real_time_factor": round(statistics.mean(factors), 3) if factors else None,
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
