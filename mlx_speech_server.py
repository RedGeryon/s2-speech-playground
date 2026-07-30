#!/usr/bin/env python3
"""Local HTTP adapter for the self-contained MLX Fish S2 Pro build."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import tempfile
import time
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_speech.generation import fish_s2_pro as fish_s2_runtime
from mlx_speech.generation.fish_s2_pro import FishS2ProRuntime
from mlx_speech.models.fish_s2_pro.cache import KVCache

MODEL_PATHS = {
    "mlx_8bit": Path(os.environ["FISH_MLX_8BIT_MODEL_PATH"]),
    "mlx_4bit": Path(os.environ["FISH_MLX_4BIT_MODEL_PATH"]),
}
CODEC_PATH = Path(os.environ["FISH_MLX_CODEC_PATH"])
RUNTIMES: dict[str, Any] = {}
# A prepared reference contains the codec tokens for the reference clip.  Those
# tokens are independent of the text model's quantization, so a voice can be
# reused by either installed MLX text model.  Keep this deliberately small: a
# browser lab should remain responsive rather than become a voice library.
REFERENCE_CACHE: OrderedDict[str, Any] = OrderedDict()
REFERENCE_CACHE_LIMIT = 8
MLX_OPTIMIZATIONS = os.environ.get("FISH_LAB_MLX_OPTIMIZATIONS", "1") == "1"


class GrowingKVCache(KVCache):
    """KV cache that avoids allocating a long-form buffer for short replies."""

    def _grow_to(self, minimum_length: int) -> None:
        if minimum_length <= self.max_length:
            return
        new_length = max(minimum_length, self.max_length * 2)
        if self._keys is None or self._values is None:
            self.max_length = new_length
            return
        key_shape = (*self._keys.shape[:-2], new_length, self._keys.shape[-1])
        value_shape = (*self._values.shape[:-2], new_length, self._values.shape[-1])
        keys = mx.zeros(key_shape, dtype=self._keys.dtype)
        values = mx.zeros(value_shape, dtype=self._values.dtype)
        keys[:, :, :, : self.max_length] = self._keys
        values[:, :, :, : self.max_length] = self._values
        self._keys = keys
        self._values = values
        self.max_length = new_length

    def update(self, layer_idx: int, key: mx.array, value: mx.array) -> None:
        self._grow_to(self._offsets[layer_idx] + key.shape[2])
        super().update(layer_idx, key, value)


class CachedCompileFishS2ProRuntime(FishS2ProRuntime):
    """Fish runtime with a selectable, reproducible MLX performance profile."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self._compiled_fast_forward: Any | None = None
        self.last_generation_timings: dict[str, float] = {}

    def _new_cache(self, prompt_length: int, max_new_tokens: int) -> KVCache:
        if not MLX_OPTIMIZATIONS:
            return KVCache(
                num_layers=self.config.text_config.n_layer,
                dim=self.config.text_config.dim,
                max_length=prompt_length + max_new_tokens,
            )
        return GrowingKVCache(
            num_layers=self.config.text_config.n_layer,
            dim=self.config.text_config.dim,
            max_length=prompt_length + min(max_new_tokens, 64),
        )

    def _generate_codes(
        self,
        prompt: mx.array,
        *,
        max_new_tokens: int = 256,
    ) -> mx.array:
        """Generate S2 codes with the selected MLX benchmark profile.

        The baseline profile uses the upstream per-request compiled AR callable
        and full requested-token KV allocation. The optimized profile caches
        that callable while the model remains loaded and grows the KV cache only
        as needed. All other generation behavior stays identical.
        """
        num_codebooks = self.config.audio_decoder_config.num_codebooks
        cache = self._new_cache(int(prompt.shape[1]), max_new_tokens)

        prefill_started_at = time.perf_counter()
        forward = self.model(prompt[None, :, :], cache=cache)
        mx.eval(forward.logits, forward.hidden_states)
        prefill_seconds = time.perf_counter() - prefill_started_at
        if MLX_OPTIMIZATIONS:
            if self._compiled_fast_forward is None:
                self._compiled_fast_forward = mx.compile(self.model.fast_forward)
            fast_forward = self._compiled_fast_forward
        else:
            fast_forward = mx.compile(self.model.fast_forward)

        generated = []
        recent_semantic_token_ids: list[int] = []
        autoregressive_started_at = time.perf_counter()
        for _ in range(max_new_tokens):
            semantic_logits = self._apply_semantic_logit_bias(forward.logits[:, -1, :])
            next_semantic_token_id = fish_s2_runtime._sample_token_id(
                semantic_logits,
                temperature=fish_s2_runtime._DEFAULT_TEMPERATURE,
                top_p=fish_s2_runtime._DEFAULT_TOP_P,
                top_k=fish_s2_runtime._DEFAULT_TOP_K,
            )
            fallback_semantic_token_id = fish_s2_runtime._sample_token_id(
                semantic_logits,
                temperature=fish_s2_runtime._RAS_HIGH_TEMPERATURE,
                top_p=fish_s2_runtime._RAS_HIGH_TOP_P,
                top_k=fish_s2_runtime._DEFAULT_TOP_K,
            )
            if next_semantic_token_id in recent_semantic_token_ids:
                next_semantic_token_id = fallback_semantic_token_id
            if next_semantic_token_id in self._stop_ids:
                break

            semantic_code = self._semantic_code_from_token_id(next_semantic_token_id)
            recent_semantic_token_ids.append(next_semantic_token_id)
            recent_semantic_token_ids = recent_semantic_token_ids[-fish_s2_runtime._RAS_WINDOW :]
            previous_codebooks = mx.array([[semantic_code]], dtype=mx.int32)
            step_codes = [mx.array([semantic_code], dtype=mx.int32)]

            for _codebook_idx in range(1, num_codebooks):
                fast_logits = fast_forward(
                    forward.hidden_states[:, -1:, :], previous_codebooks
                )
                next_codebook = mx.array(
                    [
                        fish_s2_runtime._sample_token_id(
                            fast_logits,
                            temperature=fish_s2_runtime._DEFAULT_TEMPERATURE,
                            top_p=fish_s2_runtime._DEFAULT_TOP_P,
                            top_k=fish_s2_runtime._DEFAULT_TOP_K,
                        )
                    ],
                    dtype=mx.int32,
                )
                previous_codebooks = mx.concatenate(
                    [previous_codebooks, next_codebook[:, None]], axis=1
                )
                step_codes.append(next_codebook)

            generated.append(mx.stack(step_codes, axis=0))
            next_frame = mx.zeros((1, num_codebooks + 1, 1), dtype=mx.int32)
            next_frame[:, 0, 0] = mx.array([next_semantic_token_id], dtype=mx.int32)
            next_frame[:, 1:, 0] = previous_codebooks
            forward = self.model(next_frame, cache=cache)
            mx.eval(forward.logits, forward.hidden_states)

        if not generated:
            self.last_generation_timings = {
                "prefill_seconds": prefill_seconds,
                "autoregressive_seconds": time.perf_counter() - autoregressive_started_at,
            }
            return mx.zeros((num_codebooks, 0), dtype=mx.int32)
        self.last_generation_timings = {
            "prefill_seconds": prefill_seconds,
            "autoregressive_seconds": time.perf_counter() - autoregressive_started_at,
        }
        return mx.stack(generated, axis=1).squeeze(2)

    def synthesize_timed(
        self,
        text: str,
        *,
        max_new_tokens: int = 256,
        reference_audio: Any | None = None,
        reference_text: str | None = None,
    ) -> tuple[Any, dict[str, float]]:
        """Synthesize once and expose evaluated phase timings for the benchmark."""
        reference = self._resolve_reference(reference_audio, reference_text)
        prompt_started_at = time.perf_counter()
        prompt = self._build_generation_prompt(
            text,
            reference_text=reference.reference_text if reference is not None else None,
            reference_codes=reference.reference_codes if reference is not None else None,
        )
        mx.eval(prompt)
        prompt_seconds = time.perf_counter() - prompt_started_at
        codes = self._generate_codes(prompt, max_new_tokens=max_new_tokens)
        if int(codes.shape[1]) == 0:
            raise ValueError("No Fish S2 audio tokens generated before stop token")
        codec_started_at = time.perf_counter()
        waveform = self.codec.decode(codes).squeeze()
        mx.eval(waveform)
        codec_seconds = time.perf_counter() - codec_started_at
        return (
            fish_s2_runtime.FishS2ProOutput(
                waveform=waveform,
                sample_rate=self.codec.sample_rate,
                generated_tokens=int(codes.shape[1]),
            ),
            {
                "prompt_seconds": prompt_seconds,
                **self.last_generation_timings,
                "codec_seconds": codec_seconds,
            },
        )


def available_models() -> dict[str, bool]:
    return {
        name: (path / "config.json").is_file() and (path / "model.safetensors").is_file()
        for name, path in MODEL_PATHS.items()
    }


def load_runtime(model_name: str) -> Any:
    """Load a text model once, always with the verified S2 MLX codec."""
    if model_name not in MODEL_PATHS or not available_models()[model_name]:
        raise ValueError(f"The {model_name.replace('_', ' ')} model is not installed.")
    if model_name in RUNTIMES:
        return RUNTIMES[model_name]

    from dataclasses import replace

    from mlx_speech.models.fish_s2_pro import (
        DualARTransformer,
        FishS2Codec,
        FishS2Tokenizer,
    )
    from mlx_speech.models.fish_s2_pro.checkpoint import (
        load_checkpoint_into_model,
        load_fish_s2_pro_checkpoint,
        quantize_fish_s2_pro_model,
    )

    model_path = MODEL_PATHS[model_name]
    checkpoint = load_fish_s2_pro_checkpoint(model_path)
    # majentik's otherwise compatible 4-bit checkpoint adds a `model.` prefix
    # to every tensor. mlx-speech expects the standard S2 names. Removing only
    # this storage prefix preserves the quantized tensors and their scales.
    if model_name == "mlx_4bit":
        checkpoint = replace(
            checkpoint,
            state_dict={
                key.removeprefix("model."): value
                for key, value in checkpoint.state_dict.items()
            },
        )
    model = DualARTransformer(checkpoint.config)
    if checkpoint.config.quantization is not None:
        quantize_fish_s2_pro_model(
            model, checkpoint.config.quantization, state_dict=checkpoint.state_dict
        )
    load_checkpoint_into_model(model, checkpoint, strict=True)
    RUNTIMES[model_name] = CachedCompileFishS2ProRuntime(
        model=model,
        tokenizer=FishS2Tokenizer.from_pretrained(str(model_path)),
        codec=FishS2Codec.from_dir(CODEC_PATH),
        config=checkpoint.config,
    )
    return RUNTIMES[model_name]


def reference_cache_key(audio: bytes, transcript: str) -> str:
    digest = hashlib.sha256()
    digest.update(audio)
    digest.update(b"\0")
    digest.update(transcript.encode("utf-8"))
    return digest.hexdigest()


def cache_reference(key: str, prepared_reference: Any) -> None:
    REFERENCE_CACHE[key] = prepared_reference
    REFERENCE_CACHE.move_to_end(key)
    while len(REFERENCE_CACHE) > REFERENCE_CACHE_LIMIT:
        REFERENCE_CACHE.popitem(last=False)


class MLXSpeechHandler(BaseHTTPRequestHandler):
    server_version = "FishMLXSpeech/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[mlx-speech] {self.address_string()} - {format % args}")

    def send_json(self, value: dict[str, Any], status: HTTPStatus) -> None:
        data = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/v1/health":
            self.send_json(
                {
                    "status": "ok",
                    "models": available_models(),
                    "loaded": sorted(RUNTIMES),
                    "mlx_optimizations": MLX_OPTIMIZATIONS,
                },
                HTTPStatus.OK,
            )
            return
        self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path != "/v1/tts":
            self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        reference_path: Path | None = None
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(content_length))
            text = str(body.get("text", "")).strip()
            if not text:
                raise ValueError("Enter text to synthesize")

            model_name = str(body.get("model", "mlx_8bit"))
            if model_name not in MODEL_PATHS:
                raise ValueError("Choose the MLX 8-bit or MLX 4-bit Fish S2 model.")
            references = body.get("references", [])
            if not isinstance(references, list) or len(references) > 1:
                raise ValueError("The MLX S2 model accepts at most one uploaded reference clip.")
            reference_text: str | None = None
            prepared_reference: Any | None = None
            reference_cache_state = "none"
            reference_preparation_seconds = 0.0
            if references:
                reference = references[0]
                if not isinstance(reference, dict):
                    raise ValueError("The uploaded reference is invalid.")
                reference_text = str(reference.get("text", "")).strip()
                try:
                    reference_audio = base64.b64decode(
                        str(reference.get("audio", "")), validate=True
                    )
                except ValueError as exc:
                    raise ValueError("The uploaded reference audio is invalid.") from exc
                if not reference_text or not reference_audio:
                    raise ValueError("The MLX reference needs audio and its exact transcript.")
                key = reference_cache_key(reference_audio, reference_text)
                prepared_reference = REFERENCE_CACHE.get(key)
                if prepared_reference is not None:
                    REFERENCE_CACHE.move_to_end(key)
                    reference_cache_state = "hit"
                    reference_text = None
                else:
                    reference_cache_state = "miss"
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as file:
                        file.write(reference_audio)
                        reference_path = Path(file.name)

            max_new_tokens = int(body.get("max_new_tokens", 256))
            if max_new_tokens <= 0:
                max_new_tokens = 256
            seed = body.get("seed")
            if seed is not None:
                try:
                    mx.random.seed(int(seed))
                except (TypeError, ValueError) as exc:
                    raise ValueError("Seed must be an integer.") from exc
            started_at = time.perf_counter()
            runtime = load_runtime(model_name)
            if reference_path is not None:
                reference_started_at = time.perf_counter()
                prepared_reference = runtime.encode_reference(reference_path, reference_text)
                # MLX evaluation is lazy. Materialize the encoded voice before
                # caching so the reported preparation time is honest and later
                # requests never inherit the first request's codec work.
                mx.eval(prepared_reference.reference_codes)
                reference_preparation_seconds = time.perf_counter() - reference_started_at
                cache_reference(key, prepared_reference)
                reference_text = None
            result, timings = runtime.synthesize_timed(
                text,
                max_new_tokens=min(max_new_tokens, 4096),
                reference_audio=prepared_reference,
                reference_text=reference_text,
            )

            import numpy as np
            import soundfile as sf

            serialization_started_at = time.perf_counter()
            audio = io.BytesIO()
            sf.write(
                audio,
                np.asarray(result.waveform),
                result.sample_rate,
                format="WAV",
                subtype="PCM_16",
            )
            data = audio.getvalue()
            serialization_seconds = time.perf_counter() - serialization_started_at
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.send_header(
                "X-Generation-Seconds", f"{time.perf_counter() - started_at:.2f}"
            )
            self.send_header("X-Generated-Tokens", str(result.generated_tokens))
            self.send_header("X-Prompt-Seconds", f"{timings['prompt_seconds']:.3f}")
            self.send_header("X-Prefill-Seconds", f"{timings['prefill_seconds']:.3f}")
            self.send_header(
                "X-Autoregressive-Seconds", f"{timings['autoregressive_seconds']:.3f}"
            )
            self.send_header("X-Codec-Seconds", f"{timings['codec_seconds']:.3f}")
            self.send_header("X-Serialization-Seconds", f"{serialization_seconds:.3f}")
            self.send_header("X-Reference-Cache", reference_cache_state)
            self.send_header(
                "X-Reference-Preparation-Seconds", f"{reference_preparation_seconds:.2f}"
            )
            self.end_headers()
            self.wfile.write(data)
        except (ValueError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self.send_json({"error": f"MLX S2 generation failed: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
        finally:
            if reference_path is not None:
                reference_path.unlink(missing_ok=True)


class ReusableHTTPServer(HTTPServer):
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8082)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost"}:
        parser.error("The MLX adapter only binds to localhost.")
    # MLX associates its execution stream with the server's main thread. A
    # threaded HTTP server can therefore fail after a request is assigned to a
    # different worker, so serialize local generations on the main thread.
    server = ReusableHTTPServer((args.host, args.port), MLXSpeechHandler)
    print(f"MLX S2 adapter: http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
