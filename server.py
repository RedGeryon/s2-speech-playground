#!/usr/bin/env python3
"""Local-only bridge between the S2 Speech Playground browser UI and Fish models."""

from __future__ import annotations

import argparse
import atexit
import base64
import contextlib
import hashlib
import io
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse
import uuid
import wave
from collections import OrderedDict
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

LAB_DIR = Path(__file__).resolve().parent
STATIC_DIR = LAB_DIR / "static"
MAX_BODY_BYTES = 30 * 1024 * 1024
FISH_TTS_URL = os.environ.get("FISH_SPEECH_URL", "http://127.0.0.1:8080/v1/tts")
FISH_HEALTH_URL = os.environ.get(
    "FISH_SPEECH_HEALTH_URL", "http://127.0.0.1:8080/v1/health"
)
FISH_MLX_SPEECH_TTS_URL = os.environ.get(
    "FISH_MLX_SPEECH_URL", "http://127.0.0.1:8082/v1/tts"
)
FISH_MLX_SPEECH_HEALTH_URL = os.environ.get(
    "FISH_MLX_SPEECH_HEALTH_URL", "http://127.0.0.1:8082/v1/health"
)
FISH_LAB_MODE = os.environ.get("FISH_LAB_MODE", "all")
FISH_LAB_CUDA_MODEL_NAME = os.environ.get("FISH_LAB_CUDA_MODEL_NAME", "")
FISH_LAB_PLATFORM = os.environ.get(
    "FISH_LAB_PLATFORM", "apple" if sys.platform == "darwin" else "cuda"
)
FISH_LAB_PYTORCH_INSTALLED = os.environ.get("FISH_LAB_PYTORCH_INSTALLED", "0") == "1"
FISH_LAB_MLX_OPTIMIZATIONS = os.environ.get("FISH_LAB_MLX_OPTIMIZATIONS", "1") == "1"
FISH_REFERENCE_DIR = Path(
    os.environ.get(
        "FISH_SPEECH_REFERENCE_DIR",
        str(LAB_DIR / "vendor" / "fish-speech" / "references"),
    )
)
# Browser uploads commonly re-use the same M4A reference for several test
# lines.  Cache only the prepared WAV, not the original upload, to avoid
# repeated FFmpeg work while keeping the cache bounded and process-local.
REFERENCE_WAV_CACHE: OrderedDict[str, bytes] = OrderedDict()
REFERENCE_WAV_CACHE_LIMIT = 4
BENCHMARK_RESULTS_DIR = LAB_DIR / "benchmarks" / "results"
BENCHMARK_JOB_LOCK = threading.RLock()
BENCHMARK_JOB: dict[str, Any] = {"state": "idle"}

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def is_loopback_http_url(value: str) -> bool:
    """Accept only the local Fish worker endpoints used by this application."""
    parsed = urlparse(value)
    return parsed.scheme == "http" and parsed.hostname in LOOPBACK_HOSTS


def validate_local_backends() -> None:
    endpoints = {
        "FISH_SPEECH_URL": FISH_TTS_URL,
        "FISH_SPEECH_HEALTH_URL": FISH_HEALTH_URL,
        "FISH_MLX_SPEECH_URL": FISH_MLX_SPEECH_TTS_URL,
        "FISH_MLX_SPEECH_HEALTH_URL": FISH_MLX_SPEECH_HEALTH_URL,
    }
    nonlocal_endpoints = [name for name, value in endpoints.items() if not is_loopback_http_url(value)]
    if nonlocal_endpoints:
        raise ValueError(
            "S2 Speech Playground only connects to loopback Fish workers; "
            f"invalid endpoint setting(s): {', '.join(nonlocal_endpoints)}"
        )

def json_bytes(value: Any) -> bytes:
    return json.dumps(value).encode("utf-8")


def benchmark_summary() -> dict[str, Any]:
    """Prefer this install's benchmark, then show the retained lab reference."""
    platform_name = FISH_LAB_PLATFORM
    candidates = [BENCHMARK_RESULTS_DIR / f"local-{platform_name}.json"]
    if platform_name == "cuda":
        candidates.extend(
            [
                BENCHMARK_RESULTS_DIR / "cuda-optimized.json",
                BENCHMARK_RESULTS_DIR / "cuda-baseline.json",
            ]
        )
    for path in candidates:
        try:
            data = json.loads(path.read_text())
            models = data.get("models", {})
            estimates = {}
            for model_id, model_data in models.items():
                warm = model_data.get("warm_runs", [])
                if not warm:
                    continue
                rtf = sum(float(item.get("real_time_factor", 0)) for item in warm) / len(warm)
                cold = model_data.get("cold_switch", {})
                estimates[model_id] = {
                    "rtf": round(rtf, 3),
                    "warm_seconds": round(
                        sum(float(item.get("server_total_seconds", 0)) for item in warm) / len(warm),
                        3,
                    ),
                    "reference_audio_seconds": round(
                        sum(float(item.get("audio_seconds", 0)) for item in warm) / len(warm),
                        3,
                    ),
                    "cold_switch_seconds": round(float(cold.get("model_switch_seconds", 0)), 3),
                }
            if estimates:
                return {
                    "source": "this install" if path.name.startswith("local-") else "RTX 4090 reference",
                    "created_at": data.get("created_at"),
                    "models": estimates,
                }
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            continue
    if platform_name == "apple":
        return {
            "source": "M5 Pro MLX optimized reference",
            "models": {
                "mlx_4bit": {"rtf": 1.209},
                "mlx_8bit": {"rtf": 1.538},
            },
        }
    return {"source": "No local benchmark yet", "models": {}}


def benchmark_job_status() -> dict[str, Any]:
    with BENCHMARK_JOB_LOCK:
        status = dict(BENCHMARK_JOB)
        process = status.pop("process", None)
        if process is not None:
            code = process.poll()
            if code is None:
                status["state"] = "running"
            elif code == 0:
                BENCHMARK_JOB["state"] = "complete"
                status["state"] = "complete"
            else:
                BENCHMARK_JOB["state"] = "failed"
                BENCHMARK_JOB["error"] = f"Benchmark exited with status {code}. See {BENCHMARK_JOB.get('log_path')}"
                status = {key: value for key, value in BENCHMARK_JOB.items() if key != "process"}
        log_path = status.get("log_path")
        if log_path:
            try:
                log_text = Path(log_path).read_text(errors="replace")
                started_models = re.findall(r"Benchmarking ([^:]+):", log_text)
                if started_models:
                    status["active_model"] = started_models[-1]
                    status["completed_models"] = max(0, len(started_models) - 1)
            except OSError:
                pass
        return status


class CudaModelSupervisor:
    """Run one CUDA Fish server and replace it only when the selected model changes."""

    def __init__(self) -> None:
        self.host = os.environ.get("FISH_LAB_CUDA_HOST", "127.0.0.1")
        if self.host not in LOOPBACK_HOSTS:
            raise ValueError("The CUDA Fish worker must bind to localhost.")
        self.port = int(os.environ.get("FISH_LAB_CUDA_PORT", "8080"))
        self.device = os.environ.get("FISH_LAB_CUDA_DEVICE", "0")
        self.cuda_extra = os.environ.get("FISH_LAB_CUDA_EXTRA", "cu128")
        self.compile = os.environ.get("FISH_LAB_COMPILE", "0") == "1"
        self.half = os.environ.get("FISH_LAB_HALF", "0") == "1"
        self.optimizations = os.environ.get("FISH_LAB_OPTIMIZATIONS", "0") == "1"
        self.runtime_dir = LAB_DIR / "runtime"
        self.inductor_cache_dir = Path(
            os.environ.get(
                "FISH_LAB_TORCHINDUCTOR_CACHE_DIR", str(self.runtime_dir / "torchinductor")
            )
        )
        self.lock = threading.RLock()
        self.process: subprocess.Popen[bytes] | None = None
        self.active_id: str | None = None
        self.loading_id: str | None = None
        self.last_error: str | None = None
        self.configs = self._build_configs()

    def _build_configs(self) -> dict[str, dict[str, Any]]:
        return {
            "cuda_full": {
                "label": "S2 Pro BF16 (CUDA)",
                "source": LAB_DIR / "vendor" / "fish-speech",
                "checkpoint": LAB_DIR / "checkpoints" / "s2-pro",
                "extras": [self.cuda_extra],
                "flags": [],
            },
            "cuda_8bit": {
                "label": "S2 Pro FP8 (CUDA 8-bit)",
                "source": LAB_DIR / "vendor" / "comfyui-fish-audio-s2" / "fish_speech_src",
                "checkpoint": LAB_DIR / "checkpoints" / "s2-pro-fp8",
                "extras": [self.cuda_extra],
                "flags": [],
            },
            "cuda_4bit": {
                "label": "S2 Pro NF4 (CUDA 4-bit)",
                "source": LAB_DIR / "vendor" / "fish-speech-nf4",
                "checkpoint": LAB_DIR / "checkpoints" / "s2-pro-nf4",
                "extras": [self.cuda_extra, "bnb"],
                "flags": ["--bnb4", "--half", "--no-lazy-load", "--idle-timeout-seconds", "0"],
            },
        }

    def is_available(self, model_id: str) -> bool:
        config = self.configs.get(model_id)
        return bool(
            config
            and (config["source"] / "pyproject.toml").is_file()
            and (config["checkpoint"] / "codec.pth").is_file()
        )

    def available_models(self) -> list[dict[str, Any]]:
        return [
            {"id": model_id, "label": config["label"], "available": self.is_available(model_id)}
            for model_id, config in self.configs.items()
            if self.is_available(model_id)
        ]

    @property
    def endpoint(self) -> str:
        return f"http://{self.host}:{self.port}/v1/tts"

    @property
    def health_endpoint(self) -> str:
        return f"http://{self.host}:{self.port}/v1/health"

    def is_ready(self) -> bool:
        if self.process is None or self.process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(self.health_endpoint, timeout=2) as response:
                return response.status == HTTPStatus.OK
        except (urllib.error.URLError, TimeoutError):
            return False

    def _stop_unlocked(self) -> None:
        if self.process is None:
            self.active_id = None
            return
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, 15)
                self.process.wait(timeout=20)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.process.pid, 9)
                except ProcessLookupError:
                    pass
        self.process = None
        self.active_id = None

    def _log_tail(self, model_id: str) -> str:
        log_path = self.runtime_dir / f"fish-speech-{model_id}.log"
        try:
            return log_path.read_text(errors="replace")[-1000:].strip()
        except FileNotFoundError:
            return "No model log was created."

    def _start_unlocked(self, model_id: str) -> None:
        config = self.configs[model_id]
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.inductor_cache_dir.mkdir(parents=True, exist_ok=True)
        command = ["uv", "run", "--python", "3.12"]
        for extra in config["extras"]:
            command.extend(["--extra", extra])
        command.extend(
            [
                "python",
                "tools/api_server.py",
                "--llama-checkpoint-path",
                str(config["checkpoint"]),
                "--decoder-checkpoint-path",
                str(config["checkpoint"] / "codec.pth"),
                "--listen",
                f"{self.host}:{self.port}",
                "--device",
                "cuda:0",
            ]
        )
        if self.compile:
            command.append("--compile")
        if self.half and model_id == "cuda_full":
            command.append("--half")
        command.extend(config["flags"])
        environment = os.environ.copy()
        environment.pop("VIRTUAL_ENV", None)
        environment.update(
            {
                "CUDA_VISIBLE_DEVICES": self.device,
                "TORCHINDUCTOR_CACHE_DIR": str(self.inductor_cache_dir),
                "PYTHONUNBUFFERED": "1",
            }
        )
        if self.optimizations:
            environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            environment.setdefault("CUDA_MODULE_LOADING", "LAZY")
        log_path = self.runtime_dir / f"fish-speech-{model_id}.log"
        log_file = log_path.open("wb")
        self.process = subprocess.Popen(
            command,
            cwd=config["source"],
            env=environment,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log_file.close()
        self.active_id = model_id

    def _ensure_unlocked(self, model_id: str) -> float:
        if not self.is_available(model_id):
            raise ValueError(f"{model_id} is not installed. Run bootstrap-ubuntu-cuda.sh for that model.")
        if self.active_id == model_id and self.is_ready():
            return 0.0
        self._stop_unlocked()
        self.loading_id = model_id
        self.last_error = None
        started_at = time.perf_counter()
        try:
            self._start_unlocked(model_id)
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if self.process is not None and self.process.poll() is not None:
                    raise RuntimeError(
                        f"{self.configs[model_id]['label']} exited while loading. {self._log_tail(model_id)}"
                    )
                if self.is_ready():
                    return time.perf_counter() - started_at
                time.sleep(1)
            raise RuntimeError(f"{self.configs[model_id]['label']} did not become ready within five minutes.")
        except Exception as exc:
            self.last_error = str(exc)
            self._stop_unlocked()
            raise
        finally:
            self.loading_id = None

    @contextlib.contextmanager
    def use(self, model_id: str):
        """Keep the selected worker fixed through a generation request."""
        with self.lock:
            switched_seconds = self._ensure_unlocked(model_id)
            yield switched_seconds

    def reference_dir_for(self, model_id: str) -> Path:
        # References belong to the Playground, not any downloaded upstream
        # runtime. This keeps them available across model switches and lets the
        # normal uninstall remove vendor code without deleting user audio.
        return LAB_DIR / "references"

    def status(self) -> dict[str, Any]:
        with self.lock:
            active_label = self.configs[self.active_id]["label"] if self.active_id else None
            return {
                "fish_ready": self.is_ready(),
                "fish_url": self.endpoint,
                "fish_model_name": active_label or "No CUDA model loaded",
                "cuda_models": self.available_models(),
                "cuda_active_model": self.active_id,
                "cuda_loading_model": self.loading_id,
                "cuda_optimizations": self.optimizations,
                "cuda_compile": self.compile,
                "cuda_last_error": self.last_error,
            }

    def shutdown(self) -> None:
        with self.lock:
            self._stop_unlocked()


CUDA_SUPERVISOR = CudaModelSupervisor() if FISH_LAB_PLATFORM == "cuda" else None
if CUDA_SUPERVISOR is not None:
    atexit.register(CUDA_SUPERVISOR.shutdown)


class LabHandler(SimpleHTTPRequestHandler):
    server_version = "S2SpeechPlayground/0.1"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[lab] {self.address_string()} - {format % args}")

    def do_GET(self) -> None:
        if self.path == "/api/health":
            self.handle_health()
            return
        if self.path == "/api/benchmarks":
            self.send_json({"summary": benchmark_summary(), "job": benchmark_job_status()})
            return
        if self.path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        try:
            body = self.read_json_body()
            if self.path == "/api/fish/tts":
                self.handle_fish_tts(body)
            elif self.path == "/api/benchmarks/run":
                self.handle_benchmark_run(body)
            else:
                self.send_json({"error": "Unknown API endpoint"}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except RuntimeError as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_GATEWAY)
        except Exception as exc:
            self.send_json(
                {"error": f"Unexpected local error: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def read_json_body(self) -> dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0:
            raise ValueError("A JSON request body is required")
        if content_length > MAX_BODY_BYTES:
            raise ValueError("Reference audio is too large; keep the request below 30 MB")
        if "application/json" not in self.headers.get("Content-Type", ""):
            raise ValueError("Requests must use application/json")
        try:
            value = json.loads(self.rfile.read(content_length))
        except json.JSONDecodeError as exc:
            raise ValueError("The request body is not valid JSON") from exc
        if not isinstance(value, dict):
            raise ValueError("The request body must be a JSON object")
        return value

    def handle_health(self) -> None:
        cuda_status: dict[str, Any] = {}
        if CUDA_SUPERVISOR is not None:
            cuda_status = CUDA_SUPERVISOR.status()
            ready = bool(cuda_status["fish_ready"])
        else:
            try:
                with urllib.request.urlopen(FISH_HEALTH_URL, timeout=2) as response:
                    ready = response.status == HTTPStatus.OK
            except (urllib.error.URLError, TimeoutError):
                ready = False
        try:
            with urllib.request.urlopen(FISH_MLX_SPEECH_HEALTH_URL, timeout=5) as response:
                mlx_speech_status = json.loads(response.read())
                mlx_speech_ready = response.status == HTTPStatus.OK
        except (urllib.error.URLError, TimeoutError):
            mlx_speech_ready = False
            mlx_speech_status = {"models": {}}
        response = {
                "fish_ready": ready,
                "mlx_speech_ready": mlx_speech_ready,
                "mlx_speech_models": mlx_speech_status.get("models", {}),
                "fish_url": cuda_status.get("fish_url", FISH_TTS_URL),
                "lab_mode": FISH_LAB_MODE,
                "fish_model_name": cuda_status.get("fish_model_name", FISH_LAB_CUDA_MODEL_NAME),
                "platform": FISH_LAB_PLATFORM,
                "pytorch_installed": FISH_LAB_PYTORCH_INSTALLED,
                "mlx_optimizations": FISH_LAB_MLX_OPTIMIZATIONS,
                "message": (
                    "Fish Speech is ready"
                    if ready
                    else "CUDA model is switching or loading"
                    if cuda_status.get("cuda_loading_model")
                    else "Choose a CUDA model; it loads on its first generation"
                    if CUDA_SUPERVISOR is not None and cuda_status.get("cuda_models")
                    else "MLX-only mode is ready"
                    if FISH_LAB_MODE == "mlx" and mlx_speech_ready
                    else "Fish Speech is still loading"
                ),
            }
        response.update(cuda_status)
        response["benchmark_summary"] = benchmark_summary()
        response["benchmark_job"] = benchmark_job_status()
        self.send_json(response)

    def handle_benchmark_run(self, body: dict[str, Any]) -> None:
        warm_runs = int(body.get("warm_runs", 3))
        if not 1 <= warm_runs <= 10:
            raise ValueError("Benchmark warm runs must be between 1 and 10")
        with BENCHMARK_JOB_LOCK:
            process = BENCHMARK_JOB.get("process")
            if process is not None and process.poll() is None:
                self.send_json({"summary": benchmark_summary(), "job": benchmark_job_status()})
                return
            if FISH_LAB_PLATFORM == "cuda":
                models = [item["id"] for item in (CUDA_SUPERVISOR.available_models() if CUDA_SUPERVISOR else [])]
            else:
                models = list(self.handle_health_models())
            if not models:
                raise ValueError("Wait until an installed Apple model is ready before starting its benchmark.")
            BENCHMARK_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            result_path = BENCHMARK_RESULTS_DIR / f"local-{FISH_LAB_PLATFORM}.json"
            log_path = LAB_DIR / "runtime" / f"benchmark-{FISH_LAB_PLATFORM}.log"
            command = [
                sys.executable,
                str(LAB_DIR / "benchmarks" / "benchmark_models.py"),
                "--url",
                f"http://127.0.0.1:{self.server.server_address[1]}",
                "--profile",
                "current",
                "--warm-runs",
                str(warm_runs),
                "--output",
                str(result_path),
            ]
            log_file = log_path.open("wb")
            process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT)
            log_file.close()
            BENCHMARK_JOB.clear()
            BENCHMARK_JOB.update(
                {
                    "state": "running",
                    "started_at": time.time(),
                    "output_path": str(result_path),
                    "log_path": str(log_path),
                    "models": models,
                    "process": process,
                }
            )
        self.send_json({"summary": benchmark_summary(), "job": benchmark_job_status()})

    @staticmethod
    def handle_health_models() -> set[str]:
        """Compatible Apple model IDs available to the local benchmark runner."""
        models: set[str] = set()
        try:
            with urllib.request.urlopen(FISH_MLX_SPEECH_HEALTH_URL, timeout=2) as response:
                models.update(json.loads(response.read()).get("models", {}))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            pass
        if FISH_LAB_MODE != "mlx" and FISH_LAB_PYTORCH_INSTALLED:
            try:
                with urllib.request.urlopen(FISH_HEALTH_URL, timeout=2) as response:
                    if response.status == HTTPStatus.OK:
                        models.add("pytorch")
            except (urllib.error.URLError, TimeoutError):
                pass
        return models

    def handle_fish_tts(self, body: dict[str, Any]) -> None:
        text = str(body.get("text", "")).strip()
        if not text:
            raise ValueError("Enter text to synthesize")

        engine = str(body.get("fish_model", "pytorch")).strip()
        if CUDA_SUPERVISOR is not None and engine == "pytorch":
            # Kept for bookmarked clients of the previous single-model lab.
            available = CUDA_SUPERVISOR.available_models()
            engine = available[0]["id"] if available else "cuda_full"
        valid_engines = {"pytorch", "mlx_8bit", "mlx_4bit"}
        if CUDA_SUPERVISOR is not None:
            valid_engines.update(CUDA_SUPERVISOR.configs)
        if engine not in valid_engines:
            raise ValueError("Choose an installed local Fish model")
        allowed = {
            "chunk_length",
            "format",
            "references",
            "reference_id",
            "seed",
            "use_memory_cache",
            "normalize",
            "streaming",
            "max_new_tokens",
            "top_p",
            "repetition_penalty",
            "temperature",
            "long_form",
            "long_form_chunk_chars",
        }
        payload = {"text": text}
        payload.update({key: body[key] for key in allowed if key in body})
        reference_id = payload.get("reference_id")
        if reference_id is not None:
            if not isinstance(reference_id, str) or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", reference_id
            ):
                raise ValueError(
                    "Saved reference IDs may contain only letters, numbers, hyphens, and underscores."
                )
        long_form = bool(payload.pop("long_form", False))
        long_form_chunk_chars = int(payload.pop("long_form_chunk_chars", 900))

        if engine.startswith("mlx_"):
            if long_form:
                raise ValueError("Long-form joining is currently available for the PyTorch/CUDA Fish server only.")
            if payload.get("reference_id"):
                raise ValueError("The MLX model needs an uploaded reference clip; saved Fish reference IDs are not shared.")
            if payload.get("streaming"):
                raise ValueError("The MLX Fish runner does not support streaming yet.")
            if "references" in payload:
                prepared_references, bridge_reference_cache = self.prepare_references(
                    payload.pop("references")
                )
                payload["references"] = [
                    {"audio": base64.b64encode(audio).decode("ascii"), "text": transcript}
                    for audio, transcript in prepared_references
                ]
            self.proxy_mlx_speech(
                {
                    "model": engine,
                    "text": text,
                    "max_new_tokens": payload.get("max_new_tokens", 256),
                    "references": payload.get("references", []),
                    "seed": payload.get("seed"),
                },
                bridge_reference_cache=bridge_reference_cache if "references" in payload else "none",
            )
            return

        if payload.get("streaming") and payload.get("format") != "wav":
            raise ValueError("Fish Speech streaming requires WAV output")
        if long_form and payload.get("streaming"):
            raise ValueError("Long-form synthesis joins complete WAV chunks and cannot stream.")
        if long_form and payload.get("format") != "wav":
            raise ValueError("Long-form synthesis currently produces a single WAV file.")

        if CUDA_SUPERVISOR is not None:
            with CUDA_SUPERVISOR.use(engine) as switched_seconds:
                self.handle_pytorch_request(
                    payload,
                    CUDA_SUPERVISOR.reference_dir_for(engine),
                    switched_seconds,
                    long_form=long_form,
                    long_form_chunk_chars=long_form_chunk_chars,
                )
        else:
            self.handle_pytorch_request(
                payload,
                FISH_REFERENCE_DIR,
                0.0,
                long_form=long_form,
                long_form_chunk_chars=long_form_chunk_chars,
            )

    def handle_pytorch_request(
        self,
        payload: dict[str, Any],
        reference_root: Path,
        switched_seconds: float,
        *,
        long_form: bool,
        long_form_chunk_chars: int,
    ) -> None:
        temporary_reference_dir: Path | None = None
        if "references" in payload:
            prepared_references, _bridge_reference_cache = self.prepare_references(
                payload.pop("references")
            )
            temporary_reference_dir = self.materialize_references(prepared_references, reference_root)
            payload["reference_id"] = temporary_reference_dir.name
        try:
            if long_form:
                self.proxy_fish_long_form(
                    payload,
                    switched_seconds=switched_seconds,
                    chunk_chars=long_form_chunk_chars,
                )
            else:
                self.proxy_fish(payload, switched_seconds=switched_seconds)
        finally:
            if temporary_reference_dir is not None:
                shutil.rmtree(temporary_reference_dir, ignore_errors=True)

    @staticmethod
    def prepare_references(references: Any) -> tuple[list[tuple[bytes, str]], str]:
        """Convert browser-uploaded audio to WAV for Fish Speech's file-based loader."""
        if not isinstance(references, list):
            raise ValueError("References must be a list of audio clips")

        prepared: list[tuple[bytes, str]] = []
        cache_states: list[str] = []
        for index, reference in enumerate(references, start=1):
            if not isinstance(reference, dict):
                raise ValueError(f"Reference {index} is not valid")
            transcript = reference.get("text")
            encoded_audio = reference.get("audio")
            if not isinstance(transcript, str) or not transcript.strip():
                raise ValueError(f"Reference {index} needs its exact transcript")
            if not isinstance(encoded_audio, str):
                raise ValueError(f"Reference {index} has no audio data")
            cache_key = LabHandler.reference_wav_cache_key(encoded_audio)
            audio = REFERENCE_WAV_CACHE.get(cache_key)
            if audio is None:
                audio = LabHandler.convert_reference_to_wav(encoded_audio, index)
                REFERENCE_WAV_CACHE[cache_key] = audio
                while len(REFERENCE_WAV_CACHE) > REFERENCE_WAV_CACHE_LIMIT:
                    REFERENCE_WAV_CACHE.popitem(last=False)
                cache_states.append("miss")
            else:
                REFERENCE_WAV_CACHE.move_to_end(cache_key)
                cache_states.append("hit")
            prepared.append((audio, transcript.strip()))
        return prepared, "hit" if cache_states and all(state == "hit" for state in cache_states) else "miss"

    @staticmethod
    def reference_wav_cache_key(encoded_audio: str) -> str:
        return hashlib.sha256(encoded_audio.encode("ascii")).hexdigest()

    @staticmethod
    def materialize_references(references: list[tuple[bytes, str]], reference_root: Path) -> Path:
        """Stage one request's converted clips for Fish Speech's dependable path loader."""
        if not references:
            raise ValueError("Add at least one completed reference clip")

        reference_root.mkdir(parents=True, exist_ok=True)
        reference_dir = reference_root / f"lab-{uuid.uuid4()}"
        reference_dir.mkdir(mode=0o700)
        try:
            for index, (audio, transcript) in enumerate(references):
                stem = f"speaker-{index}"
                (reference_dir / f"{stem}.wav").write_bytes(audio)
                (reference_dir / f"{stem}.lab").write_text(transcript, encoding="utf-8")
        except Exception:
            shutil.rmtree(reference_dir, ignore_errors=True)
            raise
        return reference_dir

    @staticmethod
    def convert_reference_to_wav(encoded_audio: str, index: int) -> bytes:
        try:
            source_audio = base64.b64decode(encoded_audio, validate=True)
        except ValueError as exc:
            raise ValueError(f"Reference {index} is not valid base64 audio") from exc

        if not source_audio:
            raise ValueError(f"Reference {index} is empty")
        source_path: Path | None = None
        try:
            # Some M4A containers place their metadata at the end of the file.
            # FFmpeg cannot seek when given stdin, so stage the source briefly on
            # disk before conversion. The file is removed immediately afterwards.
            with tempfile.NamedTemporaryFile(
                prefix="fish-speech-reference-", suffix=".audio", delete=False
            ) as source_file:
                source_file.write(source_audio)
                source_path = Path(source_file.name)
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(source_path),
                    "-t",
                    "60",
                    "-ac",
                    "1",
                    "-ar",
                    "44100",
                    "-f",
                    "wav",
                    "pipe:1",
                ],
                capture_output=True,
                check=False,
                timeout=120,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("FFmpeg is required to prepare reference audio") from exc
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"Reference {index} took too long to decode") from exc
        finally:
            if source_path is not None:
                source_path.unlink(missing_ok=True)

        if result.returncode != 0 or len(result.stdout) <= 78:
            reason = result.stderr.decode("utf-8", errors="replace").strip()
            raise ValueError(
                f"Could not decode reference {index}. "
                f"Use an unprotected audio file. {reason[:240]}"
            )
        return result.stdout

    @staticmethod
    def split_long_form_text(text: str, chunk_chars: int) -> list[str]:
        chunk_chars = max(250, min(chunk_chars, 4000))
        units = [part.strip() for part in re.split(r"(?<=[.!?。！？])\s+", text) if part.strip()]
        chunks: list[str] = []
        current = ""
        for unit in units or [text]:
            while len(unit) > chunk_chars:
                boundary = unit.rfind(" ", 0, chunk_chars)
                boundary = boundary if boundary > chunk_chars // 2 else chunk_chars
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(unit[:boundary].strip())
                unit = unit[boundary:].strip()
            candidate = f"{current} {unit}".strip()
            if current and len(candidate) > chunk_chars:
                chunks.append(current)
                current = unit
            else:
                current = candidate
        if current:
            chunks.append(current)
        return chunks

    @staticmethod
    def merge_wavs(wavs: list[bytes]) -> bytes:
        if not wavs:
            raise RuntimeError("Long-form synthesis returned no audio chunks")
        with wave.open(io.BytesIO(wavs[0]), "rb") as first:
            params = first.getparams()
            frames = [first.readframes(first.getnframes())]
        for audio in wavs[1:]:
            with wave.open(io.BytesIO(audio), "rb") as item:
                item_params = item.getparams()
                if item_params[:3] + item_params[4:] != params[:3] + params[4:]:
                    raise RuntimeError("Long-form chunks have incompatible WAV formats")
                frames.append(item.readframes(item.getnframes()))
        output = io.BytesIO()
        with wave.open(output, "wb") as merged:
            merged.setparams(params)
            for frame_data in frames:
                merged.writeframes(frame_data)
        return output.getvalue()

    def request_fish(self, payload: dict[str, Any]) -> tuple[bytes, str]:
        tts_url = CUDA_SUPERVISOR.endpoint if CUDA_SUPERVISOR is not None else FISH_TTS_URL
        request = urllib.request.Request(
            tts_url,
            data=json_bytes(payload),
            headers={"Content-Type": "application/json", "Accept": "audio/*"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                audio = response.read()
                content_type = response.headers.get("Content-Type", "audio/wav")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Fish Speech returned {exc.code}: {detail[:400]}") from exc
        except urllib.error.URLError as exc:
            start_script = "scripts/start-cuda.sh" if FISH_LAB_PLATFORM == "cuda" else "scripts/start.sh"
            raise RuntimeError(
                f"Fish Speech is not reachable at {FISH_TTS_URL}. "
                f"It may still be loading; wait for the green ready status, or start it with {start_script}."
            ) from exc
        return audio, content_type

    def proxy_fish(self, payload: dict[str, Any], *, switched_seconds: float = 0.0) -> None:
        started_at = time.perf_counter()
        audio, content_type = self.request_fish(payload)
        self.send_audio(
            audio,
            content_type,
            time.perf_counter() - started_at + switched_seconds,
            extra_headers={"X-Model-Switch-Seconds": f"{switched_seconds:.2f}"},
        )

    def proxy_fish_long_form(
        self, payload: dict[str, Any], *, switched_seconds: float, chunk_chars: int
    ) -> None:
        chunks = self.split_long_form_text(str(payload["text"]), chunk_chars)
        if len(chunks) < 2:
            self.proxy_fish(payload, switched_seconds=switched_seconds)
            return
        started_at = time.perf_counter()
        wavs: list[bytes] = []
        seed = payload.get("seed")
        for index, chunk in enumerate(chunks):
            chunk_payload = dict(payload)
            chunk_payload["text"] = chunk
            chunk_payload["format"] = "wav"
            chunk_payload["streaming"] = False
            if isinstance(seed, int):
                chunk_payload["seed"] = seed + index
            audio, _content_type = self.request_fish(chunk_payload)
            wavs.append(audio)
        self.send_audio(
            self.merge_wavs(wavs),
            "audio/wav",
            time.perf_counter() - started_at + switched_seconds,
            extra_headers={
                "X-Model-Switch-Seconds": f"{switched_seconds:.2f}",
                "X-Long-Form-Chunks": str(len(chunks)),
            },
        )

    def proxy_mlx_speech(
        self, payload: dict[str, Any], *, bridge_reference_cache: str = "none"
    ) -> None:
        request = urllib.request.Request(
            FISH_MLX_SPEECH_TTS_URL,
            data=json_bytes(payload),
            headers={"Content-Type": "application/json", "Accept": "audio/wav"},
            method="POST",
        )
        started_at = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                audio = response.read()
                content_type = response.headers.get("Content-Type", "audio/wav")
                diagnostics = {
                    key: response.headers[key]
                    for key in (
                        "X-Generated-Tokens",
                        "X-Prompt-Seconds",
                        "X-Prefill-Seconds",
                        "X-Autoregressive-Seconds",
                        "X-Codec-Seconds",
                        "X-Serialization-Seconds",
                        "X-Reference-Cache",
                        "X-Reference-Preparation-Seconds",
                    )
                    if response.headers.get(key) is not None
                }
                diagnostics["X-Bridge-Reference-Cache"] = bridge_reference_cache
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"MLX S2 Fish Speech returned {exc.code}: {detail[:400]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                "MLX S2 is not prepared. Run scripts/bootstrap-mlx-speech.sh and restart the lab."
            ) from exc
        self.send_audio(
            audio, content_type, time.perf_counter() - started_at, extra_headers=diagnostics
        )

    def send_json(self, value: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        encoded = json_bytes(value)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def send_audio(
        self,
        audio: bytes,
        content_type: str,
        elapsed: float,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type.split(";")[0])
        self.send_header("Content-Length", str(len(audio)))
        self.send_header("X-Generation-Seconds", f"{elapsed:.2f}")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(audio)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the local S2 Speech Playground")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost"}:
        parser.error("S2 Speech Playground only binds to localhost. Use an SSH tunnel for remote access.")
    try:
        validate_local_backends()
    except ValueError as exc:
        parser.error(str(exc))

    mimetypes.add_type("application/javascript", ".js")
    server = ThreadingHTTPServer((args.host, args.port), LabHandler)
    print(f"S2 Speech Playground: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
