#!/usr/bin/env python3
"""Small OpenAI-compatible HTTP server for the XDNA1 SmolLM2 runtime."""

import argparse
from collections import defaultdict, deque
from contextlib import closing
from dataclasses import dataclass
import gc
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import multiprocessing
import os
from pathlib import Path
import select
import signal
import socket
import ssl
import sys
import threading
import time
import uuid
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent
try:
    from .model_catalog import DEFAULT_MODEL_ID, discover_models
except ImportError:
    from model_catalog import DEFAULT_MODEL_ID, discover_models

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from context_window import (  # noqa: E402
    DEFAULT_CONTEXT_LENGTH,
    resolve_context_length,
    validate_context_length,
)
from runtime.sampling import GREEDY, SamplingParams  # noqa: E402
from runtime.stopping import normalize_logprobs, normalize_stop  # noqa: E402


def _completion_id():
    """Create an opaque identifier for one chat completion."""
    return f"chatcmpl-{uuid.uuid4().hex}"


def _validate_messages(value):
    """Validate supported roles and bounded text-only message content."""
    if not isinstance(value, list) or not value:
        raise ValueError("messages must be a non-empty array")
    messages = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("each message must be an object")
        role = item.get("role")
        content = item.get("content")
        if not isinstance(role, str) or role not in {"system", "user", "assistant"}:
            raise ValueError(f"unsupported message role: {role!r}")
        if not isinstance(content, str):
            raise ValueError("message content must be a string")
        if len(content) > 32_768:
            raise ValueError("message content exceeds 32768 characters")
        messages.append({"role": role, "content": content})
    return messages


def _validate_completion_options(request):
    """Validate protocol types before admitting any inference work."""
    model = request.get("model")
    if model is not None and (not isinstance(model, str) or not model):
        raise ValueError("model must be a non-empty string")
    if "max_tokens" in request and "max_completion_tokens" in request:
        raise ValueError(
            "max_tokens and max_completion_tokens are mutually exclusive"
        )
    token_field = (
        "max_completion_tokens"
        if "max_completion_tokens" in request
        else "max_tokens"
    )
    requested = request.get(token_field, 16)
    if type(requested) is not int or requested <= 0:
        raise ValueError(f"{token_field} must be a positive integer")
    n = request.get("n", 1)
    if type(n) is not int or n < 1 or n > 8:
        raise ValueError("n must be an integer between 1 and 8")
    stream = request.get("stream", False)
    if type(stream) is not bool:
        raise ValueError("stream must be a boolean")
    options = request.get("stream_options")
    if options is not None:
        if not isinstance(options, dict):
            raise ValueError("stream_options must be an object")
        if not stream:
            raise ValueError("stream_options requires stream=true")
        if set(options) - {"include_usage"}:
            raise ValueError("unsupported stream_options field")
        if type(options.get("include_usage", False)) is not bool:
            raise ValueError("stream_options.include_usage must be a boolean")
    return requested, n, bool(options and options.get("include_usage"))


def _validate_prompt(value):
    """Validate prompt for text completions (string or non-empty list of strings)."""
    if value is None:
        raise ValueError("prompt is required")
    if isinstance(value, str):
        if not value:
            raise ValueError("prompt cannot be empty")
        if len(value) > 32_768:
            raise ValueError("prompt exceeds 32768 characters")
        return value
    if isinstance(value, list) and value:
        if len(value) > 1:
            raise ValueError("only a single prompt per request is supported")
        prompt = value[0]
        if not isinstance(prompt, str):
            raise ValueError("each prompt in array must be a string")
        if not prompt:
            raise ValueError("prompt in array cannot be empty")
        if len(prompt) > 32_768:
            raise ValueError("prompt item exceeds 32768 characters")
        return prompt
    raise ValueError("prompt must be a non-empty string or array of strings")


def _validate_output_options(request):
    """Validate ``stop`` and log-probability options.

    Returns ``(stop, top_logprobs)`` where ``stop`` is a tuple of strings and
    ``top_logprobs`` is ``None`` when log probabilities were not requested.
    """
    stop = normalize_stop(request.get("stop"))
    enabled = request.get("logprobs", False)
    if enabled is None:
        enabled = False
    if type(enabled) is not bool:
        raise ValueError("logprobs must be a boolean")
    top = request.get("top_logprobs")
    if top is not None and not enabled:
        raise ValueError("top_logprobs requires logprobs=true")
    if not enabled:
        return stop, None
    return stop, normalize_logprobs(0 if top is None else top)


def _usage(stats):
    """Translate decoder token counts into the OpenAI usage structure."""
    prompt = int(stats.get("prompt_tokens", 0))
    completion = int(stats.get("generated_tokens", 0))
    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }
    if "cached_prompt_tokens" in stats:
        usage["prompt_tokens_details"] = {
            "cached_tokens": int(stats["cached_prompt_tokens"])
        }
    return usage


def _accumulate_usage(total, stats):
    total["prompt_tokens"] += stats.get("prompt_tokens", 0)
    total["generated_tokens"] += stats.get("generated_tokens", 0)
    if "cached_prompt_tokens" in stats:
        total["cached_prompt_tokens"] = (
            total.get("cached_prompt_tokens", 0) + stats["cached_prompt_tokens"]
        )


def _generation_options(sampling=None, stop=None, logprobs=None):
    """Keyword arguments for ``generate_messages``, omitting unused options.

    Decoders that predate an option are still driven with their historical
    signature as long as a request does not use that option.
    """
    options = {}
    if sampling is not None:
        options["sampling"] = sampling
    if stop:
        options["stop"] = list(stop)
    if logprobs is not None:
        options["logprobs"] = logprobs
    return options


OPENAPI_SPEC = {
    "openapi": "3.1.0",
    "info": {
        "title": "HawkPoint NPU LLM API",
        "description": "OpenAI-compatible LLM serving API accelerated by AMD Ryzen AI (HawkPoint) XDNA1 NPU.",
        "version": "1.0.0",
    },
    "paths": {
        "/": {
            "get": {
                "summary": "Root Service Information",
                "responses": {"200": {"description": "Service status and endpoint index"}},
            }
        },
        "/openapi.json": {
            "get": {
                "summary": "OpenAPI 3.1.0 Specification",
                "responses": {"200": {"description": "OpenAPI JSON schema"}},
            }
        },
        "/health": {
            "get": {
                "summary": "Liveness Probe",
                "responses": {"200": {"description": "Service is alive"}},
            }
        },
        "/health/live": {
            "get": {
                "summary": "Kubernetes Liveness Probe",
                "responses": {"200": {"description": "Service is alive"}},
            }
        },
        "/ready": {
            "get": {
                "summary": "Readiness Probe",
                "responses": {
                    "200": {"description": "Inference worker is ready"},
                    "503": {"description": "Inference worker is starting or draining"},
                },
            }
        },
        "/health/ready": {
            "get": {
                "summary": "Kubernetes Readiness Probe",
                "responses": {
                    "200": {"description": "Inference worker is ready"},
                    "503": {"description": "Inference worker is starting or draining"},
                },
            }
        },
        "/metrics": {
            "get": {
                "summary": "OpenMetrics / Prometheus Telemetry",
                "security": [{"bearerAuth": []}],
                "responses": {"200": {"description": "Prometheus metric exposition text"}},
            }
        },
        "/v1/models": {
            "get": {
                "summary": "List Models",
                "security": [{"bearerAuth": []}],
                "responses": {"200": {"description": "List of installed models"}},
            }
        },
        "/v1/models/{model_id}": {
            "get": {
                "summary": "Retrieve Model",
                "parameters": [
                    {"name": "model_id", "in": "path", "required": True, "schema": {"type": "string"}}
                ],
                "security": [{"bearerAuth": []}],
                "responses": {
                    "200": {"description": "Model metadata"},
                    "404": {"description": "Model not found"},
                },
            }
        },
        "/v1/chat/completions": {
            "post": {
                "summary": "Create Chat Completion",
                "security": [{"bearerAuth": []}],
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "model": {"type": "string"},
                                    "messages": {"type": "array", "items": {"type": "object"}},
                                    "stream": {"type": "boolean", "default": False},
                                    "max_tokens": {"type": "integer"},
                                    "temperature": {"type": "number"},
                                    "top_p": {"type": "number"},
                                    "repetition_penalty": {"type": "number"},
                                    "logit_bias": {
                                        "type": "object",
                                        "propertyNames": {"pattern": "^[0-9]+$"},
                                        "maxProperties": 1024,
                                        "additionalProperties": {"type": "number", "minimum": -100, "maximum": 100},
                                        "description": "Per-token additive logit bias keyed by token id.",
                                    },
                                    "seed": {"type": "integer"},
                                    "n": {"type": "integer", "default": 1},
                                    "stream_options": {"type": "object"},
                                },
                                "required": ["messages"],
                            }
                        }
                    },
                },
                "responses": {
                    "200": {"description": "Successful completion"},
                    "400": {"description": "Invalid parameter request"},
                    "429": {"description": "Rate limited or concurrency saturated"},
                    "503": {"description": "Server unavailable / draining"},
                },
            }
        },
        "/v1/completions": {
            "post": {
                "summary": "Create Text Completion",
                "security": [{"bearerAuth": []}],
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "model": {"type": "string"},
                                    "prompt": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 1}]},
                                    "stream": {"type": "boolean", "default": False},
                                    "max_tokens": {"type": "integer"},
                                    "temperature": {"type": "number"},
                                    "top_p": {"type": "number"},
                                    "repetition_penalty": {"type": "number"},
                                    "logit_bias": {
                                        "type": "object",
                                        "propertyNames": {"pattern": "^[0-9]+$"},
                                        "maxProperties": 1024,
                                        "additionalProperties": {"type": "number", "minimum": -100, "maximum": 100},
                                        "description": "Per-token additive logit bias keyed by token id.",
                                    },
                                    "seed": {"type": "integer"},
                                    "n": {"type": "integer", "default": 1},
                                    "echo": {"type": "boolean", "default": False},
                                    "best_of": {"type": "integer"},
                                    "stream_options": {"type": "object"},
                                },
                                "required": ["prompt"],
                            }
                        }
                    },
                },
                "responses": {
                    "200": {"description": "Successful text completion"},
                    "400": {"description": "Invalid parameter request"},
                    "429": {"description": "Rate limited or concurrency saturated"},
                    "503": {"description": "Server unavailable / draining"},
                },
            }
        },
    },
    "components": {
        "securitySchemes": {
            "bearerAuth": {
                "type": "http",
                "scheme": "bearer",
                "bearerFormat": "API Key",
            }
        }
    },
}


@dataclass(frozen=True)
class ServerConfig:
    api_key: str
    cors_origins: tuple = (
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    )
    max_body_bytes: int = 1_048_576
    request_timeout: float = 120.0
    queue_capacity: int = 2
    rate_limit_per_minute: int = 30
    graceful_shutdown_timeout: float = 130.0


class InferenceTracker:
    """Reject new inference during shutdown and wait for admitted work."""

    def __init__(self):
        """Initialize atomic admission and drain coordination."""
        self._active = 0
        self._draining = False
        self._condition = threading.Condition()

    @property
    def draining(self):
        """Return whether new inference admission has been disabled."""
        with self._condition:
            return self._draining

    @property
    def active(self):
        """Return the number of admitted requests, including queued work."""
        with self._condition:
            return self._active

    def try_enter(self):
        """Atomically admit a request unless shutdown has begun."""
        with self._condition:
            if self._draining:
                return False
            self._active += 1
            return True

    def leave(self):
        """Release one admission and notify drain waiters when all work ends."""
        with self._condition:
            if self._active <= 0:
                raise RuntimeError("inference tracker leave without enter")
            self._active -= 1
            if self._active == 0:
                self._condition.notify_all()

    def begin_shutdown(self):
        """Permanently disable new admission and notify drain waiters."""
        with self._condition:
            self._draining = True
            self._condition.notify_all()

    def wait(self, timeout):
        """Wait up to timeout seconds for all admitted inference to finish."""
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._active:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True


class RateLimiter:
    def __init__(self, requests_per_minute, clock=time.monotonic):
        """Initialize client histories and an injectable monotonic clock."""
        self.limit = requests_per_minute
        self._clock = clock
        self._requests = defaultdict(deque)
        self._lock = threading.Lock()
        self._next_cleanup = 0.0

    def allow(self, client):
        """Apply a rolling one-minute client limit and periodically prune idle clients."""
        if self.limit <= 0:
            return True
        now = self._clock()
        with self._lock:
            if now >= self._next_cleanup:
                stale = [
                    key
                    for key, entries in self._requests.items()
                    if not entries or now - entries[-1] >= 60
                ]
                for key in stale:
                    del self._requests[key]
                self._next_cleanup = now + 60
            history = self._requests[client]
            while history and now - history[0] >= 60:
                history.popleft()
            if len(history) >= self.limit:
                return False
            history.append(now)
            return True


class ServerMetrics:
    """Thread-safe Prometheus / OpenMetrics collector for the API server."""

    def __init__(self):
        self._lock = threading.Lock()
        self.requests_total = defaultdict(int)
        self.tokens_generated_total = defaultdict(int)
        self.prompt_tokens_total = defaultdict(int)
        self.inference_duration_seconds = defaultdict(lambda: [0.0, 0])

    def record_request(self, endpoint, status):
        """Record an incoming HTTP request endpoint and response status."""
        with self._lock:
            self.requests_total[(str(endpoint), int(status))] += 1

    def record_inference(
        self,
        model,
        prompt_tokens=0,
        generated_tokens=0,
        duration_seconds=0.0,
    ):
        """Record token counts and execution duration for an inference run."""
        with self._lock:
            self.tokens_generated_total[str(model)] += int(generated_tokens)
            self.prompt_tokens_total[str(model)] += int(prompt_tokens)
            entry = self.inference_duration_seconds[str(model)]
            entry[0] += float(duration_seconds)
            entry[1] += 1

    def export_openmetrics(self, active_requests=0, worker_restarts=0):
        """Format metrics in standard OpenMetrics / Prometheus text exposition format."""
        with self._lock:
            lines = [
                "# HELP hawkpoint_api_requests_total Total HTTP requests handled by the API server.",
                "# TYPE hawkpoint_api_requests_total counter",
            ]
            for (endpoint, status), count in sorted(self.requests_total.items()):
                lines.append(f'hawkpoint_api_requests_total{{endpoint="{endpoint}",status="{status}"}} {count}')

            lines.extend([
                "# HELP hawkpoint_api_active_requests Number of requests currently being processed.",
                "# TYPE hawkpoint_api_active_requests gauge",
                f"hawkpoint_api_active_requests {active_requests}",
                "# HELP hawkpoint_worker_restarts_total Number of times the background inference worker restarted.",
                "# TYPE hawkpoint_worker_restarts_total counter",
                f"hawkpoint_worker_restarts_total {worker_restarts}",
                "# HELP hawkpoint_prompt_tokens_total Total prompt tokens processed.",
                "# TYPE hawkpoint_prompt_tokens_total counter",
            ])
            for model, count in sorted(self.prompt_tokens_total.items()):
                lines.append(f'hawkpoint_prompt_tokens_total{{model="{model}"}} {count}')

            lines.extend([
                "# HELP hawkpoint_tokens_generated_total Total tokens generated by the inference engine.",
                "# TYPE hawkpoint_tokens_generated_total counter",
            ])
            for model, count in sorted(self.tokens_generated_total.items()):
                lines.append(f'hawkpoint_tokens_generated_total{{model="{model}"}} {count}')

            lines.extend([
                "# HELP hawkpoint_inference_duration_seconds Total time spent in inference.",
                "# TYPE hawkpoint_inference_duration_seconds summary",
            ])
            for model, (duration_sum, count) in sorted(self.inference_duration_seconds.items()):
                lines.append(f'hawkpoint_inference_duration_seconds_count{{model="{model}"}} {count}')
                lines.append(f'hawkpoint_inference_duration_seconds_sum{{model="{model}"}} {duration_sum:.4f}')

            lines.append("# EOF\n")
            return "\n".join(lines)


class CompletionEngine:
    """Lazily load selected models and serialize access to one physical NPU."""

    def __init__(self, models, decoder_factory=None):
        """Normalize installed model records and initialize serialized decoder ownership."""
        if not models:
            raise ValueError("no converted models were found")
        self.models = {}
        for model_id, record in models.items():
            if hasattr(record, "generate_messages"):
                record = {
                    "decoder": record,
                    "display_name": model_id,
                    "context_length": record.context_length,
                }
            self.models[model_id] = dict(record)
        self.default_model_id = (
            DEFAULT_MODEL_ID
            if DEFAULT_MODEL_ID in self.models
            else next(iter(self.models))
        )
        self.decoder_factory = decoder_factory
        self._active_model_id = None
        self._active_decoder = None
        self.lock = threading.Lock()

    def model_list(self):
        """Return OpenAI-compatible metadata for every installed model."""
        return [
            {
                "id": model_id,
                "object": "model",
                "created": 0,
                "owned_by": "local",
                "name": record.get("display_name", model_id),
            }
            for model_id, record in self.models.items()
        ]

    def model_info(self, model_id):
        """Return metadata for one installed model, or None if absent."""
        if model_id not in self.models:
            return None
        record = self.models[model_id]
        return {
            "id": model_id,
            "object": "model",
            "created": 0,
            "owned_by": "local",
            "name": record.get("display_name", model_id),
        }

    def has_model(self, model_id):
        """Check whether the requested model is present in the catalog."""
        return model_id in self.models

    def context_length(self, model_id):
        """Return the context this model would actually decode with.

        ``HAWKPOINT_CONTEXT`` overrides the model's declaration inside the
        decoder, so the per-request token limit has to apply the same rule;
        otherwise a shorter override passes validation here and fails later.
        A decoder supplied ready-made already settled its context.
        """
        record = self.models[model_id]
        if "decoder" in record:
            return int(record["decoder"].context_length)
        declared = record.get("context_length", DEFAULT_CONTEXT_LENGTH)
        try:
            return resolve_context_length(declared)
        except (TypeError, ValueError):
            # An unusable override fails the decoder loudly when it loads; the
            # token limit falls back to what the model itself declares.
            return validate_context_length(int(declared))

    def _close_active(self):
        """Deterministically release the currently loaded decoder, if any.

        The active decoder owns the physical NPU's XRT hardware contexts. They
        must be released before another model loads (or when the worker exits),
        otherwise the driver's system-wide context pool leaks and eventually
        fails ``CREATE_HWCTX``. Never rely on garbage collection alone here.
        """
        decoder = self._active_decoder
        self._active_decoder = None
        self._active_model_id = None
        if decoder is not None:
            close = getattr(decoder, "close", None)
            if close is not None:
                close()
        gc.collect()

    def _load(self, model_id):
        """Reuse the active decoder or close it before loading and warming another."""
        record = self.models[model_id]
        if "decoder" in record:
            return record["decoder"]
        if self._active_model_id == model_id:
            return self._active_decoder
        if self.decoder_factory is None:
            raise RuntimeError("no decoder factory configured")
        # Release the previous model's NPU/XRT context before loading the next.
        self._close_active()
        print(f"Loading {model_id} from {record['path']} on XDNA1...", flush=True)
        self._active_decoder = self.decoder_factory(record["path"])
        warmup = getattr(self._active_decoder, "warmup", None)
        if warmup is not None:
            print(f"Warming {model_id}...", flush=True)
            warmup()
        self._active_model_id = model_id
        return self._active_decoder

    def close(self):
        """Release any loaded decoder and its NPU/XRT resources."""
        self._close_active()

    def prewarm_default(self):
        """Load and warm the default model before admitting normal traffic."""
        with self.lock:
            self._load(self.default_model_id)

    @property
    def ready(self):
        """Report readiness for the in-process test engine."""
        return True

    def generate(
        self,
        model_id,
        messages,
        max_tokens,
        timeout=None,
        sampling=None,
        stop=None,
        logprobs=None,
    ):
        """Serialize model inference and yield text chunks with final statistics."""
        with self.lock:
            decoder = self._load(model_id)
            options = _generation_options(sampling, stop, logprobs)
            if isinstance(messages, str):
                if hasattr(decoder, "generate_text"):
                    yield from decoder.generate_text(
                        messages, max_tokens, **options
                    )
                elif hasattr(decoder, "generate"):
                    yield from decoder.generate(messages, max_tokens, **options)
                else:
                    yield from decoder.generate_messages(
                        [{"role": "user", "content": messages}],
                        max_tokens,
                        **options,
                    )
            else:
                yield from decoder.generate_messages(
                    messages,
                    max_tokens,
                    **options,
                )


class InferenceTimeout(TimeoutError):
    pass


def _worker_loop(models, decoder_factory, connection):
    """Serve parent commands and release decoder resources on worker exit."""
    engine = CompletionEngine(models, decoder_factory=decoder_factory)
    try:
        while True:
            command = connection.recv()
            if command["op"] == "close":
                return
            try:
                if command["op"] == "prewarm":
                    engine.prewarm_default()
                    connection.send(("done", None))
                    continue
                # Options are revalidated here rather than trusted from the
                # parent process, like the sampling parameters.
                stop = normalize_stop(command.get("stop"))
                logprobs = normalize_logprobs(command.get("logprobs"))
                for chunk in engine.generate(
                    command["model"],
                    command["messages"],
                    command["max_tokens"],
                    sampling=command.get("sampling"),
                    stop=stop,
                    logprobs=logprobs,
                ):
                    connection.send(("chunk", tuple(chunk)))
                connection.send(("done", None))
            except Exception as exc:
                logging.exception("inference worker failed")
                connection.send(("error", type(exc).__name__))
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        try:
            engine.close()
        except Exception:
            logging.exception("failed to release NPU resources on worker exit")
        connection.close()


class ProcessCompletionEngine:
    """Run the NPU/XRT context in a killable, restartable worker process."""

    def __init__(self, models, decoder_factory, timeout=120):
        """Initialize the spawn context and independent generation/lifecycle locks."""
        catalog = CompletionEngine(models, decoder_factory=decoder_factory)
        self.models = catalog.models
        self.default_model_id = catalog.default_model_id
        self.decoder_factory = decoder_factory
        self.timeout = timeout
        self._context = multiprocessing.get_context("spawn")
        self._process = None
        self._connection = None
        self._lock = threading.Lock()
        self._ready = False
        self.worker_restarts = 0
        # Worker ownership must be independent of the lock held across yields.
        self._lifecycle_lock = threading.RLock()
        self._closed = False
        # Workers that survived terminate/kill are retried on later teardown
        # instead of raising while closing an alive process handle.
        self._retired_processes = []

    def model_list(self):
        """Return OpenAI-compatible metadata for every installed model."""
        return CompletionEngine(self.models).model_list()

    def model_info(self, model_id):
        """Return metadata for one installed model, or None if absent."""
        return CompletionEngine(self.models).model_info(model_id)

    def has_model(self, model_id):
        """Check whether the requested model is present in the catalog."""
        return model_id in self.models

    def context_length(self, model_id):
        """Return the context this model would actually decode with."""
        declared = self.models[model_id].get(
            "context_length", DEFAULT_CONTEXT_LENGTH
        )
        try:
            return resolve_context_length(declared)
        except (TypeError, ValueError):
            return validate_context_length(int(declared))

    @property
    def ready(self):
        """Return readiness without racing worker teardown."""
        with self._lifecycle_lock:
            return (
                not self._closed and self._ready
                and self._process is not None and self._process.is_alive()
            )

    def _start(self):
        """Start a worker unless shutdown has permanently closed this engine."""
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("inference engine is closed")
            self._start_locked()

    def _start_locked(self):
        """Create worker and pipe while holding lifecycle ownership."""
        self._reap_retired_locked()
        if self._process is not None and self._process.is_alive():
            return
        if self._process is not None:
            self._terminate_locked(count_restart=True)
        if self._retired_processes:
            raise RuntimeError(
                "previous inference worker is still running; "
                "NPU contexts are not released"
            )
        parent, child = self._context.Pipe()
        self._process = self._context.Process(
            target=_worker_loop,
            args=(self.models, self.decoder_factory, child),
            daemon=True,
            name="hawkpoint-npu-worker",
        )
        self._process.start()
        child.close()
        self._connection = parent
        self._ready = False

    def _terminate(self, count_restart=True):
        """Serialize worker disposal against cancellation and startup."""
        with self._lifecycle_lock:
            self._terminate_locked(count_restart and not self._closed)

    def _retire_process_locked(self, process):
        """Stop and reap one worker; close only after it exits.

        Cleanup must never raise: the caller may already be handling an
        inference error, and a still-running process cannot be closed.
        """
        try:
            if process.is_alive():
                try:
                    process.terminate()
                except (OSError, ValueError):
                    logging.exception("failed to terminate inference worker")
                process.join(timeout=5)
            if process.is_alive():
                try:
                    process.kill()
                except (OSError, ValueError):
                    logging.exception("failed to kill inference worker")
                process.join(timeout=5)
            if process.is_alive():
                return False
            process.close()
            return True
        except (OSError, ValueError):
            logging.exception("failed to close inference worker handle")
            return not process.is_alive()

    def _reap_retired_locked(self):
        """Retry cleanup for workers that outlived their termination budget."""
        still_alive = []
        for process in self._retired_processes:
            if process.is_alive() or not self._retire_process_locked(process):
                if process.is_alive():
                    still_alive.append(process)
        self._retired_processes = still_alive

    def _terminate_locked(self, count_restart):
        """Dispose the worker with bounded terminate/kill waits."""
        self._ready = False
        if self._connection is not None:
            try:
                self._connection.close()
            except (OSError, ValueError):
                logging.exception("failed to close inference worker pipe")
            self._connection = None
        if self._process is not None:
            process = self._process
            self._process = None
            if not self._retire_process_locked(process):
                logging.warning(
                    "inference worker did not exit; deferring handle cleanup"
                )
                self._retired_processes.append(process)
        self._reap_retired_locked()
        if count_restart:
            self.worker_restarts += 1

    def _safe_terminate(self):
        """Terminate without masking the inference error being handled."""
        try:
            self._terminate()
        except Exception:
            logging.exception("failed to clean up inference worker")

    def _receive(self, deadline):
        """Wait on a stable pipe reference and normalize cancellation errors."""
        remaining = deadline - time.monotonic()
        connection = self._connection
        if connection is None:
            raise RuntimeError("inference engine is closed")
        try:
            if remaining <= 0 or not connection.poll(remaining):
                self._safe_terminate()
                raise InferenceTimeout("inference worker exceeded its deadline")
            return connection.recv()
        except InferenceTimeout:
            raise
        except (EOFError, OSError, ValueError) as exc:
            self._safe_terminate()
            raise RuntimeError("inference worker exited unexpectedly") from exc

    def prewarm_default(self):
        """Load and warm the default model before admitting normal traffic."""
        with self._lock:
            self._send_command({"op": "prewarm"})
            kind, _ = self._receive(time.monotonic() + self.timeout)
            if kind != "done":
                self._terminate()
                raise RuntimeError("inference worker prewarm failed")
            self._ready = True

    def generate(
        self,
        model_id,
        messages,
        max_tokens,
        timeout=None,
        sampling=None,
        stop=None,
        logprobs=None,
    ):
        """Serialize model inference and yield text chunks with final statistics."""
        budget = self.timeout if timeout is None else timeout
        deadline = time.monotonic() + budget
        if budget <= 0 or not self._lock.acquire(timeout=budget):
            raise InferenceTimeout("inference request exceeded its deadline while queued")
        try:
            if time.monotonic() >= deadline:
                raise InferenceTimeout("inference request exceeded its deadline while queued")
            self._send_command(
                {
                    "op": "generate",
                    "model": model_id,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    # Sent as a plain dict, never a live object, and revalidated
                    # inside the worker before it reaches the decoder.
                    "sampling": sampling,
                    "stop": list(stop) if stop else None,
                    "logprobs": logprobs,
                }
            )
            try:
                while True:
                    kind, payload = self._receive(deadline)
                    if kind == "chunk":
                        yield payload
                    elif kind == "done":
                        self._ready = True
                        return
                    else:
                        self._safe_terminate()
                        raise RuntimeError("inference worker request failed")
            except GeneratorExit:
                self._safe_terminate()
                raise
        finally:
            self._lock.release()

    def _send_command(self, command):
        """Start and dispatch atomically against permanent engine cancellation."""
        with self._lifecycle_lock:
            self._start()
            try:
                self._connection.send(command)
            except (BrokenPipeError, EOFError, OSError, ValueError) as exc:
                self._safe_terminate()
                raise RuntimeError("inference worker exited unexpectedly") from exc

    def close(self):
        """Close an idle engine; use abort when the drain deadline expires."""
        with self._lock:
            if self._process is None:
                return
            try:
                self._connection.send({"op": "close"})
                self._process.join(timeout=5)
            except (BrokenPipeError, OSError):
                pass
            finally:
                self._terminate(count_restart=False)

    def abort(self):
        """Cancel inference without waiting for its generation lock.

        Closing is permanent so already queued calls cannot recreate a worker.
        Lifecycle locking keeps pipe/process disposal single-owner; cleanup
        uses at most the existing two five-second process waits.
        """
        with self._lifecycle_lock:
            self._closed = True
            self._terminate_locked(count_restart=False)


@dataclass(frozen=True)
class NPUDecoderFactory:
    npu_layers: int | None = None
    npu_percent: float | None = None

    def __call__(self, path):
        """Construct an NPU decoder with the selected layer-offload configuration."""
        from runtime.generate import NPUDecoder

        metadata = json.loads((Path(path) / "metadata.json").read_text())
        layers = int(metadata["layers"])
        selected = self.npu_layers
        if self.npu_percent is not None:
            selected = round(layers * self.npu_percent / 100.0)
        return NPUDecoder(path, npu_layers=selected)


def _declared_context_length(model_dir):
    """Context a converted model declares, or the runtime default."""
    try:
        metadata = json.loads((Path(model_dir) / "metadata.json").read_text())
        return validate_context_length(
            int(metadata.get("context_length", DEFAULT_CONTEXT_LENGTH))
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return DEFAULT_CONTEXT_LENGTH


def make_handler(engine, config=None, metrics=None):
    """Build handlers sharing authentication, admission, metrics, and drain state."""
    config = config or ServerConfig(api_key="test-only")
    metrics = metrics or ServerMetrics()
    slots = threading.BoundedSemaphore(config.queue_capacity + 1)
    limiter = RateLimiter(config.rate_limit_per_minute)
    inference_tracker = InferenceTracker()

    class Handler(BaseHTTPRequestHandler):
        server_version = "HawkPointNPU/1.0"
        tracker = inference_tracker
        server_config = config
        server_metrics = metrics

        def setup(self):
            """Initialize request identity and apply the socket idle timeout."""
            super().setup()
            self.request_id = f"req-{uuid.uuid4().hex}"
            self._current_endpoint = "/unknown"
            # Bound header/body reads too, before inference admission.
            self.connection.settimeout(config.request_timeout)

        def log_message(self, fmt, *args):
            """Write an access-log entry correlated with the response request ID."""
            sys.stderr.write(
                f"[{self.log_date_time_string()}] {self.request_id} "
                f"{self.address_string()} "
                f"{fmt % args}\n"
            )

        def _cors(self):
            """Allow browser access only for an explicitly configured origin."""
            origin = self.headers.get("Origin")
            if origin and origin in config.cors_origins:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")

        def _common_headers(self):
            """Attach diagnostic, cache-control, and browser-visible headers."""
            self.send_header("X-Request-ID", self.request_id)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Access-Control-Expose-Headers",
                "X-Request-ID, Retry-After",
            )

        def _client_disconnected(self):
            """Return True when the peer has closed its plain socket.

            TLS sockets cannot be peeked safely: recv with MSG_PEEK raises on
            SSLSocket, and reading would consume protocol data such as a
            KeyUpdate. Closed TLS peers are detected by the failed SSE write.
            """
            if isinstance(self.connection, ssl.SSLSocket):
                return False
            try:
                readable, _, _ = select.select([self.connection], [], [], 0)
                if not readable:
                    return False
                return self.connection.recv(1, socket.MSG_PEEK) == b""
            except (OSError, ValueError):
                return True

        def _headers(self, status=200, content_type="application/json"):
            """Start an empty or streaming response, disabling SSE proxy buffering."""
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self._common_headers()
            if content_type == "text/event-stream":
                self.send_header("X-Accel-Buffering", "no")
            self._cors()
            self.send_header(
                "Access-Control-Allow-Headers",
                "Authorization, Content-Type",
            )
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()

        def _json(self, payload, status=200, extra_headers=None):
            """Serialize one JSON response with its length and optional extra headers."""
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self._common_headers()
            for name, value in (extra_headers or {}).items():
                self.send_header(name, value)
            self._cors()
            self.end_headers()
            self.wfile.write(body)

        def _error(
            self,
            message,
            status=400,
            error_type="invalid_request_error",
            extra_headers=None,
        ):
            """Return a structured API error with a chosen HTTP status."""
            endpoint = getattr(self, "_current_endpoint", "/unknown")
            metrics.record_request(endpoint, status)
            self._json(
                {
                    "error": {
                        "message": str(message),
                        "type": error_type,
                    }
                },
                status,
                extra_headers,
            )

        def _authorized(self):
            """Check the bearer token in constant time or send an authentication error."""
            supplied = self.headers.get("Authorization", "")
            expected = f"Bearer {config.api_key}"
            if hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
                return True
            self._error("missing or invalid bearer token", 401, "authentication_error")
            return False

        def do_OPTIONS(self):
            """Return the supported CORS preflight methods and headers."""
            self._headers(204)

        def do_GET(self):
            """Serve liveness, readiness, OpenMetrics, and authenticated model metadata routes."""
            path = urlsplit(self.path).path.rstrip("/")
            self._current_endpoint = "/unknown"
            if path in ("", "/"):
                self._current_endpoint = "/"
                metrics.record_request("/", 200)
                self._json(
                    {
                        "service": "hawkpoint-npu-api",
                        "version": "1.0",
                        "status": "ready" if (engine.ready and not inference_tracker.draining) else "not_ready",
                        "endpoints": [
                            "/openapi.json",
                            "/health",
                            "/health/live",
                            "/ready",
                            "/health/ready",
                            "/metrics",
                            "/v1/models",
                            "/v1/chat/completions",
                            "/v1/completions",
                        ],
                    }
                )
                return
            if path in ("/openapi.json", "/v1/openapi.json"):
                self._current_endpoint = "/openapi.json"
                metrics.record_request("/openapi.json", 200)
                self._json(OPENAPI_SPEC)
                return
            if path in ("/health", "/health/live"):
                self._current_endpoint = "/health"
                metrics.record_request("/health", 200)
                self._json(
                    {
                        "status": "ok",
                        "service": "hawkpoint-npu-api",
                    }
                )
                return
            if path in ("/ready", "/health/ready"):
                self._current_endpoint = "/ready"
                ready = engine.ready and not inference_tracker.draining
                status = 200 if ready else 503
                metrics.record_request("/ready", status)
                self._json(
                    {
                        "status": "ready" if ready else "not_ready",
                        "draining": inference_tracker.draining,
                        "active_requests": inference_tracker.active,
                        "models": list(engine.models),
                        "device": "npu1",
                        "worker_restarts": getattr(engine, "worker_restarts", 0),
                    },
                    status,
                )
                return
            if path == "/metrics":
                self._current_endpoint = "/metrics"
                if not self._authorized():
                    return
                output = metrics.export_openmetrics(
                    active_requests=inference_tracker.active,
                    worker_restarts=getattr(engine, "worker_restarts", 0),
                )
                body = output.encode("utf-8")
                metrics.record_request("/metrics", 200)
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self._common_headers()
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/v1/models":
                self._current_endpoint = "/v1/models"
                if not self._authorized():
                    return
                metrics.record_request("/v1/models", 200)
                self._json(
                    {
                        "object": "list",
                        "data": engine.model_list(),
                    }
                )
                return
            if path.startswith("/v1/models/"):
                self._current_endpoint = "/v1/models/*"
                if not self._authorized():
                    return
                model_id = path.removeprefix("/v1/models/")
                model = engine.model_info(model_id)
                if model is None:
                    self._error(
                        f"model {model_id!r} is not installed",
                        404,
                        "model_not_found",
                    )
                    return
                metrics.record_request("/v1/models/*", 200)
                self._json(model)
                return
            self._current_endpoint = "/unknown"
            self._error("not found", 404)

        def do_POST(self):
            """Validate and admit a completion request before driving generation."""
            endpoint = urlsplit(self.path).path.rstrip("/")
            if endpoint not in ("/v1/chat/completions", "/v1/completions"):
                self._current_endpoint = "/unknown"
                self._error("not found", 404)
                return
            self._current_endpoint = endpoint
            if not self._authorized():
                return
            if inference_tracker.draining:
                self._error(
                    "server is shutting down",
                    503,
                    "server_unavailable",
                    {"Retry-After": "1"},
                )
                return
            client = self.client_address[0]
            if not limiter.allow(client):
                self._error(
                    "rate limit exceeded",
                    429,
                    "rate_limit_error",
                    {"Retry-After": "60"},
                )
                return
            try:
                raw_length = self.headers.get("Content-Length")
                if raw_length is None:
                    self._error("Content-Length is required", 411)
                    return
                length = int(raw_length)
                if length <= 0:
                    raise ValueError("request body cannot be empty")
                if length > config.max_body_bytes:
                    self._error("request body is too large", 413)
                    return
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("request body must be a JSON object")
                requested, n, include_usage = _validate_completion_options(request)
                stop, logprobs = _validate_output_options(request)
                is_text = endpoint == "/v1/completions"
                echo = False
                if is_text:
                    input_payload = _validate_prompt(request.get("prompt"))
                    echo = request.get("echo", False)
                    if not isinstance(echo, bool):
                        raise ValueError("echo must be a boolean")
                    suffix = request.get("suffix")
                    if suffix is not None:
                        raise ValueError("suffix is not supported")
                    best_of = request.get("best_of")
                    if best_of is not None:
                        if not isinstance(best_of, int) or best_of != n:
                            raise ValueError("best_of is not supported when different from n")
                else:
                    input_payload = _validate_messages(request.get("messages"))
                model_id = request.get("model") or engine.default_model_id
                if not engine.has_model(model_id):
                    self._error(
                        f"model {model_id!r} is not installed",
                        404,
                        "model_not_found",
                    )
                    return
                max_tokens = min(
                    requested,
                    engine.context_length(model_id) - 1,
                )
                params = SamplingParams.from_request(request)
                # A request that asks for nothing but the defaults keeps the
                # original greedy call path, so decoders that predate sampling
                # are still driven with their historical signature.
                sampling = None if params == GREEDY else params.to_dict()
            except (TimeoutError, socket.timeout):
                self._error("request body timed out", 408, "timeout_error")
                return
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._error(exc)
                return

            if not slots.acquire(blocking=False):
                self._error(
                    "NPU request queue is full",
                    429,
                    "server_overloaded",
                    {"Retry-After": "1"},
                )
                return
            if not inference_tracker.try_enter():
                slots.release()
                self._error(
                    "server is shutting down",
                    503,
                    "server_unavailable",
                    {"Retry-After": "1"},
                )
                return
            self.connection.settimeout(config.request_timeout)
            self._deadline = time.monotonic() + config.request_timeout
            output = {"stop": stop, "logprobs": logprobs}
            try:
                if is_text:
                    if request.get("stream", False):
                        self._stream_text(
                            model_id,
                            input_payload,
                            max_tokens,
                            n=n,
                            sampling=sampling,
                            include_usage=include_usage,
                            echo=echo,
                            **output,
                        )
                    else:
                        self._complete_text(
                            model_id,
                            input_payload,
                            max_tokens,
                            n=n,
                            sampling=sampling,
                            echo=echo,
                            **output,
                        )
                else:
                    if request.get("stream", False):
                        self._stream(
                            model_id,
                            input_payload,
                            max_tokens,
                            n=n,
                            sampling=sampling,
                            include_usage=include_usage,
                            **output,
                        )
                    else:
                        self._complete(
                            model_id,
                            input_payload,
                            max_tokens,
                            n=n,
                            sampling=sampling,
                            **output,
                        )
            finally:
                inference_tracker.leave()
                slots.release()

        def _generation(self, model_id, messages, max_tokens, sampling, stop, logprobs):
            """Start engine generation, forwarding only the options in use."""
            remaining = self._deadline - time.monotonic()
            if remaining <= 0:
                raise InferenceTimeout("inference request exceeded its deadline")
            return engine.generate(
                model_id,
                messages,
                max_tokens,
                timeout=remaining,
                **_generation_options(sampling, stop, logprobs),
            )

        def _complete(
            self,
            model_id,
            messages,
            max_tokens,
            n=1,
            sampling=None,
            stop=(),
            logprobs=None,
        ):
            """Collect one or more chat completions and return token usage or a sanitized error."""
            start_time = time.monotonic()
            choices = []
            total_stats = {"prompt_tokens": 0, "generated_tokens": 0}
            last_stats = {}
            for i in range(n):
                pieces = []
                entries = []
                stats = None
                try:
                    with closing(self._generation(
                        model_id, messages, max_tokens, sampling, stop, logprobs
                    )) as generation:
                        for text, final_stats, *extra in generation:
                            if time.monotonic() > self._deadline:
                                raise TimeoutError
                            pieces.append(text)
                            if extra:
                                entries.extend(extra[0])
                            if final_stats is not None:
                                stats = final_stats
                except (TimeoutError, socket.timeout):
                    self._error("inference request timed out", 504, "timeout_error")
                    return
                except Exception:
                    logging.exception("inference request failed")
                    self._error("internal inference error", 500, "server_error")
                    return
                stats = stats or {}
                last_stats = stats
                _accumulate_usage(total_stats, stats)
                finish_reason = stats.get("finish_reason", "stop")
                choices.append(
                    {
                        "index": i,
                        "message": {
                            "role": "assistant",
                            "content": "".join(pieces),
                        },
                        "logprobs": (
                            None
                            if logprobs is None
                            else {"content": entries}
                        ),
                        "finish_reason": finish_reason,
                    }
                )
            metrics.record_inference(
                model_id,
                prompt_tokens=total_stats["prompt_tokens"],
                generated_tokens=total_stats["generated_tokens"],
                duration_seconds=time.monotonic() - start_time,
            )
            metrics.record_request("/v1/chat/completions", 200)
            self._json(
                {
                    "id": _completion_id(),
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model_id,
                    "choices": choices,
                    "usage": _usage(total_stats),
                    "x_hawkpoint_stats": last_stats,
                }
            )

        def _stream(
            self,
            model_id,
            messages,
            max_tokens,
            n=1,
            sampling=None,
            include_usage=False,
            stop=(),
            logprobs=None,
        ):
            """Emit SSE chunks, optional usage, and a success or error terminator."""
            start_time = time.monotonic()
            completion_id = _completion_id()
            created = int(time.time())
            self._headers(200, "text/event-stream")

            def send(payload):
                """Write and flush a JSON SSE event with optional usage metadata."""
                if include_usage and "choices" in payload:
                    payload.setdefault("usage", None)
                data = json.dumps(payload, separators=(",", ":"))
                self.wfile.write(f"data: {data}\n\n".encode())
                self.wfile.flush()

            try:
                total_stats = {"prompt_tokens": 0, "generated_tokens": 0}
                for choice_idx in range(n):
                    send(
                        {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [
                                {
                                    "index": choice_idx,
                                    "delta": {"role": "assistant"},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                    stats = None
                    with closing(self._generation(
                        model_id, messages, max_tokens, sampling, stop, logprobs
                    )) as generation:
                        while True:
                            if self._client_disconnected():
                                raise ConnectionResetError("client disconnected")
                            try:
                                text, final_stats, *extra = next(generation)
                            except StopIteration:
                                break
                            if time.monotonic() > self._deadline:
                                raise TimeoutError
                            entries = extra[0] if extra else []
                            if text or entries:
                                choice = {
                                    "index": choice_idx,
                                    "delta": {"content": text},
                                    "finish_reason": None,
                                }
                                if logprobs is not None:
                                    choice["logprobs"] = {"content": entries}
                                send(
                                    {
                                        "id": completion_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_id,
                                        "choices": [choice],
                                    }
                                )
                            if final_stats is not None:
                                stats = final_stats
                    stats = stats or {}
                    _accumulate_usage(total_stats, stats)
                    send(
                        {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [
                                {
                                    "index": choice_idx,
                                    "delta": {},
                                    "finish_reason": (stats or {}).get(
                                        "finish_reason", "stop"
                                    ),
                                }
                            ],
                            "x_hawkpoint_stats": stats or {},
                        }
                    )
                if include_usage:
                    send(
                        {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [],
                            "usage": _usage(total_stats),
                        }
                    )
                metrics.record_inference(
                    model_id,
                    prompt_tokens=total_stats["prompt_tokens"],
                    generated_tokens=total_stats["generated_tokens"],
                    duration_seconds=time.monotonic() - start_time,
                )
                metrics.record_request("/v1/chat/completions", 200)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ssl.SSLError):
                pass
            except Exception as exc:
                logging.exception("streaming inference request failed")
                timed_out = isinstance(exc, (TimeoutError, socket.timeout))
                try:
                    send(
                        {
                            "error": {
                                "message": (
                                    "inference request timed out"
                                    if timed_out
                                    else "internal inference error"
                                ),
                                "type": (
                                    "timeout_error"
                                    if timed_out
                                    else "server_error"
                                ),
                            }
                        }
                    )
                except (
                    BrokenPipeError, ConnectionResetError, ssl.SSLError, socket.timeout
                ):
                    pass

        def _complete_text(
            self,
            model_id,
            prompt,
            max_tokens,
            n=1,
            sampling=None,
            stop=(),
            logprobs=None,
            echo=False,
        ):
            """Collect one or more text completions and return OpenAI-shaped response."""
            start_time = time.monotonic()
            choices = []
            total_stats = {"prompt_tokens": 0, "generated_tokens": 0}
            last_stats = {}
            for i in range(n):
                pieces = []
                entries = []
                stats = None
                try:
                    with closing(self._generation(
                        model_id, prompt, max_tokens, sampling, stop, logprobs
                    )) as generation:
                        for text, final_stats, *extra in generation:
                            if time.monotonic() > self._deadline:
                                raise TimeoutError
                            pieces.append(text)
                            if extra:
                                entries.extend(extra[0])
                            if final_stats is not None:
                                stats = final_stats
                except (TimeoutError, socket.timeout):
                    self._error("inference request timed out", 504, "timeout_error")
                    return
                except Exception:
                    logging.exception("inference request failed")
                    self._error("internal inference error", 500, "server_error")
                    return
                stats = stats or {}
                last_stats = stats
                _accumulate_usage(total_stats, stats)
                finish_reason = stats.get("finish_reason", "stop")
                text_logprobs = None
                if logprobs is not None:
                    text_logprobs = {
                        "tokens": [e.get("token", "") for e in entries],
                        "token_logprobs": [e.get("logprob", 0.0) for e in entries],
                        "top_logprobs": [e.get("top_logprobs") for e in entries],
                    }
                content_text = (prompt + "".join(pieces)) if echo else "".join(pieces)
                choices.append(
                    {
                        "index": i,
                        "text": content_text,
                        "logprobs": text_logprobs,
                        "finish_reason": finish_reason,
                    }
                )
            metrics.record_inference(
                model_id,
                prompt_tokens=total_stats["prompt_tokens"],
                generated_tokens=total_stats["generated_tokens"],
                duration_seconds=time.monotonic() - start_time,
            )
            metrics.record_request("/v1/completions", 200)
            self._json(
                {
                    "id": f"cmpl-{uuid.uuid4().hex}",
                    "object": "text_completion",
                    "created": int(time.time()),
                    "model": model_id,
                    "choices": choices,
                    "usage": _usage(total_stats),
                    "x_hawkpoint_stats": last_stats,
                }
            )

        def _stream_text(
            self,
            model_id,
            prompt,
            max_tokens,
            n=1,
            sampling=None,
            include_usage=False,
            stop=(),
            logprobs=None,
            echo=False,
        ):
            """Emit SSE chunks for text completions."""
            start_time = time.monotonic()
            completion_id = f"cmpl-{uuid.uuid4().hex}"
            created = int(time.time())
            self._headers(200, "text/event-stream")

            def send(payload):
                if include_usage and "choices" in payload:
                    payload.setdefault("usage", None)
                data = json.dumps(payload, separators=(",", ":"))
                self.wfile.write(f"data: {data}\n\n".encode())
                self.wfile.flush()

            try:
                total_stats = {"prompt_tokens": 0, "generated_tokens": 0}
                for choice_idx in range(n):
                    if echo:
                        send(
                            {
                                "id": completion_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_id,
                                "choices": [
                                    {
                                        "index": choice_idx,
                                        "text": prompt,
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                    stats = None
                    with closing(self._generation(
                        model_id, prompt, max_tokens, sampling, stop, logprobs
                    )) as generation:
                        while True:
                            if self._client_disconnected():
                                raise ConnectionResetError("client disconnected")
                            try:
                                text, final_stats, *extra = next(generation)
                            except StopIteration:
                                break
                            if time.monotonic() > self._deadline:
                                raise TimeoutError
                            entries = extra[0] if extra else []
                            if text:
                                choice = {
                                    "index": choice_idx,
                                    "text": text,
                                    "finish_reason": None,
                                }
                                if logprobs is not None:
                                    choice["logprobs"] = {
                                        "tokens": [e.get("token", "") for e in entries],
                                        "token_logprobs": [e.get("logprob", 0.0) for e in entries],
                                    }
                                send(
                                    {
                                        "id": completion_id,
                                        "object": "text_completion",
                                        "created": created,
                                        "model": model_id,
                                        "choices": [choice],
                                    }
                                )
                            if final_stats is not None:
                                stats = final_stats
                    stats = stats or {}
                    _accumulate_usage(total_stats, stats)
                    send(
                        {
                            "id": completion_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [
                                {
                                    "index": choice_idx,
                                    "text": "",
                                    "finish_reason": stats.get("finish_reason", "stop"),
                                }
                            ],
                            "x_hawkpoint_stats": stats,
                        }
                    )
                if include_usage:
                    send(
                        {
                            "id": completion_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [],
                            "usage": _usage(total_stats),
                        }
                    )
                metrics.record_inference(
                    model_id,
                    prompt_tokens=total_stats["prompt_tokens"],
                    generated_tokens=total_stats["generated_tokens"],
                    duration_seconds=time.monotonic() - start_time,
                )
                metrics.record_request("/v1/completions", 200)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ssl.SSLError):
                pass
            except Exception as exc:
                logging.exception("streaming text inference request failed")
                timed_out = isinstance(exc, (TimeoutError, socket.timeout))
                try:
                    send(
                        {
                            "error": {
                                "message": (
                                    "inference request timed out"
                                    if timed_out
                                    else "internal inference error"
                                ),
                                "type": (
                                    "timeout_error"
                                    if timed_out
                                    else "server_error"
                                ),
                            }
                        }
                    )
                except (
                    BrokenPipeError, ConnectionResetError, ssl.SSLError, socket.timeout
                ):
                    pass

    return Handler


class BoundedHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 16


def serve(server, engine):
    """Serve until interrupted and release HTTP plus NPU resources cleanly."""
    previous_handlers = {}
    handler = server.RequestHandlerClass
    tracker = getattr(handler, "tracker", None)
    shutdown_timeout = getattr(
        getattr(handler, "server_config", None),
        "graceful_shutdown_timeout",
        130.0,
    )

    def request_shutdown(signum, frame):
        """Begin admission drain and stop the server from a separate thread."""
        if tracker is not None:
            tracker.begin_shutdown()
        # shutdown() must run outside serve_forever()'s thread.
        threading.Thread(
            target=server.shutdown,
            daemon=True,
            name="hawkpoint-api-shutdown",
        ).start()

    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, request_shutdown)
    try:
        server.serve_forever()
    finally:
        if tracker is not None:
            tracker.begin_shutdown()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        server.server_close()
        if tracker is not None and not tracker.wait(shutdown_timeout):
            logging.warning(
                "graceful shutdown deadline expired with active inference"
            )
            abort = getattr(engine, "abort", None)
            if abort is not None:
                abort()
            else:
                engine.close()
        else:
            engine.close()


def main():
    """Validate CLI settings, create the worker and HTTP server, and serve traffic."""
    parser = argparse.ArgumentParser(
        description="Serve SmolLM2 on an AMD Hawk Point NPU"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--api-key",
        default=os.environ.get("HAWKPOINT_API_KEY"),
        help="Bearer token (or set HAWKPOINT_API_KEY)",
    )
    parser.add_argument(
        "--cors-origin",
        action="append",
        dest="cors_origins",
        help="allowed browser origin; may be repeated",
    )
    parser.add_argument("--max-body-bytes", type=int, default=1_048_576)
    parser.add_argument("--request-timeout", type=float, default=120)
    parser.add_argument("--queue-capacity", type=int, default=2)
    parser.add_argument("--rate-limit-per-minute", type=int, default=30)
    parser.add_argument(
        "--graceful-shutdown-timeout",
        type=float,
        default=130,
        help="seconds to drain admitted inference before worker termination",
    )
    parser.add_argument("--tls-cert", type=Path)
    parser.add_argument("--tls-key", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        help="serve one converted model directory instead of scanning --models-dir",
    )
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument(
        "--no-prewarm",
        action="store_true",
        help="defer model compilation until the first completion request",
    )
    offload = parser.add_mutually_exclusive_group()
    offload.add_argument(
        "--npu-layers",
        type=int,
        help="exact number of leading decoder layers to run on the NPU",
    )
    offload.add_argument(
        "--npu-percent",
        type=float,
        help="percentage of leading decoder layers to run on the NPU",
    )
    args = parser.parse_args()
    if not args.api_key:
        parser.error("--api-key or HAWKPOINT_API_KEY is required")
    if args.max_body_bytes < 1024:
        parser.error("--max-body-bytes must be at least 1024")
    if args.request_timeout <= 0:
        parser.error("--request-timeout must be positive")
    if args.queue_capacity < 0:
        parser.error("--queue-capacity cannot be negative")
    if args.rate_limit_per_minute < 0:
        parser.error("--rate-limit-per-minute cannot be negative")
    if args.graceful_shutdown_timeout <= 0:
        parser.error("--graceful-shutdown-timeout must be positive")
    if bool(args.tls_cert) != bool(args.tls_key):
        parser.error("--tls-cert and --tls-key must be provided together")
    if args.npu_percent is not None and not 0 <= args.npu_percent <= 100:
        parser.error("--npu-percent must be between 0 and 100")
    if args.npu_layers is not None and args.npu_layers < 0:
        parser.error("--npu-layers cannot be negative")

    if args.model:
        discovered = discover_models(args.model.parent)
        matching = {
            model_id: record
            for model_id, record in discovered.items()
            if record["path"].resolve() == args.model.resolve()
        }
        models = matching or {
            DEFAULT_MODEL_ID: {
                "path": args.model,
                "display_name": DEFAULT_MODEL_ID,
                "context_length": _declared_context_length(args.model),
            }
        }
    else:
        models = discover_models(args.models_dir)
    if not models:
        parser.error(
            "no converted models found; run scripts/prepare_model.py first"
        )
    decoder_factory = NPUDecoderFactory(
        npu_layers=args.npu_layers,
        npu_percent=args.npu_percent,
    )
    engine = ProcessCompletionEngine(
        models,
        decoder_factory=decoder_factory,
        timeout=args.request_timeout,
    )
    if not args.no_prewarm:
        engine.prewarm_default()
    config = ServerConfig(
        api_key=args.api_key,
        cors_origins=tuple(args.cors_origins or ServerConfig.cors_origins),
        max_body_bytes=args.max_body_bytes,
        request_timeout=args.request_timeout,
        queue_capacity=args.queue_capacity,
        rate_limit_per_minute=args.rate_limit_per_minute,
        graceful_shutdown_timeout=args.graceful_shutdown_timeout,
    )
    server = BoundedHTTPServer(
        (args.host, args.port),
        make_handler(engine, config),
    )
    scheme = "http"
    if args.tls_cert:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(args.tls_cert, args.tls_key)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        scheme = "https"
    print("Installed models: " + ", ".join(models), flush=True)
    print(f"OpenAI-compatible API: {scheme}://{args.host}:{args.port}/v1", flush=True)
    serve(server, engine)


if __name__ == "__main__":
    main()
