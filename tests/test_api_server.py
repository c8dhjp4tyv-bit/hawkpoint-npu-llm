#!/usr/bin/env python3
"""Security, protocol, overload, streaming, and shutdown tests."""

from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from npu_llm.api_server import (  # noqa: E402
    BoundedHTTPServer,
    CompletionEngine,
    InferenceTimeout,
    InferenceTracker,
    ProcessCompletionEngine,
    RateLimiter,
    ServerConfig,
    make_handler,
    serve,
)


API_KEY = "integration-test-secret"


class FakeDecoder:
    context_length = 64

    def generate_messages(self, messages, max_new_tokens):
        """Emit a fixed two-token response and deterministic usage for protocol tests."""
        assert messages[-1]["content"] == "Hello"
        assert max_new_tokens == 5
        yield "Hello", None
        yield "!", None
        yield "", {
            "prompt_tokens": 4,
            "generated_tokens": 2,
            "finish_reason": "length",
            "decode_tokens_per_second": 2.5,
        }


class RecordingDecoder:
    """Echoes back the sampling configuration the server forwarded."""

    context_length = 64

    def __init__(self):
        """Initialize the list of forwarded sampling parameters."""
        self.calls = []

    def generate_messages(self, messages, max_new_tokens, sampling=None):
        """Record sampling options and emit a small synthetic completion."""
        self.calls.append(sampling)
        yield "ok", None
        yield "", {
            "prompt_tokens": 1,
            "generated_tokens": 1,
            "finish_reason": "stop",
            "sampling": sampling,
        }


class OptionsDecoder:
    """Records stop/logprob options and emits OpenAI-shaped logprob chunks."""

    context_length = 64

    def __init__(self):
        """Initialize the list of forwarded output options."""
        self.calls = []

    def generate_messages(
        self, messages, max_new_tokens, sampling=None, stop=None, logprobs=None
    ):
        """Emit two scored tokens when log probabilities are requested."""
        self.calls.append({"stop": stop, "logprobs": logprobs})
        stats = {
            "prompt_tokens": 7,
            "cached_prompt_tokens": 5,
            "generated_tokens": 2,
            "finish_reason": "stop" if stop else "length",
        }
        if logprobs is None:
            yield "ok", None
            yield "", stats
            return
        entry = {
            "token": "ok",
            "logprob": -0.25,
            "bytes": [111, 107],
            "top_logprobs": [
                {"token": "ok", "logprob": -0.25, "bytes": [111, 107]}
            ][:logprobs],
        }
        yield "ok", None, [entry]
        # A held partial character: log probabilities without new text.
        yield "", None, [dict(entry, token="\ufffd", bytes=[195])]
        yield "", stats, []


class FailingDecoder:
    context_length = 64

    def generate_messages(self, messages, max_new_tokens):
        """Raise a secret-bearing error to test public error sanitization."""
        raise RuntimeError("secret internal detail")
        yield


class SlowDecoder:
    context_length = 64

    def generate_messages(self, messages, max_new_tokens):
        """Delay a response to exercise concurrent admission limits."""
        time.sleep(0.35)
        yield "done", {"generated_tokens": 1}


class HangingDecoder:
    context_length = 64

    def generate_messages(self, messages, max_new_tokens):
        """Simulate inference that exceeds the worker deadline."""
        time.sleep(30)
        yield "unreachable", None


class StartedHangingDecoder:
    """Expose worker startup before simulating a stalled kernel."""

    context_length = 64

    def generate_messages(self, messages, max_new_tokens):
        """Emit a marker, then hang well beyond the shutdown budget."""
        yield "started", None
        time.sleep(30)
        yield "unreachable", None


class SignalledDecoder:
    """Hold an active stream until the parent creates a marker file."""

    context_length = 64

    def __init__(self, marker):
        self.marker = marker

    def generate_messages(self, messages, max_new_tokens):
        yield "started", None
        deadline = time.monotonic() + 4
        while not Path(self.marker).exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("test signal not received")
            time.sleep(0.01)
        yield "finished", {"generated_tokens": 2}


class ToggleDecoder:
    """Fails while a marker file exists, otherwise completes normally.

    Used to prove a worker killed by an inference error is recreated on the
    next request. The marker is checked at generate time so the same pickled
    instance behaves differently across worker restarts.
    """

    context_length = 64

    def __init__(self, marker):
        """Store the marker controlling failure across worker restarts."""
        self.marker = marker

    def generate_messages(self, messages, max_new_tokens):
        """Fail while the marker exists, otherwise produce a recovery response."""
        if Path(self.marker).exists():
            raise RuntimeError("secret internal detail")
        yield "ok", None
        yield "", {
            "prompt_tokens": 1,
            "generated_tokens": 1,
            "finish_reason": "stop",
            "decode_tokens_per_second": 1.0,
        }


class CloseTrackingDecoder:
    """Records close() calls so model-switch cleanup can be asserted offline."""

    context_length = 64

    def __init__(self, name, events):
        """Store model identity and the shared resource-lifecycle event log."""
        self.name = name
        self.events = events
        self.closed = False

    def generate_messages(self, messages, max_new_tokens):
        """Emit model identity to verify ownership during model switching."""
        yield self.name, None
        yield "", {
            "prompt_tokens": 1,
            "generated_tokens": 1,
            "finish_reason": "stop",
        }

    def close(self):
        """Record decoder disposal in the shared lifecycle log."""
        self.closed = True
        self.events.append(("close", self.name))


class TrackingFactory:
    def __init__(self, events):
        """Track constructed decoders and their lifecycle events."""
        self.events = events
        self.created = []

    def __call__(self, path):
        """Create and record a decoder for the requested model path."""
        decoder = CloseTrackingDecoder(str(path), self.events)
        self.created.append(decoder)
        self.events.append(("create", str(path)))
        return decoder


def fetch(url, data=None, *, api_key=API_KEY, origin=None, raw=None):
    """Send a test HTTP request and return status, body, and headers."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if origin:
        headers["Origin"] = origin
    request = Request(
        url,
        data=raw if raw is not None else (
            json.dumps(data).encode() if data is not None else None
        ),
        headers=headers,
    )
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, response.read().decode(), dict(response.headers)
    except HTTPError as exc:
        return exc.code, exc.read().decode(), dict(exc.headers)


def payload(model="smollm2-135m-xdna1"):
    """Build the canonical small chat request used by protocol tests."""
    return {
        "model": model,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 5,
    }


def start_server(models, **config):
    """Start a loopback HTTP server backed by fake in-process decoders."""
    server = BoundedHTTPServer(
        ("127.0.0.1", 0),
        make_handler(
            CompletionEngine(models),
            ServerConfig(api_key=API_KEY, **config),
        ),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_port}"


def stop_server(server, thread):
    """Stop and join a test HTTP server, asserting it exits."""
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_protocol_and_security():
    """Verify authentication, model routes, CORS, completion, and body limits."""
    server, thread, base = start_server(
        {
            "smollm2-135m-xdna1": FakeDecoder(),
            "smollm-135m-xdna1": FakeDecoder(),
        },
        max_body_bytes=512,
    )
    try:
        status, _, _ = fetch(f"{base}/v1/models", api_key=None)
        assert status == 401
        status, body, _ = fetch(f"{base}/ready", api_key=None)
        assert status == 200
        assert json.loads(body)["status"] == "ready"
        assert json.loads(body)["draining"] is False
        assert json.loads(body)["active_requests"] == 0

        status, body, headers = fetch(
            f"{base}/v1/models",
            origin="http://localhost:3000",
        )
        assert status == 200
        assert len(json.loads(body)["data"]) == 2
        assert headers["Access-Control-Allow-Origin"] == "http://localhost:3000"
        status, _, headers = fetch(
            f"{base}/v1/models",
            origin="https://attacker.example",
        )
        assert status == 200
        assert "Access-Control-Allow-Origin" not in headers

        status, body, _ = fetch(
            f"{base}/v1/models/smollm2-135m-xdna1?source=sdk"
        )
        assert status == 200
        assert json.loads(body)["id"] == "smollm2-135m-xdna1"
        status, body, _ = fetch(f"{base}/v1/models/not-installed")
        assert status == 404
        assert json.loads(body)["error"]["type"] == "model_not_found"

        status, body, _ = fetch(f"{base}/v1/chat/completions", payload())
        response = json.loads(body)
        assert status == 200
        assert response["choices"][0]["message"]["content"] == "Hello!"
        assert response["usage"]["total_tokens"] == 6

        streaming = payload()
        streaming["stream"] = True
        status, body, _ = fetch(f"{base}/v1/chat/completions", streaming)
        assert status == 200
        assert '"content":"Hello"' in body
        assert "data: [DONE]" in body

        status, _, _ = fetch(
            f"{base}/v1/chat/completions",
            payload("not-installed"),
        )
        assert status == 404
        status, _, _ = fetch(
            f"{base}/v1/chat/completions",
            raw=b"{broken",
        )
        assert status == 400
        status, _, _ = fetch(
            f"{base}/v1/chat/completions",
            raw=b" " * 513,
        )
        assert status == 413
    finally:
        stop_server(server, thread)


def test_backpressure_and_safe_errors():
    """Verify overload retry headers and sanitized decoder failures."""
    server, thread, base = start_server(
        {"smollm2-135m-xdna1": SlowDecoder()},
        queue_capacity=0,
    )
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(fetch, f"{base}/v1/chat/completions", payload())
            time.sleep(0.05)
            second = pool.submit(fetch, f"{base}/v1/chat/completions", payload())
            results = (first.result(), second.result())
            statuses = {result[0] for result in results}
        assert statuses == {200, 429}
        overloaded = next(result for result in results if result[0] == 429)
        assert overloaded[2]["Retry-After"] == "1"
    finally:
        stop_server(server, thread)

    server, thread, base = start_server(
        {"smollm2-135m-xdna1": FailingDecoder()}
    )
    try:
        status, body, _ = fetch(f"{base}/v1/chat/completions", payload())
        assert status == 500
        assert "internal inference error" in body
        assert "secret internal detail" not in body

        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
        connection.connect()
        connection.close()
    finally:
        stop_server(server, thread)


def test_hard_process_timeout():
    """Ensure a hanging spawned worker is terminated within the request budget."""
    engine = ProcessCompletionEngine(
        {"smollm2-135m-xdna1": HangingDecoder()},
        decoder_factory=None,
        timeout=5,
    )
    started = time.monotonic()
    try:
        try:
            list(
                engine.generate(
                    "smollm2-135m-xdna1",
                    [{"role": "user", "content": "Hello"}],
                    5,
                    timeout=0.2,
                )
            )
            raise AssertionError("hanging worker unexpectedly completed")
        except InferenceTimeout:
            pass
        assert time.monotonic() - started < 3
        assert engine.worker_restarts == 1
        assert not engine.ready
    finally:
        engine.close()


def test_queued_worker_request_respects_deadline():
    """A queued request times out without interrupting the current owner."""
    engine = ProcessCompletionEngine(
        {"smollm2-135m-xdna1": FakeDecoder()}, None, timeout=5
    )
    engine._lock.acquire()
    try:
        started = time.monotonic()
        try:
            list(engine.generate("smollm2-135m-xdna1", [], 1, timeout=0.1))
            raise AssertionError("queued request unexpectedly completed")
        except InferenceTimeout:
            pass
        assert time.monotonic() - started < 1
        assert engine._process is None
        assert engine.worker_restarts == 0
    finally:
        engine._lock.release()
        engine.close()


def test_queue_timeout_preserves_active_worker():
    """An expired queued request must not cancel another client's inference."""
    directory = tempfile.TemporaryDirectory()
    marker = Path(directory.name) / "continue"
    engine = ProcessCompletionEngine(
        {"smollm2-135m-xdna1": SignalledDecoder(str(marker))}, None, timeout=5
    )
    active = engine.generate("smollm2-135m-xdna1", [], 1)
    try:
        assert next(active)[0] == "started"
        process = engine._process
        errors = []

        def queued_request():
            try:
                list(engine.generate("smollm2-135m-xdna1", [], 1, timeout=0.1))
            except Exception as exc:
                errors.append(exc)

        thread = threading.Thread(target=queued_request)
        thread.start()
        thread.join(timeout=2)
        assert not thread.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], InferenceTimeout)
        assert engine._process is process and process.is_alive()
        assert engine.worker_restarts == 0
        marker.touch()
        assert next(active) == ("finished", {"generated_tokens": 2})
        assert list(active) == []
    finally:
        active.close()
        engine.close()
        directory.cleanup()


def test_multiple_choices_share_request_deadline():
    """Every choice receives the remaining budget, not a fresh timeout."""
    class RecordingEngine(CompletionEngine):
        def __init__(self):
            super().__init__({"smollm2-135m-xdna1": FakeDecoder()})
            self.timeouts = []

        def generate(self, model_id, messages, max_tokens, timeout=None, **kwargs):
            self.timeouts.append(timeout)
            time.sleep(0.05)
            yield "ok", {"prompt_tokens": 1, "generated_tokens": 1}

    engine = RecordingEngine()
    server = BoundedHTTPServer(
        ("127.0.0.1", 0), make_handler(engine, ServerConfig(api_key=API_KEY))
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for endpoint, body in (
            ("chat/completions", {"messages": [{"role": "user", "content": "Hello"}]}),
            ("completions", {"prompt": "Hello"}),
        ):
            for stream in (False, True):
                engine.timeouts.clear()
                status, _, _ = fetch(
                    f"http://127.0.0.1:{server.server_port}/v1/{endpoint}",
                    {**body, "n": 2, "stream": stream},
                )
                assert status == 200
                assert len(engine.timeouts) == 2
                assert engine.timeouts[1] < engine.timeouts[0] - 0.03
    finally:
        stop_server(server, thread)


def test_dead_worker_is_reaped_before_restart():
    """An unexpectedly dead idle worker is disposed before replacement."""
    engine = ProcessCompletionEngine(
        {"smollm2-135m-xdna1": FakeDecoder()}, None, timeout=5
    )
    messages = [{"role": "user", "content": "Hello"}]
    try:
        list(engine.generate("smollm2-135m-xdna1", messages, 5))
        old_process = engine._process
        old_connection = engine._connection
        old_process.terminate()
        old_process.join(timeout=5)
        assert not old_process.is_alive()
        list(engine.generate("smollm2-135m-xdna1", messages, 5))
        assert old_connection.closed
        try:
            old_process.is_alive()
            raise AssertionError("old process handle was not closed")
        except ValueError:
            pass
        assert engine.worker_restarts == 1
        assert engine.ready
    finally:
        engine.close()


def test_worker_error_forces_restart():
    """Ensure worker failure destroys its process and clears readiness."""
    engine = ProcessCompletionEngine(
        {"smollm2-135m-xdna1": FailingDecoder()},
        decoder_factory=None,
        timeout=2,
    )
    try:
        try:
            list(
                engine.generate(
                    "smollm2-135m-xdna1",
                    [{"role": "user", "content": "Hello"}],
                    5,
                )
            )
            raise AssertionError("failing worker unexpectedly completed")
        except RuntimeError as exc:
            assert str(exc) == "inference worker request failed"
        assert engine.worker_restarts == 1
        assert engine._process is None
        assert not engine.ready
    finally:
        engine.close()


def test_inference_error_recreates_worker():
    """An inference error must kill the worker; the next request recreates it."""
    messages = [{"role": "user", "content": "Hello"}]
    with tempfile.TemporaryDirectory() as directory:
        marker = Path(directory) / "fail"
        engine = ProcessCompletionEngine(
            {"smollm2-135m-xdna1": ToggleDecoder(str(marker))},
            decoder_factory=None,
            timeout=5,
        )
        try:
            # Healthy worker first, so we can prove the PID actually changes.
            first = list(engine.generate("smollm2-135m-xdna1", messages, 1))
            assert [text for text, _ in first if text] == ["ok"]
            healthy_pid = engine._process.pid
            assert engine.worker_restarts == 0

            # Force the next inference to fail; the worker must be torn down.
            marker.touch()
            try:
                list(engine.generate("smollm2-135m-xdna1", messages, 1))
                raise AssertionError("failing worker unexpectedly completed")
            except RuntimeError as exc:
                assert str(exc) == "inference worker request failed"
            assert engine.worker_restarts == 1
            assert engine._process is None
            assert not engine.ready

            # Recovery: the next request must spawn a brand-new worker process.
            marker.unlink()
            recovered = list(engine.generate("smollm2-135m-xdna1", messages, 1))
            assert [text for text, _ in recovered if text] == ["ok"]
            assert engine._process is not None and engine._process.is_alive()
            assert engine._process.pid != healthy_pid
            # A successful request must not itself count as a restart.
            assert engine.worker_restarts == 1
        finally:
            engine.close()


def test_model_switch_releases_previous_decoder():
    """Switching models must deterministically close the previous decoder."""
    messages = [{"role": "user", "content": "Hello"}]
    events = []
    factory = TrackingFactory(events)
    engine = CompletionEngine(
        {
            "model-a": {"path": "model-a", "context_length": 64},
            "model-b": {"path": "model-b", "context_length": 64},
        },
        decoder_factory=factory,
    )
    try:
        list(engine.generate("model-a", messages, 1))
        list(engine.generate("model-b", messages, 1))
        # model-a must be closed before model-b is created.
        assert events == [
            ("create", "model-a"),
            ("close", "model-a"),
            ("create", "model-b"),
        ]
        assert factory.created[0].closed is True
        assert factory.created[1].closed is False
    finally:
        engine.close()
    # Closing the engine releases the still-active decoder.
    assert factory.created[1].closed is True


def test_supplied_decoder_context_wins_over_override():
    """A ready-made decoder's context bounds requests, not HAWKPOINT_CONTEXT."""
    previous = os.environ.get("HAWKPOINT_CONTEXT")
    os.environ["HAWKPOINT_CONTEXT"] = "8192"
    try:
        supplied = CompletionEngine({"fake": FakeDecoder()})
        assert supplied.context_length("fake") == 64
        factory_backed = CompletionEngine(
            {"model-a": {"path": "model-a", "context_length": 64}},
            decoder_factory=TrackingFactory([]),
        )
        assert factory_backed.context_length("model-a") == 8192
    finally:
        if previous is None:
            os.environ.pop("HAWKPOINT_CONTEXT", None)
        else:
            os.environ["HAWKPOINT_CONTEXT"] = previous


def test_sampling_parameters_reach_the_decoder():
    """Check sampling forwarding, greedy defaults, and rejected parameter ranges."""
    decoder = RecordingDecoder()
    server, thread, base = start_server({"smollm2-135m-xdna1": decoder})
    try:
        # A request with no sampling fields keeps the historical greedy path:
        # the decoder is called without a sampling argument at all.
        status, body, _ = fetch(f"{base}/v1/chat/completions", payload())
        assert status == 200
        assert decoder.calls == [None]
        assert json.loads(body)["x_hawkpoint_stats"]["sampling"] is None

        sampled = payload()
        sampled.update({"temperature": 0.8, "top_p": 0.9, "top_k": 40, "seed": 7})
        status, body, _ = fetch(f"{base}/v1/chat/completions", sampled)
        assert status == 200
        forwarded = decoder.calls[-1]
        assert forwarded["temperature"] == 0.8
        assert forwarded["top_p"] == 0.9
        assert forwarded["top_k"] == 40
        assert forwarded["seed"] == 7
        assert forwarded["repetition_penalty"] == 1.0
        assert json.loads(body)["x_hawkpoint_stats"]["sampling"] == forwarded

        biased = payload()
        biased["logit_bias"] = {"1": 5.0, "2": -5.0}
        status, body, _ = fetch(f"{base}/v1/chat/completions", biased)
        assert status == 200
        forwarded = decoder.calls[-1]
        assert forwarded["logit_bias"] == {1: 5.0, 2: -5.0}
        # Token ids cross JSON as strings and are normalized to integers.
        assert (
            json.loads(body)["x_hawkpoint_stats"]["sampling"]["logit_bias"]
            == {"1": 5.0, "2": -5.0}
        )

        # Streaming takes the same path.
        streaming = payload()
        streaming.update({"stream": True, "temperature": 1.0})
        status, body, _ = fetch(f"{base}/v1/chat/completions", streaming)
        assert status == 200
        assert decoder.calls[-1]["temperature"] == 1.0

        # Explicit defaults are still recognized as greedy.
        neutral = payload()
        neutral.update({"temperature": 0, "top_p": 1.0})
        status, _, _ = fetch(f"{base}/v1/chat/completions", neutral)
        assert status == 200
        assert decoder.calls[-1] is None

        before = len(decoder.calls)
        for invalid in (
            {"temperature": 5},
            {"temperature": "hot"},
            {"top_p": 0},
            {"top_k": -3},
            {"repetition_penalty": 0},
            {"presence_penalty": 99},
            {"logit_bias": "nope"},
            {"logit_bias": {"x": 1}},
            {"logit_bias": {"1": 101}},
            {"logit_bias": {"-1": 1}},
            {"seed": -1},
            {"n": 0},
            {"n": 9},
        ):
            request = payload()
            request.update(invalid)
            status, body, _ = fetch(f"{base}/v1/chat/completions", request)
            assert status == 400, (invalid, status)
            assert json.loads(body)["error"]["type"] == "invalid_request_error"
        # A rejected request never reaches the NPU worker.
        assert len(decoder.calls) == before
    finally:
        stop_server(server, thread)



def test_stop_and_logprobs_options():
    """Check stop/logprob forwarding, response shapes, and validation."""
    decoder = OptionsDecoder()
    server, thread, base = start_server(
        {"smollm2-135m-xdna1": decoder}, rate_limit_per_minute=0
    )
    try:
        status, body, _ = fetch(f"{base}/v1/chat/completions", payload())
        assert status == 200
        # Unused options are not forwarded, keeping older decoder signatures.
        assert decoder.calls[-1] == {"stop": None, "logprobs": None}
        response = json.loads(body)
        assert response["choices"][0]["logprobs"] is None
        assert response["usage"]["prompt_tokens_details"] == {"cached_tokens": 5}

        request = {**payload(), "stop": "\nUser:", "logprobs": True, "top_logprobs": 1}
        status, body, _ = fetch(f"{base}/v1/chat/completions", request)
        assert status == 200, body
        assert decoder.calls[-1] == {"stop": ["\nUser:"], "logprobs": 1}
        choice = json.loads(body)["choices"][0]
        assert choice["message"]["content"] == "ok"
        assert choice["finish_reason"] == "stop"
        content = choice["logprobs"]["content"]
        assert [item["bytes"] for item in content] == [[111, 107], [195]]
        assert content[0]["top_logprobs"][0]["logprob"] == -0.25

        request = {**payload(), "stream": True, "logprobs": True}
        status, body, _ = fetch(f"{base}/v1/chat/completions", request)
        assert status == 200
        assert decoder.calls[-1] == {"stop": None, "logprobs": 0}
        frames = [line[6:] for line in body.splitlines() if line.startswith("data: ")]
        assert frames[-1] == "[DONE]"
        chunks = [json.loads(frame) for frame in frames[:-1]]
        scored = [
            chunk["choices"][0]
            for chunk in chunks
            if chunk["choices"] and "logprobs" in chunk["choices"][0]
        ]
        assert [choice["delta"]["content"] for choice in scored] == ["ok", ""]
        assert [len(choice["logprobs"]["content"]) for choice in scored] == [1, 1]
        assert scored[0]["logprobs"]["content"][0]["top_logprobs"] == []

        before = len(decoder.calls)
        for invalid in (
            {"stop": ""},
            {"stop": ["a", "b", "c", "d", "e"]},
            {"stop": [1]},
            {"stop": 7},
            {"logprobs": "yes"},
            {"logprobs": True, "top_logprobs": 21},
            {"logprobs": True, "top_logprobs": -1},
            {"logprobs": True, "top_logprobs": 1.5},
            {"top_logprobs": 2},
            {"logprobs": False, "top_logprobs": 2},
        ):
            status, body, _ = fetch(
                f"{base}/v1/chat/completions", {**payload(), **invalid}
            )
            assert status == 400, (invalid, status)
            assert json.loads(body)["error"]["type"] == "invalid_request_error"
        assert len(decoder.calls) == before
    finally:
        stop_server(server, thread)


def test_worker_forwards_output_options():
    """Output options and logprob triples cross the worker process boundary."""
    engine = ProcessCompletionEngine(
        {"smollm2-135m-xdna1": OptionsDecoder()}, decoder_factory=None, timeout=5
    )
    messages = payload()["messages"]
    try:
        chunks = list(
            engine.generate(
                "smollm2-135m-xdna1", messages, 5, stop=("END",), logprobs=2
            )
        )
        assert [len(chunk) for chunk in chunks] == [3, 3, 3]
        assert chunks[0][0] == "ok"
        assert chunks[-1][1]["finish_reason"] == "stop"
        plain = list(engine.generate("smollm2-135m-xdna1", messages, 5))
        assert [len(chunk) for chunk in plain] == [2, 2]
    finally:
        engine.close()


def test_strict_request_types():
    """Reject malformed protocol types before any decoder invocation."""
    decoder = RecordingDecoder()
    server, thread, base = start_server(
        {"smollm2-135m-xdna1": decoder}, rate_limit_per_minute=0
    )
    try:
        invalid = [
            {"model": value} for value in ([], {}, 123, False, "")
        ] + [
            {"max_tokens": value} for value in (0, -1, True, 1.5, "5", None)
        ] + [
            {"max_completion_tokens": value}
            for value in (0, -1, True, 1.5, "5", None)
        ] + [
            {"stream": value} for value in ("false", 1, [], None)
        ] + [
            {"n": True}, {"n": 1.0},
            {"max_tokens": 5, "max_completion_tokens": 5},
            {"messages": [{"role": [], "content": "Hello"}]},
            {"stream_options": {"include_usage": True}},
            {"stream": True, "stream_options": []},
            {"stream": True, "stream_options": {"include_usage": "yes"}},
            {"stream": True, "stream_options": {"unknown": True}},
        ]
        for fields in invalid:
            status, body, _ = fetch(
                f"{base}/v1/chat/completions", {**payload(), **fields}
            )
            assert status == 400, (fields, status, body)
            assert json.loads(body)["error"]["type"] == "invalid_request_error"
        assert decoder.calls == []
        status, _, _ = fetch(f"{base}/v1/models", api_key="invalid-é")
        assert status == 401
        # Invalid clients must not leave the server unable to serve valid work.
        assert fetch(f"{base}/v1/chat/completions", payload())[0] == 200
    finally:
        stop_server(server, thread)


def test_modern_token_alias_routes_and_headers():
    """Check token aliases, query routing, and diagnostic response headers."""
    decoder = RecordingDecoder()
    server, thread, base = start_server({"smollm2-135m-xdna1": decoder})
    try:
        request = payload()
        del request["max_tokens"]
        request["max_completion_tokens"] = 5
        status, _, headers = fetch(
            f"{base}/v1/chat/completions?client=test", request
        )
        assert status == 200
        assert headers["X-Request-ID"].startswith("req-")
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert headers["Cache-Control"] == "no-store"
        assert "X-Request-ID" in headers["Access-Control-Expose-Headers"]

        status, _, model_headers = fetch(f"{base}/v1/models?limit=1")
        assert status == 200
        assert model_headers["X-Request-ID"].startswith("req-")
        assert model_headers["X-Request-ID"] != headers["X-Request-ID"]

        request["stream"] = True
        status, _, stream_headers = fetch(
            f"{base}/v1/chat/completions?client=test", request
        )
        assert status == 200
        assert stream_headers["X-Accel-Buffering"] == "no"
    finally:
        stop_server(server, thread)


def test_rate_limiter_evicts_idle_clients():
    """Check expired client state is evicted using a deterministic clock."""
    now = [0.0]
    limiter = RateLimiter(1, clock=lambda: now[0])
    assert limiter.allow("first")
    assert not limiter.allow("first")
    now[0] = 61.0
    assert limiter.allow("second")
    assert "first" not in limiter._requests


def test_inference_tracker_drains_admitted_work():
    """Reject new work during drain and wake once admitted work finishes."""
    tracker = InferenceTracker()
    assert tracker.try_enter()
    assert tracker.active == 1
    tracker.begin_shutdown()
    assert tracker.draining
    assert not tracker.try_enter()
    assert not tracker.wait(0.01)
    tracker.leave()
    assert tracker.active == 0
    assert tracker.wait(0.01)
    try:
        tracker.leave()
        raise AssertionError("unbalanced tracker leave was accepted")
    except RuntimeError:
        pass


class ServeLifecycleEngine:
    def __init__(self):
        """Initialize the engine-close marker."""
        self.closed = False

    def close(self):
        """Mark the fake engine closed for shutdown assertions."""
        self.closed = True


def test_serve_closes_resources():
    """Normal server shutdown releases its engine and HTTP socket."""
    engine = ServeLifecycleEngine()
    server = BoundedHTTPServer(
        ("127.0.0.1", 0),
        make_handler(
            CompletionEngine({"smollm2-135m-xdna1": FakeDecoder()}),
            ServerConfig(api_key=API_KEY),
        ),
    )
    thread = threading.Thread(target=serve, args=(server, engine), daemon=True)
    thread.start()
    try:
        status, _, _ = fetch(
            f"http://127.0.0.1:{server.server_port}/health", api_key=None
        )
        assert status == 200
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert engine.closed


def test_shutdown_deadline_cancels_worker():
    """A short drain cancels a stalled worker without waiting 120 seconds."""
    engine = ProcessCompletionEngine(
        {"smollm2-135m-xdna1": StartedHangingDecoder()}, None, timeout=120
    )
    handler = make_handler(engine, ServerConfig(
        api_key=API_KEY, graceful_shutdown_timeout=0.05, request_timeout=120
    ))
    server = BoundedHTTPServer(("127.0.0.1", 0), handler)
    serving = threading.Thread(target=serve, args=(server, engine), daemon=True)
    started = threading.Event()
    errors = []

    def consume():
        """Hold admission and the real engine lock during blocked inference."""
        assert handler.tracker.try_enter()
        try:
            for text, _ in engine.generate(
                "smollm2-135m-xdna1", payload()["messages"], 5
            ):
                if text == "started":
                    started.set()
        except RuntimeError as exc:
            errors.append(str(exc))
        finally:
            handler.tracker.leave()

    consumer = threading.Thread(target=consume, daemon=True)
    serving.start()
    consumer.start()
    try:
        assert started.wait(5), "worker never started"
        before = time.monotonic()
        server.shutdown()
        serving.join(timeout=3)
        consumer.join(timeout=3)
        assert not serving.is_alive(), "shutdown waited on generation lock"
        assert not consumer.is_alive(), "cancelled receiver did not wake"
        assert time.monotonic() - before < 3
        assert errors
        assert engine._process is None
        assert not engine.ready
        try:
            list(engine.generate("smollm2-135m-xdna1", payload()["messages"], 5))
            raise AssertionError("closed engine restarted")
        except RuntimeError as exc:
            assert str(exc) == "inference engine is closed"
    finally:
        engine.abort()
        server.shutdown()
        serving.join(timeout=3)
        consumer.join(timeout=3)


def test_abort_does_not_wait_for_stream_consumer():
    """Abort works even while a yielded generator holds the generation lock."""
    engine = ProcessCompletionEngine(
        {"smollm2-135m-xdna1": FakeDecoder()}, None, timeout=120
    )
    generation = engine.generate("smollm2-135m-xdna1", payload()["messages"], 5)
    try:
        assert next(generation)[0] == "Hello"
        aborter = threading.Thread(target=engine.abort, daemon=True)
        aborter.start()
        aborter.join(timeout=3)
        assert not aborter.is_alive(), "abort waited for suspended consumer"
        assert not engine.ready
        assert engine._process is None
    finally:
        generation.close()
        engine.abort()


def test_stream_usage_and_errors():
    """Check opt-in SSE usage framing and sanitized failure events."""
    server, thread, base = start_server({"smollm2-135m-xdna1": FakeDecoder()})
    try:
        for options in (None, {"include_usage": False}, {"include_usage": True}):
            request = {**payload(), "stream": True}
            if options is not None:
                request["stream_options"] = options
            status, body, _ = fetch(f"{base}/v1/chat/completions", request)
            assert status == 200
            frames = [line[6:] for line in body.splitlines() if line.startswith("data: ")]
            assert frames[-1] == "[DONE]"
            chunks = [json.loads(frame) for frame in frames[:-1]]
            assert len({chunk["id"] for chunk in chunks}) == 1
            if options and options["include_usage"]:
                assert chunks[-1]["choices"] == []
                assert chunks[-1]["usage"] == {
                    "prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6
                }
                assert all(chunk["usage"] is None for chunk in chunks[:-1])
                assert chunks[-2]["choices"][0]["finish_reason"] == "length"
            else:
                assert all("usage" not in chunk for chunk in chunks)
    finally:
        stop_server(server, thread)

    server, thread, base = start_server({"smollm2-135m-xdna1": FailingDecoder()})
    try:
        status, body, _ = fetch(
            f"{base}/v1/chat/completions", {**payload(), "stream": True}
        )
        assert status == 200  # Headers precede inference; the error is an SSE event.
        assert '"type":"server_error"' in body
        assert "secret internal detail" not in body
        assert "[DONE]" not in body
    finally:
        stop_server(server, thread)


class CleanupDecoder:
    context_length = 64

    def __init__(self):
        """Initialize a signal recording iterator cleanup."""
        self.closed = threading.Event()

    def generate_messages(self, messages, max_new_tokens):
        """Delay output and signal deterministic cleanup in the finally block."""
        try:
            time.sleep(0.08)
            yield "late", None
        finally:
            self.closed.set()


def test_timeout_closes_generation():
    """Ensure timed-out HTTP generation closes its iterator in both response modes."""
    for stream in (False, True):
        decoder = CleanupDecoder()
        server, thread, base = start_server(
            {"smollm2-135m-xdna1": decoder}, request_timeout=0.04
        )
        try:
            status, body, _ = fetch(
                f"{base}/v1/chat/completions", {**payload(), "stream": stream}
            )
            assert status == (200 if stream else 504)
            assert "timeout_error" in body
            assert "late" not in body
            assert decoder.closed.wait(1)
            assert "[DONE]" not in body
        finally:
            stop_server(server, thread)


def test_body_read_timeout():
    """Ensure an incomplete request body times out before inference admission."""
    decoder = RecordingDecoder()
    server, thread, base = start_server(
        {"smollm2-135m-xdna1": decoder}, request_timeout=0.1
    )
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
    try:
        connection.putrequest("POST", "/v1/chat/completions")
        connection.putheader("Authorization", f"Bearer {API_KEY}")
        connection.putheader("Content-Length", "100")
        connection.endheaders()
        connection.send(b"{")
        response = connection.getresponse()
        assert response.status == 408
        assert json.loads(response.read())["error"]["type"] == "timeout_error"
        assert decoder.calls == []
    finally:
        connection.close()
        stop_server(server, thread)


def test_cancelled_process_generation_recovers():
    """Ensure cancelled generation releases its worker and later inference recovers."""
    engine = ProcessCompletionEngine(
        {"smollm2-135m-xdna1": FakeDecoder()}, decoder_factory=None, timeout=5
    )
    try:
        generation = engine.generate("smollm2-135m-xdna1", payload()["messages"], 5)
        assert next(generation)[0] == "Hello"
        generation.close()
        assert engine._process is None
        assert not engine.ready
        assert engine.worker_restarts == 1
        recovered = list(engine.generate("smollm2-135m-xdna1", payload()["messages"], 5))
        assert "".join(text for text, _ in recovered) == "Hello!"
        assert engine.ready
    finally:
        engine.close()


def test_terminate_does_not_close_alive_process():
    """Cleanup must defer an alive process handle instead of raising."""
    class StuckProcess:
        def __init__(self):
            self.alive = True
            self.closed = False
            self.terminated = False
            self.killed = False

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

        def join(self, timeout=None):
            return None

        def close(self):
            if self.alive:
                raise ValueError("Cannot close a process while it is still running.")
            self.closed = True

    engine = ProcessCompletionEngine(
        {"smollm2-135m-xdna1": FakeDecoder()}, decoder_factory=None, timeout=5
    )
    process = StuckProcess()
    engine._process = process
    try:
        engine._terminate_locked(count_restart=True)
        assert engine._process is None
        assert not process.closed
        assert engine._retired_processes == [process]
        assert process.terminated and process.killed
        try:
            engine._start_locked()
        except RuntimeError as exc:
            assert "still running" in str(exc)
        else:
            raise AssertionError("startup must wait for retired worker cleanup")
        process.alive = False
        engine._terminate_locked(count_restart=False)
        assert process.closed
        assert engine._retired_processes == []
    finally:
        engine.close()


class EndlessStreamDecoder:
    """Stream until a marker file exists, so disconnects can cancel it."""

    context_length = 64

    def __init__(self, marker):
        self.marker = marker

    def generate_messages(self, messages, max_new_tokens):
        if not Path(self.marker).exists():
            yield "ok", None
            yield "", {"prompt_tokens": 1, "generated_tokens": 1}
            return
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            yield "tick", None
            time.sleep(0.02)
        yield "", {"prompt_tokens": 1, "generated_tokens": 1}


def test_streaming_client_disconnect_cancels_generation():
    """A closed streaming client must release the worker and the next request."""
    with tempfile.TemporaryDirectory() as directory:
        marker = Path(directory) / "stream"
        marker.touch()
        engine = ProcessCompletionEngine(
            {"smollm2-135m-xdna1": EndlessStreamDecoder(str(marker))},
            decoder_factory=None,
            timeout=10,
        )
        server = BoundedHTTPServer(
            ("127.0.0.1", 0),
            make_handler(engine, ServerConfig(api_key=API_KEY, request_timeout=10)),
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
        try:
            connection.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({**payload(), "stream": True}),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {API_KEY}",
                },
            )
            response = connection.getresponse()
            assert response.status == 200
            for _ in range(10):
                if b"tick" in response.readline():
                    break
            else:
                raise AssertionError("stream never produced a token")
            response.close()
            connection.close()
            deadline = time.monotonic() + 2
            while engine._process is not None and time.monotonic() < deadline:
                time.sleep(0.02)
            assert engine._process is None
            assert not engine.ready
            marker.unlink()
            status, body, _ = fetch(
                f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                payload(),
            )
            assert status == 200
            assert "ok" in body
        finally:
            connection.close()
            stop_server(server, thread)
            engine.close()


def test_multiple_choices_generation():
    """Ensure n > 1 produces multiple indexed choices in chat and streaming."""
    decoder = FakeDecoder()
    server, thread, base = start_server({"smollm2-135m-xdna1": decoder})
    try:
        # Non-streaming n=2
        status, body, _ = fetch(
            f"{base}/v1/chat/completions", {**payload(), "n": 2}
        )
        assert status == 200
        data = json.loads(body)
        assert len(data["choices"]) == 2
        assert data["choices"][0]["index"] == 0
        assert data["choices"][1]["index"] == 1
        assert data["choices"][0]["message"]["content"] == "Hello!"
        assert data["choices"][1]["message"]["content"] == "Hello!"
        assert data["usage"]["completion_tokens"] == 4

        # Streaming n=2
        status, body, _ = fetch(
            f"{base}/v1/chat/completions", {**payload(), "n": 2, "stream": True}
        )
        assert status == 200
        events = [
            json.loads(line.removeprefix("data: "))
            for line in body.splitlines()
            if line.startswith("data: {")
        ]
        indices = {
            ev["choices"][0]["index"]
            for ev in events
            if ev.get("choices") and ev["choices"][0].get("index") is not None
        }
        assert indices == {0, 1}
        assert "[DONE]" in body
    finally:
        stop_server(server, thread)


def test_completions_endpoint():
    """Validate POST /v1/completions with text prompts, streaming, and error checks."""
    decoder = FakeDecoder()
    server, thread, base = start_server({"smollm2-135m-xdna1": decoder})
    try:
        # Standard text completion
        req = {"model": "smollm2-135m-xdna1", "prompt": "Hello", "max_tokens": 5}
        status, body, _ = fetch(f"{base}/v1/completions", req)
        assert status == 200
        data = json.loads(body)
        assert data["object"] == "text_completion"
        assert len(data["choices"]) == 1
        assert data["choices"][0]["index"] == 0
        assert data["choices"][0]["text"] == "Hello!"
        assert data["choices"][0]["finish_reason"] == "length"
        assert data["usage"]["completion_tokens"] == 2

        # Array prompt
        req_arr = {"model": "smollm2-135m-xdna1", "prompt": ["Hello"], "max_tokens": 5}
        status, body, _ = fetch(f"{base}/v1/completions", req_arr)
        assert status == 200

        # Text completion with n=2
        status, body, _ = fetch(f"{base}/v1/completions", {**req, "n": 2})
        assert status == 200
        data_n2 = json.loads(body)
        assert len(data_n2["choices"]) == 2
        assert data_n2["choices"][0]["index"] == 0
        assert data_n2["choices"][1]["index"] == 1
        assert data_n2["choices"][0]["text"] == "Hello!"

        # Streaming text completion
        status, body, _ = fetch(f"{base}/v1/completions", {**req, "stream": True})
        assert status == 200
        assert "text_completion" in body
        assert "[DONE]" in body

        # Echo parameter test (non-streaming)
        status, body, _ = fetch(f"{base}/v1/completions", {**req, "echo": True})
        assert status == 200
        data_echo = json.loads(body)
        assert data_echo["choices"][0]["text"] == "HelloHello!"

        # Echo parameter test (streaming)
        status, body, _ = fetch(f"{base}/v1/completions", {**req, "echo": True, "stream": True})
        assert status == 200
        assert '"text":"Hello"' in body

        # Validation errors
        for bad_prompt in (
            {},
            {"prompt": ""},
            {"prompt": None},
            {"prompt": 123},
            {"prompt": []},
            {"prompt": [123]},
            {"prompt": ["first", "second"]},
            {"echo": "yes"},
            {"suffix": 123},
            {"suffix": "fill-in-the-middle"},
            {"best_of": "two"},
            {"best_of": 0},
            {"best_of": 2},
            {"n": 2, "best_of": 1},
        ):
            status, _, _ = fetch(f"{base}/v1/completions", {"model": "smollm2-135m-xdna1", **bad_prompt})
            assert status == 400
    finally:
        stop_server(server, thread)


def test_metrics_and_health_probes():
    """Verify Prometheus /metrics and k8s liveness/readiness probe aliases."""
    decoder = FakeDecoder()
    server, thread, base = start_server({"smollm2-135m-xdna1": decoder})
    try:
        # Root informational endpoint
        status, body, _ = fetch(f"{base}/")
        assert status == 200
        root_data = json.loads(body)
        assert root_data["service"] == "hawkpoint-npu-api"
        assert "/metrics" in root_data["endpoints"]
        assert "/openapi.json" in root_data["endpoints"]
        assert "/v1/chat/completions" in root_data["endpoints"]

        # OpenAPI specification route
        status, body, _ = fetch(f"{base}/openapi.json")
        assert status == 200
        spec = json.loads(body)
        assert spec["openapi"] == "3.1.0"
        assert "/v1/chat/completions" in spec["paths"]
        assert "/v1/completions" in spec["paths"]

        # Liveness probe alias
        status, body, _ = fetch(f"{base}/health/live")
        assert status == 200
        assert json.loads(body)["status"] == "ok"

        # Readiness probe alias
        status, body, _ = fetch(f"{base}/health/ready")
        assert status == 200
        assert json.loads(body)["status"] == "ready"

        # Unauthenticated request to /metrics must be rejected
        unauth_status, _, _ = fetch(f"{base}/metrics", api_key=None)
        assert unauth_status == 401

        # Unknown route must record to /unknown instead of leaking arbitrary path label
        unknown_status, _, _ = fetch(f"{base}/nonexistent-route-path", api_key=None)
        assert unknown_status == 404

        # Send an authenticated chat completion request
        req = {
            "model": "smollm2-135m-xdna1",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 5,
        }
        status, _, _ = fetch(f"{base}/v1/chat/completions", req)
        assert status == 200

        # Fetch Prometheus metrics with valid bearer token
        status, body, headers = fetch(f"{base}/metrics")
        assert status == 200
        content_type = headers.get("Content-Type", "")
        assert "text/plain" in content_type
        assert "version=0.0.4" in content_type
        assert "# TYPE hawkpoint_api_requests_total counter" in body
        assert 'hawkpoint_api_requests_total{endpoint="/v1/chat/completions",status="200"} 1' in body
        assert 'hawkpoint_api_requests_total{endpoint="/unknown",status="404"} 1' in body
        assert 'hawkpoint_api_requests_total{endpoint="/metrics",status="401"} 1' in body
        assert "hawkpoint_api_active_requests 0" in body
        assert "hawkpoint_worker_restarts_total 0" in body
        assert 'hawkpoint_tokens_generated_total{model="smollm2-135m-xdna1"} 2' in body
        assert 'hawkpoint_inference_duration_seconds_count{model="smollm2-135m-xdna1"} 1' in body
        assert body.endswith("# EOF\n")
    finally:
        stop_server(server, thread)


def main():
    """Validate CLI settings, create the worker and HTTP server, and serve traffic."""
    test_shutdown_deadline_cancels_worker()
    test_abort_does_not_wait_for_stream_consumer()
    test_inference_tracker_drains_admitted_work()
    test_serve_closes_resources()
    test_modern_token_alias_routes_and_headers()
    test_rate_limiter_evicts_idle_clients()
    test_strict_request_types()
    test_stop_and_logprobs_options()
    test_worker_forwards_output_options()
    test_stream_usage_and_errors()
    test_timeout_closes_generation()
    test_body_read_timeout()
    test_cancelled_process_generation_recovers()
    test_terminate_does_not_close_alive_process()
    test_streaming_client_disconnect_cancels_generation()
    test_protocol_and_security()
    test_sampling_parameters_reach_the_decoder()
    test_backpressure_and_safe_errors()
    test_hard_process_timeout()
    test_queued_worker_request_respects_deadline()
    test_queue_timeout_preserves_active_worker()
    test_multiple_choices_share_request_deadline()
    test_dead_worker_is_reaped_before_restart()
    test_worker_error_forces_restart()
    test_inference_error_recreates_worker()
    test_model_switch_releases_previous_decoder()
    test_supplied_decoder_context_wins_over_override()
    test_multiple_choices_generation()
    test_completions_endpoint()
    test_metrics_and_health_probes()
    print("PASS API security and protocol")


if __name__ == "__main__":
    main()
