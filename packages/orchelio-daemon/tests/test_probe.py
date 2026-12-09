"""`probe.py`: the wall-clock measurement that calibration, the cloud's monitor and measure_e2e share."""

from __future__ import annotations

import json

import httpx
import pytest

from orchelio_daemon.backend import BackendError, Chunk, FakeBackend
from orchelio_daemon.probe import measure_chunks, median, probe_backend, probe_openai_sse


class Clock:
    """A clock the test advances by hand: each read returns the next scripted instant."""

    def __init__(self, *instants: float):
        self.instants = list(instants)

    def __call__(self) -> float:
        return self.instants.pop(0) if len(self.instants) > 1 else self.instants[0]


class TestMeasureChunks:
    def test_first_visible_char_and_display_speed_come_from_the_wall_clock(self):
        # t0 = 0.0 is given, so the clock is read once per chunk: the role-only chunk at 0.1 is not
        # visible; "Hello" lands at 0.5 (first char), " world" at 0.7 (last char); the final empty
        # chunk with the usage closes at 0.8.
        clock = Clock(0.1, 0.5, 0.7, 0.8)
        chunks = iter([Chunk(text=""), Chunk(text="Hello"), Chunk(text=" world"),
                       Chunk(text="", done=True, prompt_tokens=12, completion_tokens=3,
                             raw={"load_duration": 2_000_000_000})])
        r = measure_chunks(chunks, clock=clock, t0=0.0)
        assert r.first_char_ms == 500.0
        assert r.total_ms == 800.0
        assert r.visible_chars == len("Hello world") and r.visible_chunks == 2
        assert r.display_cps == pytest.approx(len("Hello world") / 0.2)
        assert r.prompt_tokens == 12 and r.completion_tokens == 3
        assert r.load_ms == 2000.0           # Ollama's nanoseconds → ms

    def test_display_seconds_per_token_count_only_the_visible_tokens(self):
        """A thinking model bills 100 tokens of which 90 were never shown; the display phase (0.5 s for
        "Hello world") is spread over the 10 visible ones, not the 100 billed."""
        clock = Clock(0.5, 1.0, 1.1)
        chunks = iter([Chunk(text="Hello"), Chunk(text=" world"),
                       Chunk(text="", done=True, prompt_tokens=12, completion_tokens=100,
                             reasoning_tokens=90)])
        r = measure_chunks(chunks, clock=clock, t0=0.0)
        assert r.reasoning_tokens == 90 and r.visible_tokens == 10
        assert r.sec_per_visible_token == pytest.approx(0.5 / 10)
        # one visible token, or no display span: no rate rather than a made-up one
        assert measure_chunks(iter([Chunk(text="x"), Chunk(text="", done=True, completion_tokens=1)]),
                              clock=Clock(0.5, 0.6), t0=0.0).sec_per_visible_token is None

    def test_a_single_chunk_answer_has_no_display_rate(self):
        # Google's compatible endpoint sends the whole answer in one chunk: no measurable display phase
        clock = Clock(1.0, 1.1)
        r = measure_chunks(iter([Chunk(text="1\n2\n3"), Chunk(text="", done=True)]), clock=clock, t0=0.0)
        assert r.first_char_ms == 1000.0 and r.display_cps is None and r.visible_chunks == 1

    def test_whitespace_only_chunks_are_not_a_first_character(self):
        clock = Clock(0.2, 0.4, 0.5)
        r = measure_chunks(iter([Chunk(text="\n"), Chunk(text="x"), Chunk(text="", done=True)]),
                           clock=clock, t0=0.0)
        assert r.first_char_ms == 400.0

    def test_a_stream_that_never_says_done_still_closes(self):
        clock = Clock(0.3, 0.6)
        r = measure_chunks(iter([Chunk(text="a")]), clock=clock, t0=0.0)
        assert r.ok and r.first_char_ms == 300.0 and r.total_ms == 600.0


class TestProbeBackend:
    def test_measures_through_a_backend_and_names_the_model(self):
        be = FakeBackend({"tiny": "one two three"})
        be.installed = ["tiny"]
        r = probe_backend(be, "tiny", [{"role": "user", "content": "hi"}])
        assert r.ok and r.model == "tiny" and r.answered_by == "tiny"
        assert r.visible_chars == len("one two three") and r.first_char_ms is not None

    def test_a_backend_error_is_a_failed_result_not_an_exception(self):
        class Broken(FakeBackend):
            def chat_stream(self, model, messages, *, options=None):
                raise BackendError("boom", model=model, kind="unavailable")
                yield  # pragma: no cover

        r = probe_backend(Broken({"tiny": "x"}), "tiny", [{"role": "user", "content": "hi"}])
        assert not r.ok and r.error.startswith("unavailable:") and r.total_ms is not None


def _sse(events: list[dict]) -> str:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


class TestProbeOpenAISSE:
    def test_reads_the_answering_model_the_request_id_and_the_usage(self):
        def ev(delta: dict, **more: object) -> dict:
            return {"id": "chatcmpl-1", "model": "qwen3:8b",
                    "choices": [{"index": 0, "delta": delta, **more}]}

        events = [
            ev({"role": "assistant", "content": ""}),
            ev({"content": "Hi"}),
            ev({"content": " there"}),
            {**ev({}, finish_reason="stop"),
             "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}},
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            assert body["model"] == "orchelio:quality" and body["stream"] is True
            headers = {"X-Request-Id": "req_abc", "Content-Type": "text/event-stream"}
            return httpx.Response(200, headers=headers, content=_sse(events))

        client = httpx.Client(transport=httpx.MockTransport(handler))
        r = probe_openai_sse(client, "http://daemon.test/v1", "orchelio:quality",
                             [{"role": "user", "content": "hi"}])
        assert r.ok and r.model == "orchelio:quality"
        assert r.answered_by == "qwen3:8b" and r.request_id == "req_abc"
        assert r.visible_chars == len("Hi there") and r.visible_chunks == 2
        assert r.prompt_tokens == 9 and r.completion_tokens == 2
        assert r.first_char_ms is not None and r.total_ms is not None

    def test_an_http_error_is_a_failed_result(self):
        def handler(request: httpx.Request) -> httpx.Response:
            err = {"error": {"code": "model_not_found", "message": "no such model"}}
            return httpx.Response(404, json=err)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        r = probe_openai_sse(client, "http://daemon.test/v1", "nope", [{"role": "user", "content": "hi"}])
        assert not r.ok and r.error.startswith("http 404") and "model_not_found" in r.error


def test_median_ignores_missing_values():
    assert median([3.0, None, 1.0, 2.0]) == 2.0
    assert median([4.0, 1.0]) == 2.5
    assert median([None]) is None
