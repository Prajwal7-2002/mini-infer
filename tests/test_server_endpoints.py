"""The server must describe the model it actually serves (clients such as servebench
record this). Regression: /v1/models always listed the 0.5B model."""

from fastapi.testclient import TestClient

from mini_infer import __version__, server


def test_models_and_health_report_the_served_model(monkeypatch):
    monkeypatch.setattr(server, "model_name", "Qwen/Qwen2.5-1.5B-Instruct")
    client = TestClient(server.app)

    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == ["Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5-1.5b"]

    health = client.get("/health").json()
    assert health == {
        "status": "ok",
        "engine": "mini-infer",
        "version": __version__,
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
    }


def test_short_model_id():
    assert server.short_model_id("Qwen/Qwen2.5-0.5B-Instruct") == "qwen2.5-0.5b"
    assert server.short_model_id("D:\\models\\Qwen2.5-3B-Instruct\\") == "qwen2.5-3b"
    assert server.short_model_id("my-model") == "my-model"


class _FakeSequence:
    def __init__(self, seq_id: str, max_tokens: int, stop_token_ids: set[int] | None = None):
        from mini_infer.scheduler.continuous import SequenceStatus

        self.request_id = seq_id
        self.prompt_token_ids = [1, 2, 3]
        self.output_token_ids: list[int] = []
        self.max_tokens = max_tokens
        self.stop_token_ids = stop_token_ids or set()
        self.status = SequenceStatus.WAITING

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def total_tokens(self) -> int:
        return self.num_prompt_tokens + self.num_output_tokens


class _FakeEngine:
    def __init__(self, scripted_tokens: list[int]):
        self._scripted = list(scripted_tokens)
        self._seq: _FakeSequence | None = None

    def add_request(
        self,
        prompt_token_ids,
        max_tokens=128,
        temperature=0.0,
        top_p=1.0,
        stop_token_ids=None,
        **kwargs,
    ):
        self._seq = _FakeSequence("req1", max_tokens=max_tokens, stop_token_ids=stop_token_ids)
        return self._seq

    def step(self):
        from mini_infer.scheduler.continuous import SequenceStatus

        assert self._seq is not None
        if self._seq.status == SequenceStatus.FINISHED:
            return []
        tok = self._scripted.pop(0)
        self._seq.output_token_ids.append(tok)
        if (
            tok in self._seq.stop_token_ids
            or len(self._seq.output_token_ids) >= self._seq.max_tokens
        ):
            self._seq.status = SequenceStatus.FINISHED
        return [(self._seq, tok)]


class _Utf8ChunkTokenizer:
    eos_token_id = 999
    unk_token_id = 998
    _byte_map = {10: b"h", 11: b"i", 12: b" ", 13: b"\xf0", 14: b"\x9f", 15: b"\x9a", 16: b"\x80"}

    def encode(self, text: str) -> list[int]:
        return [1, 2, 3]

    def convert_tokens_to_ids(self, token: str) -> int:
        return 999 if token == "<|im_end|>" else self.unk_token_id

    def decode(self, token_ids: list[int]) -> str:
        raw = b"".join(self._byte_map[t] for t in token_ids)
        return raw.decode("utf-8", errors="replace")


def test_finish_reason_distinguishes_length_vs_stop(monkeypatch):
    import json

    monkeypatch.setattr(server, "tokenizer", _Utf8ChunkTokenizer())
    client = TestClient(server.app)

    # Case 1: max_tokens=2 hit before stop token -> finish_reason == "length" (non-streaming & SSE)
    monkeypatch.setattr(server, "engine", _FakeEngine([10, 11, 12]))
    resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "stream": False},
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["finish_reason"] == "length"

    monkeypatch.setattr(server, "engine", _FakeEngine([10, 11, 12]))
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "stream": True},
    ) as stream_resp:
        events = [
            json.loads(line[6:])
            for line in stream_resp.iter_lines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
    assert events[-1]["choices"][0]["finish_reason"] == "length"

    # Case 2: EOS token (999) hit before max_tokens -> finish_reason == "stop"
    monkeypatch.setattr(server, "engine", _FakeEngine([10, 999]))
    resp_stop = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "stream": False},
    )
    assert resp_stop.json()["choices"][0]["finish_reason"] == "stop"
    assert resp_stop.json()["choices"][0]["message"]["content"] == "h"


def test_streaming_preserves_multibyte_utf8_across_tokens(monkeypatch):
    import json

    monkeypatch.setattr(server, "tokenizer", _Utf8ChunkTokenizer())
    monkeypatch.setattr(server, "engine", _FakeEngine([10, 11, 12, 13, 14, 15, 16, 999]))
    client = TestClient(server.app)

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 10, "stream": True},
    ) as stream_resp:
        events = [
            json.loads(line[6:])
            for line in stream_resp.iter_lines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]

    deltas = [e["choices"][0]["delta"].get("content", "") for e in events]
    assert all("\ufffd" not in d for d in deltas), deltas
    assert "".join(deltas) == "hi 🚀"
    assert events[-1]["choices"][0]["finish_reason"] == "stop"


class _ConcurrentCountingFakeEngine:
    def __init__(self):
        self.sequences: list[_FakeSequence] = []
        self.step_calls = 0
        self._counter = 0

    def add_request(
        self,
        prompt_token_ids,
        max_tokens=128,
        temperature=0.0,
        top_p=1.0,
        stop_token_ids=None,
        **kwargs,
    ):
        from mini_infer.scheduler.continuous import SequenceStatus

        self._counter += 1
        seq = _FakeSequence(
            f"req-{self._counter}", max_tokens=max_tokens, stop_token_ids=stop_token_ids
        )
        seq.status = SequenceStatus.RUNNING
        self.sequences.append(seq)
        return seq

    def step(self):
        from mini_infer.scheduler.continuous import SequenceStatus

        self.step_calls += 1
        outputs = []
        for seq in self.sequences:
            if seq.status != SequenceStatus.FINISHED:
                tok = 10 + (len(seq.output_token_ids) % 3)
                seq.output_token_ids.append(tok)
                if len(seq.output_token_ids) >= seq.max_tokens:
                    seq.status = SequenceStatus.FINISHED
                outputs.append((seq, tok))
        return outputs


async def test_concurrent_requests_share_single_background_step_loop(monkeypatch):
    import asyncio
    import time

    import httpx

    fake_engine = _ConcurrentCountingFakeEngine()
    orig_step = fake_engine.step

    def slow_step():
        time.sleep(0.02)
        return orig_step()

    fake_engine.step = slow_step  # type: ignore[method-assign]
    monkeypatch.setattr(server, "tokenizer", _Utf8ChunkTokenizer())
    monkeypatch.setattr(server, "engine", fake_engine)

    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        req_task = asyncio.gather(
            *[
                client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": f"q{i}"}], "max_tokens": 4},
                )
                for i in range(3)
            ]
        )
        # /health must respond without waiting for all 4 slow steps (~80ms) on the event loop.
        await asyncio.sleep(0.005)
        t_h0 = time.perf_counter()
        health_resp = await client.get("/health")
        health_ms = (time.perf_counter() - t_h0) * 1000.0
        responses = await req_task

    assert health_resp.status_code == 200
    assert health_ms < 50.0, f"/health was blocked on event loop ({health_ms:.1f} ms)"
    assert all(r.status_code == 200 for r in responses)
    # All 3 concurrent requests share 4 batch steps, not 3 * 4 = 12 redundant steps.
    assert fake_engine.step_calls <= 6, (
        f"expected shared background stepping, got {fake_engine.step_calls}"
    )


def test_chat_completions_stop_string_and_cli_serve_options(monkeypatch):
    import typer
    from typer.testing import CliRunner

    from mini_infer.cli import app

    class _StopStringTokenizer:
        eos_token_id = 999
        unk_token_id = 998
        _tokens = {10: "hello", 11: "\n", 12: "world"}

        def encode(self, text: str) -> list[int]:
            return [1, 2]

        def convert_tokens_to_ids(self, token: str) -> int:
            return self.unk_token_id

        def decode(self, token_ids: list[int]) -> str:
            return "".join(self._tokens[t] for t in token_ids)

    monkeypatch.setattr(server, "tokenizer", _StopStringTokenizer())
    monkeypatch.setattr(server, "engine", _FakeEngine([10, 11, 12, 999]))
    client = TestClient(server.app)

    resp = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 5,
            "stop": ["\n"],
            "seed": 42,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["choices"][0]["message"]["content"] == "hello"
    assert body["choices"][0]["finish_reason"] == "stop"

    import json

    monkeypatch.setattr(server, "engine", _FakeEngine([10, 11, 12, 999]))
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 5,
            "stop": ["\n"],
            "stream": True,
        },
    ) as stream_resp:
        events = [
            json.loads(line[6:])
            for line in stream_resp.iter_lines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
    streamed = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
    assert streamed == "hello"
    assert events[-1]["choices"][0]["finish_reason"] == "stop"
    assert server.engine._seq.status.value == "FINISHED"

    runner = CliRunner()
    help_res = runner.invoke(app, ["serve", "--help"])
    assert help_res.exit_code == 0

    serve_cmd = typer.main.get_command(app).commands["serve"]
    registered_flags = {opt for p in serve_cmd.params for opt in (p.opts + p.secondary_opts)}
    for flag in (
        "--draft-model",
        "--speculative-k",
        "--max-batch-size",
        "--chunked-prefill-size",
        "--prefix-caching",
        "--no-prefix-caching",
    ):
        assert flag in registered_flags


def test_chat_completions_agent_messages_and_tool_calls(monkeypatch):
    import json

    class _ToolTokenizer:
        eos_token_id = 999
        unk_token_id = 998
        _text = '<tool_call>\n{"name": "read_file", "arguments": {"path": "app.py"}}\n</tool_call>'

        def encode(self, text: str) -> list[int]:
            return [1, 2, 3]

        def convert_tokens_to_ids(self, token: str) -> int:
            return self.unk_token_id

        def decode(self, token_ids: list[int]) -> str:
            # Map token IDs 1..len(_text) to slices so streaming works character-by-character.
            return "".join(self._text[t - 1] for t in token_ids if 1 <= t <= len(self._text))

    tok = _ToolTokenizer()
    token_seq = list(range(1, len(tok._text) + 1)) + [999]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
    ]
    agent_messages = [
        {"role": "user", "content": [{"type": "text", "text": "Read app.py"}]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_prev",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_prev", "name": "read_file", "content": "pass"},
    ]

    monkeypatch.setattr(server, "tokenizer", tok)
    monkeypatch.setattr(server, "engine", _FakeEngine(token_seq))
    client = TestClient(server.app)

    # Non-streaming returns structured tool_calls and finish_reason="tool_calls"
    resp = client.post(
        "/v1/chat/completions",
        json={"messages": agent_messages, "tools": tools, "max_tokens": 200},
    )
    assert resp.status_code == 200
    choice = resp.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "read_file"

    # Streaming emits delta.tool_calls and final finish_reason="tool_calls"
    monkeypatch.setattr(server, "engine", _FakeEngine(token_seq))
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"messages": agent_messages, "tools": tools, "max_tokens": 200, "stream": True},
    ) as stream_resp:
        assert stream_resp.status_code == 200
        events = [
            json.loads(line[6:])
            for line in stream_resp.iter_lines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
    tool_deltas = [e["choices"][0]["delta"].get("tool_calls") for e in events]
    assert any(tool_deltas)
    assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"

    # Unsupported response_format fails loudly with HTTP 400
    bad_resp = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema"},
        },
    )
    assert bad_resp.status_code == 400


def test_completions_and_fim_suffix(monkeypatch):
    import json

    class _FimTokenizer:
        eos_token_id = 999
        unk_token_id = 998
        last_encoded = ""
        _tokens = {10: "return ", 11: "x + 1"}

        def encode(self, text: str) -> list[int]:
            self.last_encoded = text
            return [1, 2, 3]

        def convert_tokens_to_ids(self, token: str) -> int:
            return self.unk_token_id

        def decode(self, token_ids: list[int]) -> str:
            return "".join(self._tokens.get(t, "") for t in token_ids)

    tok = _FimTokenizer()
    monkeypatch.setattr(server, "tokenizer", tok)
    monkeypatch.setattr(server, "engine", _FakeEngine([10, 11, 999]))
    client = TestClient(server.app)

    resp = client.post(
        "/v1/completions",
        json={
            "model": "qwen2.5-coder-1.5b",
            "prompt": "def inc(x):\n    ",
            "suffix": "\nprint(inc(2))",
            "max_tokens": 16,
        },
    )
    assert resp.status_code == 200
    assert (
        tok.last_encoded
        == "<|fim_prefix|>def inc(x):\n    <|fim_suffix|>\nprint(inc(2))<|fim_middle|>"
    )
    data = resp.json()
    assert data["object"] == "text_completion"
    assert data["choices"][0]["text"] == "return x + 1"
    assert data["choices"][0]["finish_reason"] == "stop"

    # Streaming /v1/completions
    monkeypatch.setattr(server, "engine", _FakeEngine([10, 11, 999]))
    with client.stream(
        "POST",
        "/v1/completions",
        json={"prompt": "def inc(x):\n    ", "max_tokens": 16, "stream": True},
    ) as stream_resp:
        assert stream_resp.status_code == 200
        events = [
            json.loads(line[6:])
            for line in stream_resp.iter_lines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
    assert "".join(e["choices"][0].get("text", "") for e in events) == "return x + 1"
    assert events[-1]["choices"][0]["finish_reason"] == "stop"


def test_single_request_memory_error_does_not_poison_runner(monkeypatch):
    from mini_infer.scheduler.continuous import SequenceStatus

    class _OomThenOkEngine:
        def __init__(self):
            self.sequences = []
            self.counter = 0

        def add_request(self, prompt_token_ids, max_tokens=128, stop_token_ids=None, **kwargs):
            self.counter += 1
            seq = _FakeSequence(
                f"r-{self.counter}", max_tokens=max_tokens, stop_token_ids=stop_token_ids
            )
            seq.prompt_token_ids = list(prompt_token_ids)
            seq.status = SequenceStatus.RUNNING
            self.sequences.append(seq)
            return seq

        def step(self):
            active = [s for s in self.sequences if s.status != SequenceStatus.FINISHED]
            if not active:
                return []
            if any(len(s.prompt_token_ids) > 10 for s in active):
                raise MemoryError("Paged KV-Cache pool exhausted")
            out = []
            for s in active:
                s.output_token_ids.append(10)
                if len(s.output_token_ids) >= s.max_tokens:
                    s.status = SequenceStatus.FINISHED
                out.append((s, 10))
            return out

    class _LenTok:
        eos_token_id = 999
        unk_token_id = 998

        def encode(self, text: str) -> list[int]:
            return [1] * (20 if "TOO_LONG" in text else 3)

        def convert_tokens_to_ids(self, token: str) -> int:
            return self.unk_token_id

        def decode(self, token_ids: list[int]) -> str:
            return "ok"

    monkeypatch.setattr(server, "tokenizer", _LenTok())
    monkeypatch.setattr(server, "engine", _OomThenOkEngine())
    client = TestClient(server.app)

    oom_resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "TOO_LONG"}], "max_tokens": 2},
    )
    assert oom_resp.status_code in (500, 507)

    ok_resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "short"}], "max_tokens": 1},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["choices"][0]["message"]["content"] == "ok"
