import asyncio
import json
import threading
import time
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from mini_infer import __version__
from mini_infer.engine import InferenceEngine
from mini_infer.models.sampler import SamplingParams
from mini_infer.tool_protocol import (
    format_qwen_agent_chat,
    parse_tool_calls,
    tool_names,
    validate_agent_request_options,
)


class ChatMessage(BaseModel):
    model_config = {"extra": "ignore"}
    role: str
    content: str | list[dict[str, Any]] | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    model_config = {"extra": "ignore"}
    model: str = "qwen2.5-0.5b"
    messages: list[ChatMessage]
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 1024
    stream: bool = False
    stop: str | list[str] | None = None
    seed: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None


class CompletionRequest(BaseModel):
    model_config = {"extra": "ignore"}
    model: str = "qwen2.5-0.5b"
    prompt: str | list[str]
    suffix: str | None = None
    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    stream: bool = False
    stop: str | list[str] | None = None
    seed: int | None = None


app = FastAPI(title="mini-infer", description="Continuous-Batching LLM Inference Server")
engine: InferenceEngine | None = None
tokenizer = None
# Hugging Face repo id or local path of the model being served (set by `mini-infer serve`).
model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"


def short_model_id(name: str) -> str:
    """'Qwen/Qwen2.5-1.5B-Instruct' -> 'qwen2.5-1.5b' (the short alias clients may use)."""
    base = name.replace("\\", "/").rstrip("/").split("/")[-1].lower()
    return base.removesuffix("-instruct")


def format_qwen_chat(
    messages: list[ChatMessage],
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    response_format: dict[str, Any] | None = None,
) -> str:
    """Format OpenAI messages (including tool turns) using the Qwen2.5 template."""
    msg_dicts = [m.model_dump() for m in messages]
    return format_qwen_agent_chat(
        msg_dicts, tools=tools, tool_choice=tool_choice, response_format=response_format
    )


@app.get("/health")
async def health():
    return {"status": "ok", "engine": "mini-infer", "version": __version__, "model": model_name}


@app.get("/v1/models")
async def list_models():
    """The model actually being served, under its full name and its short alias."""
    created = int(time.time())
    ids = list(dict.fromkeys([model_name, short_model_id(model_name)]))
    return {
        "object": "list",
        "data": [
            {"id": i, "object": "model", "created": created, "owned_by": "mini-infer"} for i in ids
        ],
    }


engine_lock: asyncio.Lock | None = None


def get_engine_lock() -> asyncio.Lock:
    global engine_lock
    if engine_lock is None:
        engine_lock = asyncio.Lock()
    return engine_lock


class _EngineRunner:
    """Single background step loop per (event loop, engine) to avoid per-request polling."""

    def __init__(self, active_engine: InferenceEngine, loop: asyncio.AbstractEventLoop):
        self.engine = active_engine
        self.loop = loop
        self._sync_lock = threading.Lock()
        self._wake_event = asyncio.Event()
        self.step_cond = asyncio.Condition()
        self.last_error: BaseException | None = None
        self._task: asyncio.Task[None] | None = None

    def _ensure_started(self) -> None:
        if self._task is None or self._task.done():
            self.last_error = None
            self._task = self.loop.create_task(self._run())

    def _has_unfinished(self) -> bool:
        scheduler = getattr(self.engine, "scheduler", None)
        if scheduler is not None:
            return bool(scheduler.has_unfinished_sequences())
        # Fallback for test doubles that expose `.sequences` instead of `.scheduler`.
        seqs = getattr(self.engine, "sequences", None)
        if seqs is not None:
            return any(s.status.value != "FINISHED" for s in seqs)
        seq = getattr(self.engine, "_seq", None)
        return seq is not None and seq.status.value != "FINISHED"

    def _step_once(self) -> None:
        with self._sync_lock:
            if self._has_unfinished():
                self.engine.step()

    def submit(self, **add_kwargs):
        with self._sync_lock:
            seq = self.engine.add_request(**add_kwargs)
        self._ensure_started()
        self._wake_event.set()
        return seq

    def cancel(self, seq) -> None:
        """Mark a sequence finished under the engine lock so GPU/KV slots reclaim immediately."""
        from mini_infer.scheduler.continuous import SequenceStatus

        with self._sync_lock:
            if getattr(seq, "status", None) != SequenceStatus.FINISHED:
                seq.status = SequenceStatus.FINISHED
        self._wake_event.set()

    def _fail_active_sequences(self, exc: BaseException) -> None:
        from mini_infer.scheduler.continuous import SequenceStatus

        err_msg = str(exc) or type(exc).__name__
        err_status = 507 if isinstance(exc, MemoryError) else 500
        with self._sync_lock:
            scheduler = getattr(self.engine, "scheduler", None)
            if scheduler is not None:
                for s in list(scheduler.running) + list(scheduler.waiting):
                    s.error = err_msg
                    s.error_status = err_status
                    if hasattr(s, "free"):
                        s.free(scheduler.block_pool)
                    s.status = SequenceStatus.FINISHED
                scheduler.running.clear()
                scheduler.waiting.clear()
                return
            seqs = getattr(self.engine, "sequences", None)
            if seqs is not None:
                for s in seqs:
                    if s.status != SequenceStatus.FINISHED:
                        s.error = err_msg
                        s.error_status = err_status
                        s.status = SequenceStatus.FINISHED
                return
            seq = getattr(self.engine, "_seq", None)
            if seq is not None and seq.status != SequenceStatus.FINISHED:
                seq.error = err_msg
                seq.error_status = err_status
                seq.status = SequenceStatus.FINISHED

    async def _run(self) -> None:
        while True:
            await self._wake_event.wait()
            self._wake_event.clear()
            while self._has_unfinished():
                try:
                    await asyncio.to_thread(self._step_once)
                except Exception as exc:
                    self._fail_active_sequences(exc)
                    async with self.step_cond:
                        self.step_cond.notify_all()
                    break
                except BaseException as exc:
                    self.last_error = exc
                    async with self.step_cond:
                        self.step_cond.notify_all()
                    return
                async with self.step_cond:
                    self.step_cond.notify_all()
                await asyncio.sleep(0)


_runner_state: tuple[asyncio.AbstractEventLoop, object, _EngineRunner] | None = None


def _get_runner(active_engine: InferenceEngine) -> _EngineRunner:
    global _runner_state
    loop = asyncio.get_running_loop()
    if _runner_state is not None:
        old_loop, old_engine, old_runner = _runner_state
        if old_loop is loop and old_engine is active_engine:
            return old_runner
        if old_loop is loop and old_runner._task is not None and not old_runner._task.done():
            old_runner._task.cancel()
    runner = _EngineRunner(active_engine, loop)
    _runner_state = (loop, active_engine, runner)
    return runner


def _finish_reason(seq) -> str:
    """Return OpenAI finish_reason ('stop' for stop-token hit, 'length' otherwise)."""
    if seq.output_token_ids and seq.output_token_ids[-1] in seq.stop_token_ids:
        return "stop"
    return "length"


def _visible_output_tokens(seq) -> list[int]:
    """Return generated tokens excluding a trailing stop token."""
    tokens = seq.output_token_ids
    if tokens and tokens[-1] in seq.stop_token_ids:
        return tokens[:-1]
    return tokens


def _decode_tokens(token_ids: list[int]) -> str:
    """Decode token IDs using the active tokenizer or character fallback."""
    if tokenizer is not None:
        return tokenizer.decode(token_ids)
    return "".join(chr(t) for t in token_ids)


def _normalize_stop_strings(stop: str | list[str] | None) -> list[str]:
    if stop is None:
        return []
    raw = [stop] if isinstance(stop, str) else list(stop)
    return [s for s in raw if s]


def _apply_stop_strings(text: str, stop_strings: list[str]) -> tuple[str, bool]:
    """Truncate text at the earliest matching stop string, returning (text, matched)."""
    earliest = len(text)
    matched = False
    for s in stop_strings:
        idx = text.find(s)
        if idx != -1 and idx < earliest:
            earliest = idx
            matched = True
    return (text[:earliest], True) if matched else (text, False)


_TOOL_TAG = "<tool_call>"


def _safe_stream_text_end(
    decoded: str,
    emitted_len: int,
    stop_hold: int,
    finished: bool,
    stop_matched: bool,
    tools_enabled: bool,
) -> int:
    """Compute exclusive end index safe to emit in delta.content while streaming."""
    if finished or stop_matched:
        return len(decoded)

    end = len(decoded) - stop_hold if stop_hold > 0 else len(decoded)
    if tools_enabled:
        tag_idx = decoded.find(_TOOL_TAG, emitted_len)
        if tag_idx != -1:
            end = min(end, tag_idx)
        else:
            # Hold back trailing characters if they could begin a `<tool_call>` tag.
            max_prefix = min(len(_TOOL_TAG) - 1, len(decoded) - emitted_len)
            for k in range(max_prefix, 0, -1):
                if decoded.endswith(_TOOL_TAG[:k]):
                    end = min(end, len(decoded) - k)
                    break
    return max(emitted_len, end)


def _submit_prompt_request(
    prompt_text: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    stop: str | list[str] | None,
    seed: int | None,
    extra_stop_tokens: tuple[str, ...] = ("<|im_end|>",),
) -> tuple[_EngineRunner, Any, list[str]]:
    """Tokenize prompt, collect stop IDs, and submit sequence to background runner."""
    assert engine is not None
    if tokenizer is not None:
        prompt_token_ids = tokenizer.encode(prompt_text)
    else:
        prompt_token_ids = [ord(c) % 256 for c in prompt_text]

    stop_token_ids: set[int] = set()
    if tokenizer is not None:
        if tokenizer.eos_token_id is not None:
            stop_token_ids.add(tokenizer.eos_token_id)
        for tok_str in extra_stop_tokens:
            try:
                tok_id = tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tok_id, int) and tok_id != tokenizer.unk_token_id:
                    stop_token_ids.add(tok_id)
            except Exception:
                pass

    stop_strings = _normalize_stop_strings(stop)
    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        stop_token_ids=stop_token_ids,
        seed=seed,
    )
    runner = _get_runner(engine)
    seq = runner.submit(
        prompt_token_ids=prompt_token_ids,
        sampling_params=sampling_params,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        stop_token_ids=stop_token_ids,
    )
    return runner, seq, stop_strings


def _check_seq_error(runner: _EngineRunner, seq: Any, http: bool) -> None:
    """Raise HTTPException or RuntimeError if sequence or runner failed."""
    seq_err = getattr(seq, "error", None)
    if seq_err is not None:
        if http:
            raise HTTPException(status_code=getattr(seq, "error_status", 500), detail=seq_err)
        raise RuntimeError(seq_err)
    if runner.last_error is not None:
        if http:
            raise HTTPException(status_code=500, detail=str(runner.last_error))
        raise RuntimeError(str(runner.last_error))


async def _wait_for_completion(runner: _EngineRunner, seq: Any) -> None:
    """Wait on background step notifications until a sequence finishes or errors."""
    async with runner.step_cond:
        while seq.status.value != "FINISHED":
            _check_seq_error(runner, seq, http=True)
            await runner.step_cond.wait()
        _check_seq_error(runner, seq, http=True)


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized")

    try:
        validate_agent_request_options(request.tools, request.tool_choice, request.response_format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tools_enabled = bool(request.tools) and request.tool_choice != "none"
    prompt_text = format_qwen_chat(
        request.messages,
        tools=request.tools,
        tool_choice=request.tool_choice,
        response_format=request.response_format,
    )
    runner, seq, stop_strings = _submit_prompt_request(
        prompt_text,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        stop=request.stop,
        seed=request.seed,
    )

    if not request.stream:
        await _wait_for_completion(runner, seq)

        output_text = _decode_tokens(_visible_output_tokens(seq))
        output_text, stop_matched = _apply_stop_strings(output_text, stop_strings)

        tool_calls: list[dict[str, Any]] = []
        msg_content: str | None = output_text
        if tools_enabled:
            msg_content, tool_calls = parse_tool_calls(output_text, tool_names(request.tools))

        if tool_calls:
            finish_reason = "tool_calls"
        else:
            finish_reason = "stop" if stop_matched else _finish_reason(seq)

        message_payload: dict[str, Any] = {"role": "assistant", "content": msg_content}
        if tool_calls:
            message_payload["tool_calls"] = tool_calls

        return {
            "id": f"chatcmpl-{seq.request_id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": message_payload,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": seq.num_prompt_tokens,
                "completion_tokens": seq.num_output_tokens,
                "total_tokens": seq.total_tokens,
            },
        }

    # Streaming mode with SSE
    async def stream_generator() -> AsyncGenerator[str, None]:
        created_time = int(time.time())
        emitted_text = ""
        final_decoded = ""
        stop_hold = max((len(s) for s in stop_strings), default=0) - 1
        stop_matched = False

        try:
            while True:
                async with runner.step_cond:
                    while True:
                        _check_seq_error(runner, seq, http=False)
                        if getattr(seq, "was_preempted", False) and emitted_text:
                            raise RuntimeError(
                                "Sequence was preempted mid-stream under KV memory pressure."
                            )
                        finished = seq.status.value == "FINISHED"
                        visible = _visible_output_tokens(seq)
                        delta = ""
                        if visible:
                            decoded = _decode_tokens(visible)
                            if not finished and decoded.endswith("\ufffd"):
                                decoded = decoded.rstrip("\ufffd")
                            decoded, stop_matched = _apply_stop_strings(decoded, stop_strings)
                            final_decoded = decoded
                            # While streaming with tools enabled, hold potential `<tool_call>` blocks
                            # until stream end so structured tool_calls can be cleanly separated.
                            hold_finished = finished or stop_matched
                            safe_end = _safe_stream_text_end(
                                decoded,
                                len(emitted_text),
                                stop_hold,
                                finished=False
                                if (tools_enabled and hold_finished)
                                else hold_finished,
                                stop_matched=False
                                if (tools_enabled and hold_finished)
                                else stop_matched,
                                tools_enabled=tools_enabled,
                            )
                            delta = decoded[len(emitted_text) : safe_end]
                        if delta or finished or stop_matched:
                            break
                        await runner.step_cond.wait()

                if delta:
                    emitted_text += delta
                    chunk = {
                        "id": f"chatcmpl-{seq.request_id}",
                        "object": "chat.completion.chunk",
                        "created": created_time,
                        "model": request.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": delta},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"

                if finished or stop_matched:
                    break

            emitted_tool_calls: list[dict[str, Any]] = []
            if tools_enabled and final_decoded:
                parsed_content, emitted_tool_calls = parse_tool_calls(
                    final_decoded, tool_names(request.tools)
                )
                if emitted_tool_calls:
                    if parsed_content and len(parsed_content) > len(emitted_text):
                        tail_prose = parsed_content[len(emitted_text) :]
                        emitted_text += tail_prose
                        yield f"data: {json.dumps({'id': f'chatcmpl-{seq.request_id}', 'object': 'chat.completion.chunk', 'created': created_time, 'model': request.model, 'choices': [{'index': 0, 'delta': {'content': tail_prose}, 'finish_reason': None}]})}\n\n"
                    tool_deltas = [
                        {
                            "index": i,
                            "id": tc["id"],
                            "type": "function",
                            "function": tc["function"],
                        }
                        for i, tc in enumerate(emitted_tool_calls)
                    ]
                    tc_chunk = {
                        "id": f"chatcmpl-{seq.request_id}",
                        "object": "chat.completion.chunk",
                        "created": created_time,
                        "model": request.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"tool_calls": tool_deltas},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(tc_chunk)}\n\n"
                elif len(final_decoded) > len(emitted_text):
                    tail = final_decoded[len(emitted_text) :]
                    emitted_text += tail
                    yield f"data: {json.dumps({'id': f'chatcmpl-{seq.request_id}', 'object': 'chat.completion.chunk', 'created': created_time, 'model': request.model, 'choices': [{'index': 0, 'delta': {'content': tail}, 'finish_reason': None}]})}\n\n"

            if stop_matched:
                runner.cancel(seq)

            final_reason = (
                "tool_calls"
                if emitted_tool_calls
                else ("stop" if stop_matched else _finish_reason(seq))
            )
            stop_chunk = {
                "id": f"chatcmpl-{seq.request_id}",
                "object": "chat.completion.chunk",
                "created": created_time,
                "model": request.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": final_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": seq.num_prompt_tokens,
                    "completion_tokens": seq.num_output_tokens,
                    "total_tokens": seq.total_tokens,
                },
            }
            yield f"data: {json.dumps(stop_chunk)}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            # Reclaim sequence if client disconnects early or stop string matched.
            runner.cancel(seq)

    return StreamingResponse(stream_generator(), media_type="text/event-stream")


@app.post("/v1/completions")
async def completions(request: CompletionRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized")

    if isinstance(request.prompt, list):
        if len(request.prompt) != 1:
            raise HTTPException(
                status_code=400,
                detail="Batch prompt arrays with length != 1 are not supported on /v1/completions.",
            )
        raw_prompt = request.prompt[0]
    else:
        raw_prompt = request.prompt

    prompt_text = (
        f"<|fim_prefix|>{raw_prompt}<|fim_suffix|>{request.suffix}<|fim_middle|>"
        if request.suffix is not None
        else raw_prompt
    )
    runner, seq, stop_strings = _submit_prompt_request(
        prompt_text,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        stop=request.stop,
        seed=request.seed,
        extra_stop_tokens=("<|im_end|>", "<|endoftext|>", "<|fim_pad|>"),
    )

    if not request.stream:
        await _wait_for_completion(runner, seq)

        output_text = _decode_tokens(_visible_output_tokens(seq))
        output_text, stop_matched = _apply_stop_strings(output_text, stop_strings)
        finish_reason = "stop" if stop_matched else _finish_reason(seq)

        return {
            "id": f"cmpl-{seq.request_id}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "text": output_text,
                    "logprobs": None,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": seq.num_prompt_tokens,
                "completion_tokens": seq.num_output_tokens,
                "total_tokens": seq.total_tokens,
            },
        }

    async def stream_generator() -> AsyncGenerator[str, None]:
        created_time = int(time.time())
        emitted_text = ""
        stop_hold = max((len(s) for s in stop_strings), default=0) - 1
        stop_matched = False

        try:
            while True:
                async with runner.step_cond:
                    while True:
                        _check_seq_error(runner, seq, http=False)
                        if getattr(seq, "was_preempted", False) and emitted_text:
                            raise RuntimeError(
                                "Sequence was preempted mid-stream under KV memory pressure."
                            )
                        finished = seq.status.value == "FINISHED"
                        visible = _visible_output_tokens(seq)
                        delta = ""
                        if visible:
                            decoded = _decode_tokens(visible)
                            if not finished and decoded.endswith("\ufffd"):
                                decoded = decoded.rstrip("\ufffd")
                            decoded, stop_matched = _apply_stop_strings(decoded, stop_strings)
                            safe_end = _safe_stream_text_end(
                                decoded,
                                len(emitted_text),
                                stop_hold,
                                finished=finished,
                                stop_matched=stop_matched,
                                tools_enabled=False,
                            )
                            delta = decoded[len(emitted_text) : safe_end]
                        if delta or finished or stop_matched:
                            break
                        await runner.step_cond.wait()

                if delta:
                    emitted_text += delta
                    chunk = {
                        "id": f"cmpl-{seq.request_id}",
                        "object": "text_completion",
                        "created": created_time,
                        "model": request.model,
                        "choices": [
                            {
                                "index": 0,
                                "text": delta,
                                "logprobs": None,
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"

                if finished or stop_matched:
                    break

            if stop_matched:
                runner.cancel(seq)

            stop_chunk = {
                "id": f"cmpl-{seq.request_id}",
                "object": "text_completion",
                "created": created_time,
                "model": request.model,
                "choices": [
                    {
                        "index": 0,
                        "text": "",
                        "logprobs": None,
                        "finish_reason": "stop" if stop_matched else _finish_reason(seq),
                    }
                ],
                "usage": {
                    "prompt_tokens": seq.num_prompt_tokens,
                    "completion_tokens": seq.num_output_tokens,
                    "total_tokens": seq.total_tokens,
                },
            }
            yield f"data: {json.dumps(stop_chunk)}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            runner.cancel(seq)

    return StreamingResponse(stream_generator(), media_type="text/event-stream")
