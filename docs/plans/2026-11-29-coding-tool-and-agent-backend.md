# Coding Tool & OpenAI Agent Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `mini-infer` genuinely function as both an OpenAI-compatible coding-agent backend (tool calling, agent message schemas, `/v1/completions` FIM) and an autonomous CLI coding tool (`mini-infer code`) with multi-language repomap and live RTX 3050 verification.

**Architecture:** Extract OpenAI tool/message serialization and Hermes `<tool_call>` parsing into `mini_infer.tool_protocol`, upgrade `server.py` (`/v1/chat/completions` + `/v1/completions`), extend `repomap.py` with lightweight signatures for TS/JS/Rust/Go/C++, build a workspace-confined tool executor (`mini_infer.coding_tools`) and multi-step CLI agent (`mini_infer.coding_agent` + `cli.py code`), and validate end-to-end on `Qwen/Qwen2.5-Coder-1.5B-Instruct` / `3B` (RTX 3050 6 GB) via `scripts/eval_coding_agent.py`.

**Tech Stack:** Python 3.12, PyTorch 2.6, FastAPI, Pydantic v2, Typer, Rich, OpenAI Python SDK (client compat check), Pytest, Ruff.

**Spec / Decisions Locked:**
- Scope: Both OpenAI agent backend (`serve`) and built-in CLI coding agent (`code`).
- Hardware / Model Validation Bar: Validate live on RTX 3050 6 GB using `Qwen/Qwen2.5-Coder-1.5B-Instruct` and `Qwen/Qwen2.5-Coder-3B-Instruct` (bf16 fits 6 GB).
- Codebase Indexing & Safety: Multi-language repomap (Python AST + lightweight TS/JS/Rust/Go/C++) and diff-preview confirmation before writes/shell execution (`--yes` override).

## Global Constraints

- **Pure PyTorch**: Zero C++/CMake compilation steps required.
- **Backward Compatibility**: All 84 existing tests in `tests/` must continue to pass without weakening assertions.
- **Fail Loudly Instead of Silent Ignore**: Unsupported `response_format` types or `tool_choice` targets return HTTP `400`, never silent `200` no-ops.
- **Workspace Confinement**: `coding_tools` must reject reads, writes, edits, or searches escaping the project root (`PermissionError` / structured tool error).
- **Honest Documentation**: Every claim and number in `README.md` and `docs/` must come directly from measured local runs on verified code.

## Review Focus

1. **Null & multi-part message content (`content: None` / `list[dict]`)**: Standard OpenAI agent payloads send assistant messages with `content: None` + `tool_calls`, or user messages with `[{"type": "text", "text": "..."}]`. Must parse with HTTP `200`, never `422`.
2. **Malformed `<tool_call>` output from small models (1.5B/3B)**: Invalid JSON inside `<tool_call>...</tool_call>` or unclosed tags in streaming/non-streaming mode must fall back cleanly to assistant text without crashing the SSE stream.
3. **Stream/OOM resilience under shared `_EngineRunner`**: Single-request `MemoryError` or mid-stream preemption must fail/finish only that sequence (`seq.error`) instead of poisoning `_EngineRunner` for all concurrent requests or re-emitting duplicate tokens from token 0.
4. **Path traversal & non-unique edits**: `edit_file("../secret.txt", ...)` or non-unique search blocks must fail safely before touching disk.
5. **Non-Python & binary files in `repomap`**: `build_repo_map` must ignore binary/unreadable files, label fenced blocks by actual file language, and strictly respect `max_tokens`.

---

### Task 1: OpenAI Agent Schemas & Hermes Tool-Call Protocol

**Files:**
- Create: `src/mini_infer/tool_protocol.py`
- Modify: `src/mini_infer/server.py`
- Test: `tests/test_tool_protocol.py`
- Test: `tests/test_server_endpoints.py`

**Interfaces:**
- Produces in `src/mini_infer/tool_protocol.py`:
  - `normalize_message_content(content: str | list[dict[str, Any]] | None) -> str`
  - `format_qwen_agent_chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, tool_choice: str | dict[str, Any] | None = None) -> str`
  - `parse_tool_calls(text: str) -> tuple[str | None, list[dict[str, Any]]]`
  - `validate_agent_request_options(tools: list[dict[str, Any]] | None, tool_choice: str | dict[str, Any] | None, response_format: dict[str, Any] | None) -> None` (raises `ValueError` on unsupported `response_format` or non-existent `tool_choice` function)

- [ ] **Step 1: Write failing tests for message normalization, Qwen Hermes formatting, and tool-call parsing**

Create `tests/test_tool_protocol.py` asserting:
- `normalize_message_content(None) == ""` and `normalize_message_content([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "ab"`.
- `format_qwen_agent_chat` includes `<tools>...</tools>` JSON schemas when `tools` is passed, serializes assistant `tool_calls` as `<tool_call>{"name": ..., "arguments": ...}</tool_call>`, and serializes `role="tool"` as `<|im_start|>user\n<tool_response>...</tool_response><|im_end|>`.
- `parse_tool_calls('<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>')` returns `(None, [{"id": ..., "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}])`.
- `parse_tool_calls('<tool_call>{bad json</tool_call>')` falls back to `(raw_text, [])` without raising.

Create server tests in `tests/test_server_endpoints.py` asserting:
- `POST /v1/chat/completions` accepts `tools`, `content: None` + `tool_calls`, multi-part content arrays, returns `finish_reason == "tool_calls"` + `choices[0].message.tool_calls` (non-streaming) and `delta.tool_calls` (SSE streaming), and returns HTTP `400` for unsupported `response_format={"type": "json_schema"}`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_tool_protocol.py tests/test_server_endpoints.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'mini_infer.tool_protocol'`).

- [ ] **Step 3: Implement `src/mini_infer/tool_protocol.py` and integrate into `src/mini_infer/server.py`**

Implement `tool_protocol.py` with Qwen2.5 Hermes prompt/response rules and update `ChatMessage` + `ChatCompletionRequest` in `server.py`:
- `ChatMessage`: `role: str`, `content: str | list[dict[str, Any]] | None = None`, `tool_calls: list[dict[str, Any]] | None = None`, `tool_call_id: str | None = None`, `name: str | None = None`.
- `ChatCompletionRequest`: add `tools`, `tool_choice`, `response_format`, and raise default `max_tokens: int = 1024`.
- Stream buffer holds potential partial `<tool_call>` prefixes when `tools` are supplied so broken tags aren't leaked into `delta.content`, emitting structured `delta.tool_calls` chunks and `finish_reason="tool_calls"`.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/test_tool_protocol.py tests/test_server_endpoints.py -v`
Expected: PASS.

- [ ] **Step 5: Commit Task 1**

```bash
git add src/mini_infer/tool_protocol.py src/mini_infer/server.py tests/test_tool_protocol.py tests/test_server_endpoints.py
git commit -m "feat(server): support OpenAI tool schemas, agent messages, and Hermes tool_calls"
```

---

### Task 2: `/v1/completions` (FIM Autocomplete) & Request-Scoped Error/Preemption Handling

**Files:**
- Modify: `src/mini_infer/server.py`
- Modify: `src/mini_infer/scheduler/continuous.py`
- Modify: `src/mini_infer/engine.py`
- Test: `tests/test_server_endpoints.py`
- Test: `tests/test_scheduler.py`

**Interfaces:**
- Produces in `src/mini_infer/scheduler/continuous.py`:
  - `Sequence.error: str | None = None`
  - `Sequence.was_preempted: bool = False`
- Produces in `src/mini_infer/server.py`:
  - `CompletionRequest(BaseModel)` with `model`, `prompt: str | list[str]`, `suffix: str | None = None`, `max_tokens: int = 256`, `temperature: float = 0.0`, `top_p: float = 1.0`, `stream: bool = False`, `stop: str | list[str] | None = None`, `seed: int | None = None`
  - `POST /v1/completions` formatting Qwen FIM tokens (`<|fim_prefix|>{prompt}<|fim_suffix|>{suffix}<|fim_middle|>`) when `suffix` is given.

- [ ] **Step 1: Write failing tests for `/v1/completions`, FIM `suffix`, and request-scoped `seq.error`**

Add tests in `tests/test_server_endpoints.py` and `tests/test_scheduler.py`:
- `test_completions_and_fim_suffix`: asserts `POST /v1/completions` (non-streaming and `stream=True`) returns OpenAI `"text_completion"` / `"choices[0].text"` and constructs `<|fim_prefix|>...<|fim_suffix|>...<|fim_middle|>` when `suffix` is supplied.
- `test_single_request_memory_error_does_not_poison_runner`: asserts a request raising `MemoryError` returns HTTP `500`/`507` for that request while a subsequent valid request on the same `_EngineRunner` succeeds with `200`.
- `test_preemption_after_output_sets_was_preempted`: asserts `scheduler.preempt(seq)` marks `seq.was_preempted = True` if `seq.output_token_ids` was non-empty so SSE streams terminate with error/finish rather than re-emitting duplicate tokens from token 0.

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_server_endpoints.py tests/test_scheduler.py -v`
Expected: FAIL (`404 Not Found` on `/v1/completions`, missing attributes).

- [ ] **Step 3: Implement `/v1/completions`, Qwen FIM prompt builder, and scoped error/preemption guards**

Update `continuous.py` (`Sequence.error`, `Sequence.was_preempted`), `engine.py` (catch `MemoryError` or fail only overflowing sequence when safe, keeping `_EngineRunner` alive), and add `@app.post("/v1/completions")` in `server.py` sharing a helper with `/v1/chat/completions` for stop-string / SSE streaming logic.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/test_server_endpoints.py tests/test_scheduler.py -v`
Expected: PASS.

- [ ] **Step 5: Commit Task 2**

```bash
git add src/mini_infer/server.py src/mini_infer/scheduler/continuous.py src/mini_infer/engine.py tests/test_server_endpoints.py tests/test_scheduler.py
git commit -m "feat(server): add /v1/completions FIM endpoint and isolate sequence OOM/preemption errors"
```

---

### Task 3: Multi-Language Repository Map (`repomap.py`)

**Files:**
- Modify: `src/mini_infer/repomap.py`
- Modify: `src/mini_infer/cli.py` (add optional `--ext` override to `repomap`, default multi-language)
- Test: `tests/test_repomap.py`

**Interfaces:**
- Produces in `src/mini_infer/repomap.py`:
  - `DEFAULT_CODE_EXTENSIONS: tuple[str, ...]` (`".py"`, `".ts"`, `".tsx"`, `".js"`, `".jsx"`, `".rs"`, `".go"`, `".c"`, `".cpp"`, `".h"`, `".hpp"`)
  - `extract_file_skeleton(file_path: Path | str, include_docstrings: bool = True, include_private: bool = False) -> str` (retains Python `ast` path for `.py`, dispatches by suffix table for other supported extensions)
  - `build_repo_map(root_dir: str | Path = ".", max_tokens: int = 1500, file_extensions: tuple[str, ...] = DEFAULT_CODE_EXTENSIONS, include_docstrings: bool = True, include_private: bool = False) -> str`

- [ ] **Step 1: Write failing tests for TS/JS, Rust, Go signatures, binary skipping, and language-tagged code fences**

Extend `tests/test_repomap.py`:
- `test_extract_multilang_skeletons`: creates `.ts`, `.rs`, `.go`, `.cpp` temp files and asserts exported/public classes, structs, traits, and function signatures are extracted while function bodies are omitted.
- `test_build_repo_map_fences_and_binary_skip`: verifies output uses ```` ```ts ````, ```` ```rust ````, ```` ```go ```` fences, skips NUL-byte binary files, and still respects `estimate_tokens(out) <= max_tokens`.

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_repomap.py -v`
Expected: FAIL (`.ts`/`.rs`/`.go` ignored when default extensions are `.py`-only).

- [ ] **Step 3: Implement language signature extractor table & fence mapping in `src/mini_infer/repomap.py`**

Keep `_extract_python_skeleton` unchanged for `.py`, add a data-driven regex signature table for `.ts`/`.tsx`/`.js`/`.jsx`, `.rs`, `.go`, `.c`/`.cpp`/`.h`/`.hpp`, detect NUL bytes to skip binary files, and tag each file's Markdown fence using a suffix-to-language map.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/test_repomap.py -v`
Expected: PASS (both existing Python AST tests and new multi-language tests).

- [ ] **Step 5: Commit Task 3**

```bash
git add src/mini_infer/repomap.py src/mini_infer/cli.py tests/test_repomap.py
git commit -m "feat(repomap): add multi-language skeleton extraction for TS/JS, Rust, Go, and C/C++"
```

---

### Task 4: Workspace-Confined Coding Tools (`mini_infer.coding_tools`)

**Files:**
- Create: `src/mini_infer/coding_tools.py`
- Test: `tests/test_coding_tools.py`

**Interfaces:**
- Produces in `src/mini_infer/coding_tools.py`:
  - `CODING_TOOLS: list[dict[str, Any]]` (OpenAI function-calling schemas for `list_files`, `read_file`, `search_files`, `edit_file`, `write_file`, `run_command`)
  - `WorkspaceToolRunner(root_dir: str | Path, confirm_fn: Callable[[str, str], bool] | None = None, command_timeout: int = 30)`
  - `WorkspaceToolRunner.execute(name: str, arguments: dict[str, Any]) -> str`

- [ ] **Step 1: Write failing tests for all 6 tools, path confinement, unique search-replace, and confirmation gating**

Create `tests/test_coding_tools.py` asserting:
- `list_files` / `read_file` / `search_files` list, line-slice, and regex-search inside `tmp_path` while ignoring `.git`/`.venv`.
- `read_file({"path": "../outside.txt"})` and `write_file({"path": "/tmp/escape.py", "content": "x"})` raise or return `Error: ... outside workspace`.
- `edit_file` fails cleanly when `search` appears `0` times or `>1` times, and applies exact unique replacement when `confirm_fn` returns `True` (and leaves file untouched when `confirm_fn` returns `False`).
- `run_command` executes inside `root_dir` when confirmed, returns exit code + stdout/stderr, and aborts without execution when declined.

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_coding_tools.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'mini_infer.coding_tools'`).

- [ ] **Step 3: Implement `src/mini_infer/coding_tools.py`**

Use a single `_resolve_path(rel_path: str) -> Path` guard checking `.resolve().is_relative_to(self.root)` on every file tool, `difflib.unified_diff` previews passed to `confirm_fn(action_title, preview)`, and `subprocess.run(..., cwd=self.root, capture_output=True, text=True, timeout=self.command_timeout)` with truncated output for `run_command`.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/test_coding_tools.py -v`
Expected: PASS.

- [ ] **Step 5: Commit Task 4**

```bash
git add src/mini_infer/coding_tools.py tests/test_coding_tools.py
git commit -m "feat(coding): add workspace-confined tool schemas, diff preview, and execution runner"
```

---

### Task 5: Built-in CLI Coding Agent (`mini_infer.coding_agent` & `mini-infer code`)

**Files:**
- Create: `src/mini_infer/coding_agent.py`
- Modify: `src/mini_infer/cli.py` (register `code` command)
- Test: `tests/test_coding_agent.py`

**Interfaces:**
- Consumes: `tool_protocol.format_qwen_agent_chat`, `tool_protocol.parse_tool_calls`, `coding_tools.CODING_TOOLS`, `coding_tools.WorkspaceToolRunner`, `repomap.build_repo_map`, `memory.MemoryEngine`.
- Produces in `src/mini_infer/coding_agent.py`:
  - `AgentTurnResult` dataclass (`steps: int`, `tool_calls_made: int`, `final_text: str`, `hit_max_steps: bool`)
  - `CodingAgent(engine, tokenizer, workspace: Path, memory_engine=None, max_steps: int = 8, max_tokens: int = 1024, auto_approve: bool = False, confirm_fn=None)`
  - `CodingAgent.run_task(task: str, stream_cb: Callable[[str], None] | None = None) -> AgentTurnResult`

- [ ] **Step 1: Write failing tests for multi-step agent loop, prefix-friendly message layout, and `cli.py code --help`**

Create `tests/test_coding_agent.py` using a scripted fake engine + tokenizer:
- `test_agent_executes_tool_call_and_finishes`: Turn 1 emits `<tool_call>` calling `edit_file` on a temp workspace file, executes it via `WorkspaceToolRunner`, appends `role="tool"` observation, Turn 2 emits plain explanation without tool calls -> verifies file was edited on disk and `AgentTurnResult(steps=2, tool_calls_made=1, hit_max_steps=False)`.
- `test_agent_respects_max_steps_bound`: scripted model always emits `<tool_call>` -> agent stops at `max_steps=3` with `hit_max_steps=True`.
- `test_agent_system_prompt_keeps_static_prefix_first`: asserts static instructions + `repo_map` stay in `messages[0]["content"]` ahead of per-turn dynamic memory context so prefix cache blocks remain aligned.
- `test_cli_code_command_registered`: Typer `CliRunner().invoke(app, ["code", "--help"])` exits `0` with `--yes`, `--max-steps`, `--model`, `--kv-cache-dtype`.

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_coding_agent.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'mini_infer.coding_agent'`).

- [ ] **Step 3: Implement `src/mini_infer/coding_agent.py` and add `@app.command() def code(...)` to `src/mini_infer/cli.py`**

Keep `CodingAgent` single-purpose: drives `InferenceEngine` generation steps, delegates tool parsing to `tool_protocol.parse_tool_calls`, executes via `WorkspaceToolRunner`, tracks messages cleanly, and renders Rich diff previews for CLI confirmation when `not auto_approve`.

- [ ] **Step 4: Run full unit suite and lint checks**

Run: `uv run pytest -q && uv run ruff check src tests`
Expected: All existing 84 + new unit tests pass, `ruff check` passes.

- [ ] **Step 5: Commit Task 5**

```bash
git add src/mini_infer/coding_agent.py src/mini_infer/cli.py tests/test_coding_agent.py
git commit -m "feat(cli): add autonomous mini-infer code agent command with diff confirmation"
```

---

### Task 6: Live RTX 3050 Coding-Tool & OpenAI Agent Eval Harness

**Files:**
- Create: `scripts/eval_coding_agent.py`
- Output Artifact (local report): `benchmarks/coding_agent_eval.json` (gitignored or committed summary in `docs/benchmarks.md`)

**Interfaces:**
- Measures 3 live verification gates against `Qwen/Qwen2.5-Coder-1.5B-Instruct` (and `3B` if VRAM/time allows with `--model`):
  1. **OpenAI SDK Tool-Calling Protocol Check** against live `mini-infer serve` (`tools=[...]` -> parses `message.tool_calls` -> executes function -> returns `role="tool"` + `content: None` -> gets final answer).
  2. **FIM Autocomplete Check** against live `POST /v1/completions` (`prompt` + `suffix` -> valid Python body completion).
  3. **End-to-End Repo Edit Check (`CodingAgent`)**: 3 self-contained Python/TS fixture tasks in isolated temp dirs (`add/fix function`, `fix failing pytest`, `create module + test`) verified automatically by `pytest` inside each temp workspace, recording schema-valid tool-call rate, test pass rate (`passed/total`), avg TTFT, decode tok/s, and peak VRAM MB.

- [ ] **Step 1: Write `scripts/eval_coding_agent.py`**

Implement CLI arguments `--model` (default `Qwen/Qwen2.5-Coder-1.5B-Instruct`), `--kv-cache-dtype` (default `int8`), `--output` (`benchmarks/coding_agent_eval.json`), clean GPU telemetry via NVML/PyTorch `max_memory_allocated()`, and automated `pytest` assertions on each temp workspace.

- [ ] **Step 2: Run live evaluation on RTX 3050**

Run: `uv run python scripts/eval_coding_agent.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --kv-cache-dtype int8`
and (if 3B downloads cleanly within 6 GB bf16/int8 KV):
`uv run python scripts/eval_coding_agent.py --model Qwen/Qwen2.5-Coder-3B-Instruct --kv-cache-dtype int4`
Record observed pass/fail rates, malformed tool calls, TTFT, tok/s, and peak VRAM honestly — including failures if `1.5B` struggles on any task.

- [ ] **Step 3: Commit eval script**

```bash
git add scripts/eval_coding_agent.py
git commit -m "bench(coding): add live OpenAI tool-call, FIM, and repo-edit coding agent eval"
```

---

### Task 7: Reconcile Documentation with Verified Behavior & Measured Results

**Files:**
- Modify: `README.md`
- Modify: `docs/guides/coding-projects.md`
- Modify: `docs/guides/ide-setup.md`
- Modify: `docs/benchmarks.md`

- [ ] **Step 1: Update README and guides**

Update `README.md`, `docs/guides/coding-projects.md`, `docs/guides/ide-setup.md`, and `docs/benchmarks.md`:
- Document `mini-infer code`, `/v1/completions` FIM, OpenAI `tools`/`tool_calls` support, and multi-language `repomap`.
- Replace stale `70×` / `31.4×` / `<15 ms` prefix-cache numbers in `coding-projects.md` and `benchmarks.md` with the corrected warmed-up numbers (`2.2×` at ~935 tok, `7.0×` at ~3,040 tok).
- Add the exact measured results from Task 6 (`eval_coding_agent.py` on RTX 3050, hardware, model size, sample size, and candid failure cases/speed trade-offs vs `llama.cpp`).

- [ ] **Step 2: Run full quality & docs gates**

Run: `uv run pytest -q && uv run ruff check src tests scripts && uv run ruff format --check src tests scripts && uv run mkdocs build --strict`
Expected: `0` errors across all four gates.

- [ ] **Step 3: Commit Task 7**

```bash
git add README.md docs/guides/coding-projects.md docs/guides/ide-setup.md docs/benchmarks.md
git commit -m "docs: document mini-infer code agent, FIM/tools endpoints, and measured coding evals"
```
