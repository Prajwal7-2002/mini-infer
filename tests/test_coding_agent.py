"""Tests for the mini-infer autonomous CodingAgent loop and `mini-infer code` CLI."""

from pathlib import Path

from typer.testing import CliRunner

from mini_infer.cli import app
from mini_infer.coding_agent import CodingAgent
from mini_infer.scheduler.continuous import SequenceStatus


class _ScriptedTok:
    eos_token_id = 999
    unk_token_id = 998

    def __init__(self, turns: list[str]):
        self.turns = turns
        self.prompts_seen: list[str] = []
        self._active_turn = ""

    def encode(self, text: str) -> list[int]:
        self.prompts_seen.append(text)
        return [1, 2, 3]

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.unk_token_id

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        # Scripted engine returns synthetic token IDs 0..N mapping into active turn string
        return "".join(self._active_turn[i] for i in token_ids if 0 <= i < len(self._active_turn))


class _ScriptedSeq:
    def __init__(self, request_id: str):
        self.request_id = request_id
        self.status = SequenceStatus.RUNNING
        self.output_token_ids: list[int] = []


class _ScriptedScheduler:
    def __init__(self, engine):
        self._engine = engine

    def has_unfinished_sequences(self) -> bool:
        return self._engine.active_seq is not None and (
            self._engine.active_seq.status != SequenceStatus.FINISHED
        )


class _ScriptedEngine:
    def __init__(self, tok: _ScriptedTok):
        self.tok = tok
        self.scheduler = _ScriptedScheduler(self)
        self.active_seq: _ScriptedSeq | None = None
        self.turn_idx = 0

    def add_request(
        self, prompt_token_ids, max_tokens=1024, stop_token_ids=None, request_id=None, **kwargs
    ):
        self.tok._active_turn = self.tok.turns[self.turn_idx]
        self.turn_idx += 1
        self.active_seq = _ScriptedSeq(request_id or f"step-{self.turn_idx}")
        self._pos = 0
        return self.active_seq

    def step(self):
        assert self.active_seq is not None
        if self._pos < len(self.tok._active_turn):
            tok_id = self._pos
            self._pos += 1
            self.active_seq.output_token_ids.append(tok_id)
            if self._pos >= len(self.tok._active_turn):
                self.active_seq.status = SequenceStatus.FINISHED
            return [(self.active_seq, tok_id)]
        self.active_seq.status = SequenceStatus.FINISHED
        return []


def test_agent_executes_tool_call_and_finishes(tmp_path: Path):
    target = tmp_path / "calc.py"
    target.write_text("def mul(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")

    turns = [
        '<tool_call>\n{"name": "edit_file", "arguments": {"path": "calc.py", "search": "return a + b", "replace": "return a * b"}}\n</tool_call>',
        "Fixed `mul` in calc.py to multiply instead of add.",
    ]
    tok = _ScriptedTok(turns)
    eng = _ScriptedEngine(tok)
    agent = CodingAgent(engine=eng, tokenizer=tok, workspace=tmp_path, auto_approve=True)

    result = agent.run_task("Fix mul in calc.py")
    assert result.steps == 2
    assert result.tool_calls_made == 1
    assert result.hit_max_steps is False
    assert "multiply" in result.final_text
    assert "return a * b" in target.read_text(encoding="utf-8")


def test_agent_respects_max_steps_bound(tmp_path: Path):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    loop_call = '<tool_call>\n{"name": "list_files", "arguments": {}}\n</tool_call>'
    tok = _ScriptedTok([loop_call, loop_call, loop_call])
    eng = _ScriptedEngine(tok)
    agent = CodingAgent(
        engine=eng, tokenizer=tok, workspace=tmp_path, max_steps=3, auto_approve=True
    )

    result = agent.run_task("Keep listing files")
    assert result.steps == 3
    assert result.tool_calls_made == 3
    assert result.hit_max_steps is True


def test_agent_system_prompt_keeps_static_prefix_first(tmp_path: Path):
    (tmp_path / "mod.py").write_text("def ping() -> str:\n    return 'pong'\n", encoding="utf-8")

    class _FakeMem:
        def format_prompt_context(self, query: str, max_tokens: int = 250) -> str:
            return "[MEMORY]\n- always use pytest"

    tok = _ScriptedTok(["Done."])
    eng = _ScriptedEngine(tok)
    agent = CodingAgent(
        engine=eng,
        tokenizer=tok,
        workspace=tmp_path,
        memory_engine=_FakeMem(),
        auto_approve=True,
    )
    agent.run_task("Check mod.py")

    prompt = tok.prompts_seen[0]
    sys_end = prompt.index("<|im_end|>")
    # Dynamic memory must live AFTER the static system+repomap+tools block for prefix caching.
    assert "[MEMORY]" not in prompt[:sys_end]
    assert "[MEMORY]" in prompt[sys_end:]


def test_cli_code_command_registered():
    import re

    import typer

    runner = CliRunner()
    res = runner.invoke(app, ["code", "--help"])
    assert res.exit_code == 0
    plain = re.sub(r"\x1b\[[0-9;]*m", "", res.stdout)
    code_cmd = typer.main.get_command(app).commands["code"]
    registered_flags = {opt for p in code_cmd.params for opt in (p.opts + p.secondary_opts)}
    for flag in ("--model", "--path", "--max-steps", "--kv-cache-dtype", "--yes"):
        assert flag in registered_flags
        assert flag in plain


def test_agent_corrects_a_call_to_an_unknown_tool(tmp_path: Path):
    # Qwen2.5-Coder-1.5B called the workspace test function as if it were a tool
    target = tmp_path / "calc.py"
    target.write_text("def mul(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    turns = [
        '```json\n{"name": "test_mul", "arguments": {"a": 2, "b": 3}}\n```',
        '<tool_call>\n{"name": "edit_file", "arguments": {"path": "calc.py", '
        '"search": "return a + b", "replace": "return a * b"}}\n</tool_call>',
        "Fixed mul.",
    ]
    tok = _ScriptedTok(turns)
    agent = CodingAgent(
        engine=_ScriptedEngine(tok), tokenizer=tok, workspace=tmp_path, auto_approve=True
    )
    result = agent.run_task("Fix mul in calc.py")
    assert result.tool_calls_made == 1 and result.steps == 3
    assert "return a * b" in target.read_text(encoding="utf-8")
    feedback = [m["content"] for m in agent.messages if m["role"] == "user"][-1]
    assert "'test_mul' is not a tool" in feedback and "read_file" in feedback


def test_agent_answers_a_repeated_unchanged_read_with_an_edit_hint(tmp_path: Path):
    # Qwen2.5-Coder-1.5B re-read the same file until the step limit and never edited
    target = tmp_path / "calc.py"
    target.write_text("def mul(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    read = '<tool_call>\n{"name": "read_file", "arguments": {"path": "calc.py"}}\n</tool_call>'
    edit = (
        '<tool_call>\n{"name": "edit_file", "arguments": {"path": "calc.py", '
        '"start_line": 2, "end_line": 2, "replace": "    return a * b"}}\n</tool_call>'
    )
    tok = _ScriptedTok([read, read, edit, read, "Fixed mul."])
    agent = CodingAgent(
        engine=_ScriptedEngine(tok), tokenizer=tok, workspace=tmp_path, auto_approve=True
    )
    result = agent.run_task("Fix mul in calc.py")
    tool_obs = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert "1: def mul" in tool_obs[0]
    assert "already read calc.py" in tool_obs[1] and "edit_file" in tool_obs[1]
    assert "return a * b" in target.read_text(encoding="utf-8")
    # after the edit the file changed, so reading it again runs normally
    assert "2:     return a * b" in tool_obs[3]
    assert result.tool_calls_made == 4 and not result.hit_max_steps


def test_agent_puts_test_output_in_the_task_prompt(tmp_path: Path):
    (tmp_path / "calc.py").write_text("def mul(a, b):\n    return a + b\n", encoding="utf-8")
    tok = _ScriptedTok(["Done."])
    agent = CodingAgent(
        engine=_ScriptedEngine(tok),
        tokenizer=tok,
        workspace=tmp_path,
        auto_approve=True,
        test_cmd="echo FAILED test_calc.py::test_mul",
    )
    agent.run_task("Fix mul in calc.py")
    task_msg = next(m["content"] for m in agent.messages if m["role"] == "user")
    assert task_msg.startswith("Fix mul in calc.py")
    assert "before any change" in task_msg and "FAILED test_calc.py::test_mul" in task_msg
    # without test_cmd nothing runs
    tok2 = _ScriptedTok(["Done."])
    agent2 = CodingAgent(
        engine=_ScriptedEngine(tok2), tokenizer=tok2, workspace=tmp_path, auto_approve=True
    )
    agent2.run_task("Fix mul in calc.py")
    assert agent2.messages[1]["content"] == "Fix mul in calc.py"


def test_agent_explains_a_schema_sent_as_arguments(tmp_path: Path):
    # Qwen2.5-Coder-1.5B sent read_file's JSON schema as its arguments
    (tmp_path / "counter.py").write_text("class Counter:\n    pass\n", encoding="utf-8")
    schema_call = (
        '<tool_call>\n{"name": "read_file", "arguments": {"type": "object", '
        '"properties": {"path": {"type": "string"}}, "required": ["path"]}}\n</tool_call>'
    )
    tok = _ScriptedTok([schema_call, "Done."])
    agent = CodingAgent(
        engine=_ScriptedEngine(tok), tokenizer=tok, workspace=tmp_path, auto_approve=True
    )
    agent.run_task("Add reset to Counter")
    obs = next(m["content"] for m in agent.messages if m["role"] == "tool")
    assert "JSON schema" in obs and '"path": ...' in obs
