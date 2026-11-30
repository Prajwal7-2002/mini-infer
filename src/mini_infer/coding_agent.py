"""Autonomous CLI coding agent loop using mini-infer InferenceEngine and WorkspaceToolRunner."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mini_infer.coding_tools import CODING_TOOLS, WorkspaceToolRunner
from mini_infer.repomap import build_repo_map
from mini_infer.tool_protocol import (
    format_qwen_agent_chat,
    parse_tool_calls,
    tool_names,
    unknown_tool_name,
)

# Tail of the up-front test output kept in the task prompt
_TEST_OUTPUT_CHARS = 1500


def _schema_as_args_hint(fn_name: str, args: dict[str, Any]) -> str | None:
    """Small models sometimes send the tool's JSON schema instead of argument values."""
    if args.get("type") != "object" or "properties" not in args:
        return None
    example = next(
        (
            t["function"]["parameters"].get("required", [])
            for t in CODING_TOOLS
            if t["function"]["name"] == fn_name
        ),
        [],
    )
    fields = ", ".join(f'"{k}": ...' for k in example) or '"path": ...'
    return (
        f"Error: you sent {fn_name}'s JSON schema as its arguments. Send the values instead, "
        f"for example {{{fields}}}."
    )


@dataclass
class AgentTurnResult:
    """Summary of one completed CodingAgent task execution."""

    steps: int
    tool_calls_made: int
    final_text: str
    hit_max_steps: bool


class CodingAgent:
    """Multi-step repository coding agent over mini-infer's local engine."""

    def __init__(
        self,
        engine: Any,
        tokenizer: Any,
        workspace: str | Path = ".",
        memory_engine: Any = None,
        max_steps: int = 8,
        max_tokens: int = 1024,
        repomap_tokens: int = 1200,
        auto_approve: bool = False,
        confirm_fn: Callable[[str, str], bool] | None = None,
        test_cmd: str | None = None,
    ):
        self.engine = engine
        self.tokenizer = tokenizer
        self.workspace = Path(workspace).resolve()
        self.memory_engine = memory_engine
        self.max_steps = max(1, max_steps)
        self.max_tokens = max_tokens
        self.test_cmd = test_cmd
        self.repo_map = build_repo_map(self.workspace, max_tokens=repomap_tokens)

        effective_confirm = (lambda _t, _p: True) if auto_approve else confirm_fn
        self.tool_runner = WorkspaceToolRunner(self.workspace, confirm_fn=effective_confirm)

        static_system = (
            "You are a concise, precise software engineering agent working inside this workspace. "
            "The workspace skeleton below omits function bodies (`...`). Always call `read_file` "
            "on a file BEFORE calling `edit_file`, because `search` must match exact file lines "
            "(never copy `...`). After editing, run tests with `run_command` to verify before replying.\n\n"
            f"Workspace skeleton:\n{self.repo_map}"
        )
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": static_system}]
        # (path, start_line, end_line) -> file content when it was last read
        self._reads_seen: dict[tuple[str, Any, Any], str] = {}

    def _repeat_read_hint(self, fn_name: str, args: dict[str, Any]) -> str | None:
        """Answer a repeated, unchanged `read_file` with a nudge to edit instead of re-reading.

        Measured on Qwen2.5-Coder-1.5B: after reading the file once it kept re-reading it
        until the step limit and never edited. Returns None when the call should run normally.
        """
        if fn_name != "read_file" or "path" not in args:
            return None
        try:
            target = self.tool_runner._resolve_path(str(args["path"]))
            content = target.read_text(encoding="utf-8") if target.is_file() else None
        except Exception:
            return None
        if content is None:
            return None
        key = (target.as_posix(), args.get("start_line"), args.get("end_line"))
        if self._reads_seen.get(key) == content:
            return (
                f"You already read {args['path']} above and it has not changed since. Do not "
                "read it again. Fix the code now with edit_file: pass path, start_line and "
                "end_line (line numbers from the read_file output above) and replace (the "
                "corrected lines)."
            )
        self._reads_seen[key] = content
        return None

    def _stop_token_ids(self) -> set[int]:
        stops: set[int] = set()
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            stops.add(self.tokenizer.eos_token_id)
        try:
            im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end, int) and im_end != getattr(self.tokenizer, "unk_token_id", None):
                stops.add(im_end)
        except Exception:
            pass
        return stops

    def _generate_once(
        self, prompt_text: str, stream_cb: Callable[[str], None] | None = None
    ) -> str:
        prompt_ids = self.tokenizer.encode(prompt_text)
        req_id = f"agent-{len(self.messages)}"
        stop_ids = self._stop_token_ids()
        self.engine.add_request(
            prompt_ids,
            max_tokens=self.max_tokens,
            temperature=0.0,
            stop_token_ids=stop_ids,
            request_id=req_id,
        )

        gen_tokens: list[int] = []
        emitted_len = 0
        while self.engine.scheduler.has_unfinished_sequences():
            outputs = self.engine.step()
            for seq, tok_id in outputs or ():
                if seq.request_id != req_id or tok_id in stop_ids:
                    continue
                gen_tokens.append(tok_id)
                if stream_cb is not None:
                    decoded = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
                    if not decoded.endswith("\ufffd") and len(decoded) > emitted_len:
                        stream_cb(decoded[emitted_len:])
                        emitted_len = len(decoded)

        return self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

    def run_task(
        self,
        task: str,
        stream_cb: Callable[[str], None] | None = None,
        tool_cb: Callable[[str, dict[str, Any], str], None] | None = None,
    ) -> AgentTurnResult:
        """Execute a coding task via bounded tool-call -> observation steps."""
        user_content = task
        if self.memory_engine is not None:
            mem_block = self.memory_engine.format_prompt_context(task, max_tokens=250)
            if mem_block:
                # Place dynamic memory after static system/repomap so prefix cache hits across steps.
                user_content = f"{mem_block}\n{task}"

        if self.test_cmd:
            # Show the failing test output up front so the model starts from the real error
            # instead of guessing which file and line are wrong.
            test_out = self.tool_runner.execute("run_command", {"command": self.test_cmd})
            user_content += (
                f"\n\nOutput of `{self.test_cmd}` before any change:\n"
                f"{test_out[-_TEST_OUTPUT_CHARS:]}"
            )

        self.messages.append({"role": "user", "content": user_content})
        tool_calls_made = 0
        last_text = ""

        for step_num in range(1, self.max_steps + 1):
            prompt = format_qwen_agent_chat(self.messages, tools=CODING_TOOLS)
            raw_output = self._generate_once(prompt, stream_cb=stream_cb)
            names = tool_names(CODING_TOOLS)
            text_content, tool_calls = parse_tool_calls(raw_output, names)
            last_text = text_content or raw_output

            bad_name = None if tool_calls else unknown_tool_name(raw_output, names)
            if bad_name and step_num < self.max_steps:
                # Called something that is not a tool (often a function from the workspace):
                # say which tools exist and let it try again instead of ending the task.
                self.messages.append({"role": "assistant", "content": raw_output})
                self.messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"'{bad_name}' is not a tool. Available tools: "
                            f"{', '.join(sorted(names))}. Call one of them; to inspect code "
                            "first, use read_file."
                        ),
                    }
                )
                continue

            if not tool_calls:
                self.messages.append({"role": "assistant", "content": last_text})
                return AgentTurnResult(
                    steps=step_num,
                    tool_calls_made=tool_calls_made,
                    final_text=last_text,
                    hit_max_steps=False,
                )

            self.messages.append(
                {
                    "role": "assistant",
                    "content": text_content,
                    "tool_calls": tool_calls,
                }
            )
            for tc in tool_calls:
                tool_calls_made += 1
                fn_name = tc["function"]["name"]
                raw_args = tc["function"]["arguments"]
                try:
                    parsed_args = json.loads(raw_args) if raw_args else {}
                    if not isinstance(parsed_args, dict):
                        raise ValueError("Tool arguments must decode to a JSON object.")
                    observation = _schema_as_args_hint(fn_name, parsed_args)
                    if observation is None:
                        observation = self._repeat_read_hint(fn_name, parsed_args)
                    if observation is None:
                        observation = self.tool_runner.execute(fn_name, parsed_args)
                except Exception as exc:
                    parsed_args = {}
                    observation = f"Error parsing arguments for '{fn_name}': {exc}"

                if tool_cb is not None:
                    tool_cb(fn_name, parsed_args, observation)

                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": observation,
                    }
                )

        return AgentTurnResult(
            steps=self.max_steps,
            tool_calls_made=tool_calls_made,
            final_text=last_text,
            hit_max_steps=True,
        )
