"""OpenAI agent message normalization, Qwen2.5 Hermes tool formatting, and tool-call parsing."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

HERMES_SYSTEM_HEADER = (
    "\n\n# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n{tool_defs}\n</tools>\n\n"
    "For each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags:\n"
    '<tool_call>\n{{"name": <function-name>, "arguments": <args-json-object>}}\n</tool_call>'
)


def normalize_message_content(content: str | list[dict[str, Any]] | None) -> str:
    """Convert OpenAI string, null, or multi-part content arrays to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict):
            item_type = item.get("type")
            if item_type in (None, "text", "input_text") and isinstance(item.get("text"), str):
                parts.append(item["text"])
    return "".join(parts)


def validate_agent_request_options(
    tools: list[dict[str, Any]] | None,
    tool_choice: str | dict[str, Any] | None,
    response_format: dict[str, Any] | None,
) -> None:
    """Fail loudly on unsupported response_format or invalid tool_choice values."""
    if response_format is not None:
        fmt_type = response_format.get("type") if isinstance(response_format, dict) else None
        if fmt_type not in ("text", "json_object"):
            raise ValueError(
                f"Unsupported response_format={response_format!r}. "
                "Supported types are 'text' and 'json_object'."
            )

    if tool_choice is None:
        return

    tool_names = {
        t.get("function", {}).get("name")
        for t in (tools or [])
        if isinstance(t, dict) and isinstance(t.get("function"), dict)
    }

    if isinstance(tool_choice, str):
        if tool_choice not in ("auto", "none", "required"):
            raise ValueError(f"Unsupported tool_choice={tool_choice!r}.")
        if tool_choice == "required" and not tools:
            raise ValueError("tool_choice='required' requires non-empty tools.")
    elif isinstance(tool_choice, dict):
        fn_name = (
            tool_choice.get("function", {}).get("name")
            if tool_choice.get("type") == "function"
            and isinstance(tool_choice.get("function"), dict)
            else None
        )
        if not fn_name or not tools:
            raise ValueError(f"Invalid tool_choice={tool_choice!r} without matching tools.")
        if fn_name not in tool_names:
            raise ValueError(f"tool_choice requested unknown function '{fn_name}'.")
    else:
        raise ValueError(f"Unsupported tool_choice type: {type(tool_choice).__name__}.")


def _format_assistant_tool_calls(tool_calls: list[dict[str, Any]]) -> str:
    """Render OpenAI assistant tool_calls list back into Qwen Hermes XML tags."""
    blocks: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function", {}) if isinstance(tc, dict) else {}
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args_obj: Any = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args_obj = raw_args
        else:
            args_obj = raw_args
        payload = json.dumps({"name": name, "arguments": args_obj}, ensure_ascii=False)
        blocks.append(f"<tool_call>\n{payload}\n</tool_call>")
    return "\n".join(blocks)


def format_qwen_agent_chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    response_format: dict[str, Any] | None = None,
) -> str:
    """Format standard and tool-enabled OpenAI messages using Qwen2.5 Hermes ChatML."""
    has_tools = bool(tools) and tool_choice != "none"
    json_mode = isinstance(response_format, dict) and response_format.get("type") == "json_object"

    idx = 0
    chunks: list[str] = []

    if messages and messages[0].get("role") in ("system", "developer"):
        sys_text = normalize_message_content(messages[0].get("content"))
        idx = 1
    elif has_tools or json_mode:
        sys_text = "You are a helpful assistant."
    else:
        sys_text = ""

    if has_tools and tools is not None:
        tool_defs = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
        sys_text += HERMES_SYSTEM_HEADER.format(tool_defs=tool_defs)
        if tool_choice == "required":
            sys_text += "\nYou MUST invoke at least one tool using <tool_call>...</tool_call>."
        elif isinstance(tool_choice, dict):
            fn_name = tool_choice["function"]["name"]
            sys_text += (
                f"\nYou MUST call the `{fn_name}` function using <tool_call>...</tool_call>."
            )

    if json_mode:
        sys_text += "\nRespond ONLY with a valid JSON object."

    if idx == 1 or sys_text:
        chunks.append(f"<|im_start|>system\n{sys_text}<|im_end|>\n")

    n = len(messages)
    while idx < n:
        msg = messages[idx]
        role = msg.get("role", "user")

        if role == "tool":
            tool_blocks: list[str] = []
            while idx < n and messages[idx].get("role") == "tool":
                t_content = normalize_message_content(messages[idx].get("content"))
                tool_blocks.append(f"<tool_response>\n{t_content}\n</tool_response>")
                idx += 1
            chunks.append("<|im_start|>user\n" + "\n".join(tool_blocks) + "<|im_end|>\n")
            continue

        mapped_role = "system" if role == "developer" else role
        text = normalize_message_content(msg.get("content"))
        if mapped_role == "assistant":
            tool_calls = msg.get("tool_calls") or []
            if tool_calls:
                calls_xml = _format_assistant_tool_calls(tool_calls)
                text = f"{text}\n{calls_xml}" if text else calls_xml

        chunks.append(f"<|im_start|>{mapped_role}\n{text}<|im_end|>\n")
        idx += 1

    chunks.append("<|im_start|>assistant\n")
    return "".join(chunks)


def parse_tool_calls(text: str) -> tuple[str | None, list[dict[str, Any]]]:
    """Extract valid Hermes `<tool_call>...</tool_call>` JSON invocations from model output.

    Malformed blocks are left in assistant text cleanly so callers receive visible output
    rather than crashing on small-model formatting glitches.
    """
    if "<tool_call>" not in text:
        return text, []

    parsed_calls: list[dict[str, Any]] = []
    kept_parts: list[str] = []
    cursor = 0

    for match in _TOOL_CALL_RE.finditer(text):
        kept_parts.append(text[cursor : match.start()])
        cursor = match.end()

        raw_inner = match.group(1).strip()
        try:
            obj = json.loads(raw_inner)
        except json.JSONDecodeError:
            kept_parts.append(match.group(0))
            continue

        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"]:
            kept_parts.append(match.group(0))
            continue

        raw_args = obj.get("arguments", {})
        if isinstance(raw_args, str):
            args_str = raw_args
        else:
            args_str = json.dumps(raw_args if raw_args is not None else {}, ensure_ascii=False)

        parsed_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:8]}",
                "type": "function",
                "function": {"name": obj["name"], "arguments": args_str},
            }
        )

    kept_parts.append(text[cursor:])
    if not parsed_calls:
        return text, []

    remaining = "".join(kept_parts).strip() or None
    return remaining, parsed_calls
