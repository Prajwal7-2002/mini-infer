"""Unit tests for OpenAI agent message normalization and Qwen Hermes tool-call protocol."""

import json

import pytest

from mini_infer.tool_protocol import (
    format_qwen_agent_chat,
    normalize_message_content,
    parse_tool_calls,
    validate_agent_request_options,
)


def test_normalize_message_content_handles_none_str_and_parts():
    assert normalize_message_content(None) == ""
    assert normalize_message_content("hello") == "hello"
    parts = [
        {"type": "text", "text": "first "},
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
        {"type": "text", "text": "second"},
    ]
    assert normalize_message_content(parts) == "first second"


def test_format_qwen_agent_chat_with_tools_and_tool_turns():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from workspace.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
    ]
    messages = [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": [{"type": "text", "text": "Inspect a.py"}]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": "print(1)"},
    ]

    prompt = format_qwen_agent_chat(messages, tools=tools, tool_choice="auto")
    assert "<tools>" in prompt
    assert '"name": "read_file"' in prompt
    assert (
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>' in prompt
    )
    assert "<tool_response>\nprint(1)\n</tool_response>" in prompt
    assert prompt.endswith("<|im_start|>assistant\n")


def test_parse_tool_calls_valid_and_malformed():
    valid = (
        "Let me inspect that.\n"
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "src/app.py"}}\n</tool_call>'
    )
    content, calls = parse_tool_calls(valid)
    assert content == "Let me inspect that."
    assert len(calls) == 1
    assert calls[0]["type"] == "function"
    assert calls[0]["function"]["name"] == "read_file"
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "src/app.py"}

    only_call = '<tool_call>\n{"name": "list_files", "arguments": {}}\n</tool_call>'
    content2, calls2 = parse_tool_calls(only_call)
    assert content2 is None
    assert len(calls2) == 1

    malformed = "<tool_call>{not valid json</tool_call>"
    content3, calls3 = parse_tool_calls(malformed)
    assert content3 == malformed
    assert calls3 == []


def test_validate_agent_request_options_fails_loudly():
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {}}}]

    validate_agent_request_options(tools, "auto", {"type": "json_object"})
    validate_agent_request_options(
        tools, {"type": "function", "function": {"name": "read_file"}}, None
    )

    with pytest.raises(ValueError, match="response_format"):
        validate_agent_request_options(None, None, {"type": "json_schema"})

    with pytest.raises(ValueError, match="tool_choice"):
        validate_agent_request_options(None, "required", None)

    with pytest.raises(ValueError, match="missing_fn"):
        validate_agent_request_options(
            tools, {"type": "function", "function": {"name": "missing_fn"}}, None
        )


def test_fenced_json_tool_call_is_accepted_for_offered_tools():
    # Qwen2.5-Coder-1.5B answers tool requests with a ```json block, not <tool_call> tags
    from mini_infer.tool_protocol import tool_names

    tools = [{"type": "function", "function": {"name": "get_line_count", "parameters": {}}}]
    text = '```json\n{\n  "name": "get_line_count",\n  "arguments": {\n    "path": "app.py"\n  }\n}\n```'
    content, calls = parse_tool_calls(text, tool_names(tools))
    assert content is None
    assert calls[0]["function"]["name"] == "get_line_count"
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "app.py"}

    bare = '{"name": "get_line_count", "arguments": {"path": "a.py"}}'
    assert parse_tool_calls(bare, {"get_line_count"})[1][0]["function"]["name"] == "get_line_count"


def test_json_naming_an_unoffered_tool_stays_text():
    text = '```json\n{"name": "delete_everything", "arguments": {}}\n```'
    content, calls = parse_tool_calls(text, {"get_line_count"})
    assert calls == [] and content == text
    # without allowed names the fallback is off (old behaviour)
    ok = '```json\n{"name": "get_line_count", "arguments": {}}\n```'
    assert parse_tool_calls(ok) == (ok, [])


def test_ordinary_json_answer_is_not_a_tool_call():
    text = 'Here is the config:\n```json\n{"name": "my-app", "version": "1.0"}\n```'
    assert parse_tool_calls(text, {"get_line_count"}) == (text, [])


def test_unknown_tool_name():
    from mini_infer.tool_protocol import unknown_tool_name

    allowed = {"read_file", "edit_file"}
    assert (
        unknown_tool_name('```json\n{"name": "test_clamp", "arguments": {}}\n```', allowed)
        == "test_clamp"
    )
    assert (
        unknown_tool_name('<tool_call>{"name": "nope", "arguments": {}}</tool_call>', allowed)
        == "nope"
    )
    assert unknown_tool_name('{"name": "read_file", "arguments": {"path": "a"}}', allowed) is None
    assert unknown_tool_name('```json\n{"name": "my-app", "version": "1"}\n```', allowed) is None
    assert unknown_tool_name("plain answer", allowed) is None
