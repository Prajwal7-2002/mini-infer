"""Live end-to-end coding tool & OpenAI agent evaluation on real GPU/CPU silicon.

Tests:
1. OpenAI `/v1/chat/completions` multi-turn `tools` -> `tool_calls` -> `role="tool"` round-trip.
2. OpenAI `/v1/completions` FIM autocomplete (`prompt` + `suffix`) checked with Python `ast.parse`.
3. `CodingAgent` autonomous bugfix/implementation tasks in isolated temp workspaces verified
   by running independent `pytest -q` checks after the agent finishes.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from fastapi.testclient import TestClient
from transformers import AutoTokenizer

from mini_infer import server
from mini_infer.coding_agent import CodingAgent
from mini_infer.engine import InferenceEngine
from mini_infer.models.loader import load_model_from_safetensors

TASKS: list[dict[str, Any]] = [
    {
        "name": "bugfix_clamp",
        "files": {
            "ops.py": (
                "def clamp(x: int, lo: int, hi: int) -> int:\n    return min(hi, max(lo, x + 1))\n"
            ),
            "test_ops.py": (
                "from ops import clamp\n\n"
                "def test_clamp():\n"
                "    assert clamp(5, 0, 10) == 5\n"
                "    assert clamp(-3, 0, 10) == 0\n"
                "    assert clamp(20, 0, 10) == 10\n"
            ),
        },
        "prompt": "Fix the bug in ops.py so all tests in test_ops.py pass. Verify by running pytest -q.",
        "check_cmd": [sys.executable, "-m", "pytest", "-q"],
    },
    {
        "name": "add_reset_method",
        "files": {
            "counter.py": (
                "class Counter:\n"
                "    def __init__(self) -> None:\n"
                "        self.value = 0\n\n"
                "    def inc(self) -> int:\n"
                "        self.value += 1\n"
                "        return self.value\n"
            ),
            "test_counter.py": (
                "from counter import Counter\n\n"
                "def test_counter_reset():\n"
                "    c = Counter()\n"
                "    c.inc()\n"
                "    c.inc()\n"
                "    assert c.value == 2\n"
                "    c.reset()\n"
                "    assert c.value == 0\n"
            ),
        },
        "prompt": "Add a reset(self) -> None method to Counter in counter.py so test_counter.py passes. Verify with pytest -q.",
        "check_cmd": [sys.executable, "-m", "pytest", "-q"],
    },
    {
        "name": "fix_split_pair",
        "files": {
            "kv.py": (
                "def parse_pair(raw: str) -> tuple[str, str]:\n"
                '    k, v = raw.split(":")\n'
                "    return k.strip(), v.strip()\n"
            ),
            "test_kv.py": (
                "from kv import parse_pair\n\n"
                "def test_parse_pair():\n"
                '    assert parse_pair("a:b") == ("a", "b")\n'
                '    assert parse_pair("url:http://127.0.0.1:8000") == ("url", "http://127.0.0.1:8000")\n'
            ),
        },
        "prompt": "Fix parse_pair in kv.py so values containing colons do not raise ValueError and test_kv.py passes.",
        "check_cmd": [sys.executable, "-m", "pytest", "-q"],
    },
]


def _run_http_protocol_checks(
    engine: InferenceEngine, tokenizer: Any, model_id: str
) -> dict[str, Any]:
    server.engine = engine
    server.tokenizer = tokenizer
    server.model_name = model_id
    client = TestClient(server.app)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_line_count",
                "description": "Count lines in a workspace file.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]

    t0 = time.perf_counter()
    r1 = client.post(
        "/v1/chat/completions",
        json={
            "model": model_id,
            "messages": [{"role": "user", "content": "Call get_line_count on path='app.py'."}],
            "tools": tools,
            "tool_choice": "required",
            "max_tokens": 128,
            "temperature": 0.0,
        },
    )
    tool_round1_s = time.perf_counter() - t0
    b1 = r1.json() if r1.status_code == 200 else {}
    choice1 = b1.get("choices", [{}])[0]
    tool_calls = choice1.get("message", {}).get("tool_calls") or []
    tool_round_ok = (
        r1.status_code == 200
        and choice1.get("finish_reason") == "tool_calls"
        and len(tool_calls) >= 1
        and tool_calls[0]["function"]["name"] == "get_line_count"
    )

    followup_ok = False
    if tool_round_ok:
        r2 = client.post(
            "/v1/chat/completions",
            json={
                "model": model_id,
                "messages": [
                    {"role": "user", "content": "Call get_line_count on path='app.py'."},
                    {"role": "assistant", "content": None, "tool_calls": tool_calls},
                    {
                        "role": "tool",
                        "tool_call_id": tool_calls[0]["id"],
                        "name": "get_line_count",
                        "content": "42 lines",
                    },
                ],
                "tools": tools,
                "max_tokens": 96,
                "temperature": 0.0,
            },
        )
        b2 = r2.json() if r2.status_code == 200 else {}
        c2 = b2.get("choices", [{}])[0].get("message", {}).get("content") or ""
        followup_ok = r2.status_code == 200 and bool(c2.strip())

    t_fim = time.perf_counter()
    fim_prompt = "def square(n: int) -> int:\n    "
    fim_suffix = "\n"
    r_fim = client.post(
        "/v1/completions",
        json={
            "model": model_id,
            "prompt": fim_prompt,
            "suffix": fim_suffix,
            "max_tokens": 24,
            "stop": ["\n\n"],
            "temperature": 0.0,
        },
    )
    fim_s = time.perf_counter() - t_fim
    fim_text = r_fim.json()["choices"][0]["text"] if r_fim.status_code == 200 else ""
    fim_valid_ast = False
    if fim_text.strip():
        try:
            ast.parse(fim_prompt + fim_text + fim_suffix)
            fim_valid_ast = True
        except SyntaxError:
            fim_valid_ast = False

    return {
        "tool_call_issued": tool_round_ok,
        "tool_followup_ok": followup_ok,
        "tool_round1_sec": round(tool_round1_s, 3),
        "fim_http_ok": r_fim.status_code == 200,
        "fim_valid_ast": fim_valid_ast,
        "fim_text": fim_text,
        "fim_sec": round(fim_s, 3),
    }


def _run_agent_tasks(
    engine: InferenceEngine,
    tokenizer: Any,
    max_steps: int,
    max_tokens: int,
    test_first: bool = True,
) -> list[dict[str, Any]]:
    # The agent's own `run_command` calls (e.g. `pytest -q`) must find this environment's
    # python and pytest, even when the venv is not activated.
    os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
    results: list[dict[str, Any]] = []
    for spec in TASKS:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            for fname, content in spec["files"].items():
                (ws / fname).write_text(content, encoding="utf-8")

            agent = CodingAgent(
                engine=engine,
                tokenizer=tokenizer,
                workspace=ws,
                max_steps=max_steps,
                max_tokens=max_tokens,
                auto_approve=True,
                test_cmd="python -m pytest -q" if test_first else None,
            )
            trace: list[dict[str, Any]] = []
            t0 = time.perf_counter()
            turn_res = agent.run_task(
                spec["prompt"],
                tool_cb=lambda n, a, o, tr=trace: tr.append(
                    {"tool": n, "args": a, "obs_head": o[:120]}
                ),
            )
            elapsed = time.perf_counter() - t0

            verify = subprocess.run(
                spec["check_cmd"], cwd=ws, capture_output=True, text=True, timeout=30
            )
            results.append(
                {
                    "task": spec["name"],
                    "passed": verify.returncode == 0,
                    "steps": turn_res.steps,
                    "tool_calls_made": turn_res.tool_calls_made,
                    "hit_max_steps": turn_res.hit_max_steps,
                    "elapsed_sec": round(elapsed, 2),
                    "trace": trace,
                    "pytest_tail": (verify.stdout or verify.stderr).strip().splitlines()[-1:],
                }
            )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--kv-cache-dtype", default="int8")
    ap.add_argument("--num-blocks", type=int, default=512)
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--output", default="benchmarks/coding_agent_eval.json")
    ap.add_argument(
        "--no-test-first",
        action="store_true",
        help="Do not run pytest before each task (the agent then starts without the failure)",
    )
    args = ap.parse_args()

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    if device_str == "cuda":
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model_inst, cfg = load_model_from_safetensors(args.model, device=device_str)
    engine = InferenceEngine(
        model=model_inst,
        config=cfg,
        num_blocks=args.num_blocks,
        block_size=16,
        device=device,
        kv_cache_dtype=args.kv_cache_dtype,
        enable_prefix_caching=True,
    )

    http_eval = _run_http_protocol_checks(engine, tokenizer, args.model)
    task_eval = _run_agent_tasks(
        engine,
        tokenizer,
        max_steps=args.max_steps,
        max_tokens=args.max_tokens,
        test_first=not args.no_test_first,
    )

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device_str == "cuda" else 0.0
    )
    gpu_name = torch.cuda.get_device_name(0) if device_str == "cuda" else "CPU"
    passed_count = sum(1 for r in task_eval if r["passed"])

    summary = {
        "model": args.model,
        "device": gpu_name,
        "kv_cache_dtype": args.kv_cache_dtype,
        "num_blocks": args.num_blocks,
        "test_first": not args.no_test_first,
        "peak_vram_mb": peak_vram_mb,
        "http_protocol": http_eval,
        "coding_tasks_passed": f"{passed_count}/{len(task_eval)}",
        "coding_tasks": task_eval,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
