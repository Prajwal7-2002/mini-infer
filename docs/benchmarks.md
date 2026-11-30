# Benchmarks & Systems Evaluation 📊

All benchmarks were measured on an entry-level **NVIDIA GeForce RTX 3050 6 GB Laptop GPU** (192 GB/s memory bandwidth, CUDA 12.4, PyTorch 2.6.0) to validate high-performance serving under real consumer hardware constraints.

---

## 1. KV-Cache Memory Utilization

Comparison between standard contiguous tensor pre-allocation (pre-allocating for 2,048 tokens) versus mini-infer's Paged KV-Cache (16 tokens per physical block):

| Workload (Output Sequence Length) | Naive Contiguous VRAM | mini-infer Paged VRAM | Memory Saved | Max Concurrency (6 GB VRAM) |
|---|---|---|---|---|
| **Short (48 tokens)** | 1,280 MB / stream | **30 MB / stream** | **97.6%** | **42 concurrent streams** |
| **Medium (256 tokens)** | 1,280 MB / stream | **160 MB / stream** | **87.5%** | **18 concurrent streams** |
| **Long (1,024 tokens)** | 1,280 MB / stream | **640 MB / stream** | **50.0%** | **6 concurrent streams** |

> [!NOTE]
> mini-infer achieves **$< 3.8\%$ memory waste** across mixed request lengths by eliminating external fragmentation entirely.

---

## 2. Prefix Caching Speedup (v0.2.8+, Reproducible)

Earlier doc revisions reported pre-v0.2.8 numbers (`31.4x` / `<15 ms`) recorded before prefix-cache correctness and warm-up fixes. Measured after v0.2.8 on **Qwen2.5-0.5B-Instruct (bf16, RTX 3050 6 GB)**, warmed up, median of 5 runs via `scripts/bench_prefix_cache.py`:

| Shared Prompt Length | Standard Prefill (TTFT) | Prefix-Cache Hit (TTFT) | Speedup |
|---|---:|---:|---:|
| **~935 tokens** | 143 ms | **66 ms** | **2.2×** |
| **~3,040 tokens** | 480 ms | **68 ms** | **7.0×** |

---

## 3. Coding Agent & OpenAI Tool Protocol Eval

Measured via `scripts/eval_coding_agent.py` (2026-11-30) on an **NVIDIA GeForce RTX 3050 6GB Laptop GPU** on AC
power (`bfloat16`, `--kv-cache-dtype int8`, `512` KV blocks, max 6 agent steps, failing test output given with the
task). One run per model:
[`coding_agent_eval_qwen_1.5b.json`](https://github.com/Prajwal7-2002/mini-infer/blob/main/benchmarks/coding_agent_eval_qwen_1.5b.json),
[`coding_agent_eval_qwen_coder1.5b.json`](https://github.com/Prajwal7-2002/mini-infer/blob/main/benchmarks/coding_agent_eval_qwen_coder1.5b.json).

| Check | `Qwen2.5-1.5B-Instruct` | `Qwen2.5-Coder-1.5B-Instruct` |
| :--- | :--- | :--- |
| **OpenAI `tools` call (`/v1/chat/completions`)** | Pass (3.802 s) | Pass (5.166 s) |
| **Tool result follow-up (`role="tool"`)** | Pass | Fail |
| **FIM autocomplete (`/v1/completions` + `suffix`)** | Pass, valid Python (1.067 s) | Pass, valid Python (2.794 s) |
| **Autonomous 3-task `pytest` bugfixes (`CodingAgent`)** | **0 / 3**: edits without reading; `search` text copied from the skeleton (`...`) | **0 / 3**: reads the file and attempts an edit in every task; `search` text from the test file or ambiguous, so edits are refused |

---

## 4. End-to-End Concurrency Benchmark with `servebench` (v0.2.1)

Measured live on an **NVIDIA GeForce RTX 3050 6GB Laptop GPU** running `Qwen2.5-0.5B-Instruct` via `servebench 1.1.0`:

```bash
servebench run --url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-0.5B-Instruct --concurrency 1,2,4 --num-requests 12
```

| Concurrency | Requests (OK / Fail) | Throughput (tok/s) | TTFT p50 (ms) | TPOT p50 (ms) | VRAM Peak (MB) | Power Avg (W) | Tok/Joule |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **c = 1** | **12 / 0** | **13.6 tok/s** | 556 ms | 70 ms | 1,544 MB | 13.4 W | **1.01** |
| **c = 2** | **12 / 0** | **18.6 tok/s** | 1,162 ms | 98 ms | 1,548 MB | 13.1 W | **1.41** |
| **c = 4** | **12 / 0** | **27.0 tok/s** | 2,456 ms | 126 ms | 1,634 MB | 13.2 W | **2.04** |

- **Zero Memory Bottlenecks**: Peak VRAM remains capped at **1,634 MB** (< 28% of 6 GB laptop VRAM budget).
- **Extreme Power Efficiency**: Generates **2.04 Tokens / Joule** at $c=4$ while drawing only 13.2 W of GPU package power.
