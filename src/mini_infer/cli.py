import typer
from rich.console import Console

app = typer.Typer(
    name="mini-infer",
    help="Minimal continuous-batching LLM inference engine with paged KV-cache.",
    no_args_is_help=True,
)
console = Console()

VALID_QUANTS = ("int4", "int8", "ternary", "sparse24")
VALID_KV_CACHE = ("auto", "int8", "fp8", "int4")


def _validate_and_select_device(quant: str | None, kv_cache_dtype: str, device: str) -> str:
    """Validate quantization / KV options and resolve torch device string."""
    import torch

    if quant and quant.lower() not in VALID_QUANTS:
        console.print(
            f"[bold red]Error:[/bold red] Unsupported quantization scheme '{quant}'. "
            f"Choose from: {', '.join(VALID_QUANTS)}."
        )
        raise typer.Exit(1)
    if kv_cache_dtype and kv_cache_dtype.lower() not in VALID_KV_CACHE:
        console.print(
            f"[bold red]Error:[/bold red] Unsupported kv-cache-dtype '{kv_cache_dtype}'. "
            f"Choose from: {', '.join(VALID_KV_CACHE)}."
        )
        raise typer.Exit(1)
    return (
        "cuda"
        if (device == "auto" and torch.cuda.is_available())
        else ("cpu" if device == "auto" else device)
    )


@app.command()
def serve(
    model: str = typer.Option(
        "Qwen/Qwen2.5-0.5B-Instruct", "--model", "-m", help="Model path or HuggingFace repo ID"
    ),
    draft_model: str | None = typer.Option(
        None,
        "--draft-model",
        "-d",
        help="Optional draft model path or HuggingFace repo ID for speculative decoding",
    ),
    speculative_k: int = typer.Option(
        3, "--speculative-k", help="Number of draft tokens proposed per speculative step"
    ),
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host address to bind to"),
    port: int = typer.Option(8000, "--port", "-p", help="Port to listen on"),
    num_blocks: int = typer.Option(1024, "--num-blocks", help="Number of physical Paged KV blocks"),
    block_size: int = typer.Option(16, "--block-size", help="Tokens per physical block"),
    max_batch_size: int = typer.Option(
        8, "--max-batch-size", help="Maximum concurrent sequences in a continuous batch"
    ),
    chunked_prefill_size: int = typer.Option(
        512, "--chunked-prefill-size", help="Maximum prompt tokens processed per prefill chunk"
    ),
    prefix_caching: bool = typer.Option(
        True,
        "--prefix-caching/--no-prefix-caching",
        help="Enable or disable hash-based prefix caching",
    ),
    device: str = typer.Option("auto", "--device", help="Device (cuda/cpu/auto)"),
    kv_cache_dtype: str = typer.Option(
        "auto",
        "--kv-cache-dtype",
        help="KV-cache precision: auto, int8 (50% savings), fp8 (50% savings), or int4 (75% savings)",
    ),
    quant: str | None = typer.Option(
        None,
        "--quant",
        "-q",
        help="Sub-byte weight quantization scheme: int4, int8, ternary, sparse24 (via quantbench-engine)",
    ),
    group_size: int = typer.Option(
        64, "--group-size", help="Block size for blockwise quantization (default: 64)"
    ),
):
    """Launch the OpenAI-compatible streaming HTTP server."""
    import torch
    import uvicorn
    from transformers import AutoTokenizer

    from mini_infer import server
    from mini_infer.engine import InferenceEngine
    from mini_infer.models.loader import load_model_from_safetensors

    selected_device = _validate_and_select_device(quant, kv_cache_dtype, device)
    quant_info = f", quant={quant.upper()}" if quant else ""
    console.print(
        f"[bold cyan]mini-infer[/bold cyan] serving [bold green]{model}[/bold green] on [yellow]{host}:{port}[/yellow] ({selected_device}) [kv_cache={kv_cache_dtype}{quant_info}]"
    )

    server.model_name = model

    # Load tokenizer
    console.print("Loading tokenizer...")
    try:
        server.tokenizer = AutoTokenizer.from_pretrained(model)
    except Exception as e:
        console.print(
            f"[yellow]Warning: Could not load tokenizer ({e}). Using character fallback.[/yellow]"
        )

    # Load model
    console.print("Loading model weights...")
    model_instance, config = load_model_from_safetensors(
        model, device=selected_device, quant_scheme=quant, group_size=group_size
    )

    draft_instance = None
    if draft_model is not None:
        console.print(f"Loading draft model weights ({draft_model})...")
        draft_instance, _ = load_model_from_safetensors(
            draft_model, device=selected_device, quant_scheme=quant, group_size=group_size
        )

    # Initialize inference engine
    console.print(
        f"Initializing Paged KV-Cache ({num_blocks} blocks of size {block_size}, dtype={kv_cache_dtype})..."
    )
    server.engine = InferenceEngine(
        model=model_instance,
        config=config,
        num_blocks=num_blocks,
        block_size=block_size,
        max_batch_size=max_batch_size,
        chunked_prefill_size=chunked_prefill_size,
        enable_prefix_caching=prefix_caching,
        device=torch.device(selected_device),
        kv_cache_dtype=kv_cache_dtype,
        draft_model=draft_instance,
        speculative_k=speculative_k,
    )

    console.print(
        f"[bold green]Server ready![/bold green] Connect any OpenAI-compatible client or run [bold]servebench quick[/bold] against http://{host}:{port}/v1"
    )
    uvicorn.run(server.app, host=host, port=port, log_level="info")


@app.command()
def repomap(
    path: str = typer.Argument(".", help="Directory path to index"),
    max_tokens: int = typer.Option(1500, "--max-tokens", "-t", help="Target token budget"),
    output: str | None = typer.Option(
        None, "--output", "-o", help="Optional output markdown file path"
    ),
    ext: str | None = typer.Option(
        None,
        "--ext",
        help="Comma-separated extensions (e.g. .py,.ts,.rs); defaults to multi-language code extensions",
    ),
):
    """Generate an AST/signature repository map skeleton for LLM coding prompts."""
    from pathlib import Path

    from mini_infer.repomap import DEFAULT_CODE_EXTENSIONS, build_repo_map, estimate_tokens

    target_path = Path(path)
    if not target_path.exists():
        console.print(f"[bold red]Error:[/bold red] Path '{path}' does not exist.")
        raise typer.Exit(1)

    extensions = (
        tuple(
            e.strip() if e.strip().startswith(".") else f".{e.strip()}"
            for e in ext.split(",")
            if e.strip()
        )
        if ext
        else DEFAULT_CODE_EXTENSIONS
    )
    console.print(
        f"Indexing repository AST for [cyan]{target_path.resolve()}[/cyan] (budget: {max_tokens} tokens)..."
    )
    skeleton = build_repo_map(target_path, max_tokens=max_tokens, file_extensions=extensions)
    est = estimate_tokens(skeleton)
    console.print(f"[bold green]Repo map generated:[/bold green] ~{est} tokens")

    if output:
        out_p = Path(output)
        out_p.write_text(skeleton, encoding="utf-8")
        console.print(f"Saved to [yellow]{out_p.resolve()}[/yellow]")
    else:
        console.print("\n" + skeleton)


@app.command()
def chat(
    model: str = typer.Option(
        "Qwen/Qwen2.5-0.5B-Instruct", "--model", "-m", help="Model path or HuggingFace repo ID"
    ),
    context: str | None = typer.Option(
        None, "--context", "-c", help="Directory to index or markdown context file path"
    ),
    max_tokens: int = typer.Option(256, "--max-tokens", help="Maximum tokens per completion"),
    device: str = typer.Option("auto", "--device", help="Device (cuda/cpu/auto)"),
    kv_cache_dtype: str = typer.Option(
        "auto",
        "--kv-cache-dtype",
        help="KV-cache precision: auto, int8 (50% savings), fp8 (50% savings), or int4 (75% savings)",
    ),
    quant: str | None = typer.Option(
        None,
        "--quant",
        "-q",
        help="Sub-byte weight quantization scheme: int4, int8, ternary, sparse24 (via quantbench-engine)",
    ),
    group_size: int = typer.Option(
        64, "--group-size", help="Block size for blockwise quantization (default: 64)"
    ),
    memory: bool = typer.Option(
        True,
        "--memory/--no-memory",
        help="Enable persistent Agent Memory recall across turns and sessions",
    ),
):
    """Interactive terminal coding chat with automatic codebase context, prefix caching, and agent memory."""
    from pathlib import Path

    import torch
    from transformers import AutoTokenizer

    from mini_infer.engine import InferenceEngine
    from mini_infer.memory import MemoryEngine
    from mini_infer.models.loader import load_model_from_safetensors
    from mini_infer.repomap import build_repo_map, estimate_tokens

    selected_device = _validate_and_select_device(quant, kv_cache_dtype, device)
    quant_info = f", quant={quant.upper()}" if quant else ""
    mem_info = ", memory=active" if memory else ""

    console.print(
        f"[bold cyan]mini-infer interactive chat[/bold cyan] ({selected_device}, kv={kv_cache_dtype}{quant_info}{mem_info})"
    )

    # Initialize Agent Memory Engine
    memory_engine = MemoryEngine() if memory else None
    if memory_engine:
        mem_stats = memory_engine.get_stats()
        console.print(
            f"[dim][Memory] Persistent facts loaded: {mem_stats['total_memories']} ({mem_stats['db_size_kb']} KB)[/dim]"
        )

    context_str = ""
    if context:
        c_path = Path(context)
        if c_path.is_dir():
            console.print(f"Indexing repository AST for [cyan]{c_path.resolve()}[/cyan]...")
            context_str = build_repo_map(c_path, max_tokens=1200)
            console.print(
                f"[green]Indexed codebase:[/green] ~{estimate_tokens(context_str)} tokens"
            )
        elif c_path.is_file():
            context_str = c_path.read_text(encoding="utf-8")
            console.print(
                f"[green]Loaded context from {c_path.name}:[/green] ~{estimate_tokens(context_str)} tokens"
            )
        else:
            console.print(
                f"[yellow]Warning: Context path '{context}' not found. Starting chat without codebase context.[/yellow]"
            )

    console.print(f"Loading weights for [bold green]{model}[/bold green]...")
    tokenizer = AutoTokenizer.from_pretrained(model)
    model_instance, config = load_model_from_safetensors(
        model, device=selected_device, quant_scheme=quant, group_size=group_size
    )

    engine = InferenceEngine(
        model=model_instance,
        config=config,
        num_blocks=1024,
        block_size=16,
        device=torch.device(selected_device),
        kv_cache_dtype=kv_cache_dtype,
        enable_prefix_caching=True,
    )

    console.print(
        "\n[bold green]Chat ready![/bold green] Ask any question about your codebase (type '/remember <fact>', '/memory', 'exit' to stop).\n"
    )

    messages = []
    base_system = "You are an expert AI software engineer. Provide clean, production-ready code with concise explanations."
    if context_str:
        base_system += f"\n\nYou have access to this codebase outline:\n\n{context_str}"

    req_idx = 0
    while True:
        try:
            user_input = typer.prompt("User")
        except (KeyboardInterrupt, EOFError):
            break
        if user_input.strip().lower() in ("exit", "quit", "q"):
            break
        if not user_input.strip():
            continue

        # In-chat memory management shortcuts
        if user_input.startswith("/remember "):
            fact = user_input[len("/remember ") :].strip()
            if memory_engine and fact:
                item = memory_engine.add(fact, category="core", importance=1.5)
                console.print(
                    f"[bold green][Memorized] ({item.category.value}):[/bold green] {item.content}\n"
                )
            continue

        if user_input.strip() == "/memory":
            if memory_engine:
                all_m = memory_engine.store.list_all()
                console.print(f"\n[bold cyan]Persistent Memories ({len(all_m)} items):[/bold cyan]")
                for m in all_m[:10]:
                    console.print(f"  - [{m.category.value}] {m.content}")
                console.print()
            continue

        # Construct system prompt with dynamic memory injection
        active_system = base_system
        if memory_engine:
            mem_block = memory_engine.format_prompt_context(user_input, max_tokens=250)
            if mem_block:
                active_system = f"{base_system}\n{mem_block}"

        messages.append({"role": "user", "content": user_input})

        # Inject updated system prompt as first message
        chat_payload = [{"role": "system", "content": active_system}] + [
            m for m in messages if m["role"] != "system"
        ]

        prompt_text = tokenizer.apply_chat_template(
            chat_payload, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = tokenizer.encode(prompt_text)

        req_id = f"chat-{req_idx}"
        req_idx += 1
        engine.add_request(prompt_ids, max_tokens=max_tokens, request_id=req_id)

        console.print("[bold cyan]mini-infer:[/bold cyan] ", end="")
        gen_tokens = []
        while engine.scheduler.has_unfinished_sequences():
            out = engine.step()
            if out:
                for s, tok_id in out:
                    if s.request_id == req_id:
                        gen_tokens.append(tok_id)
                        token_str = tokenizer.decode([tok_id], skip_special_tokens=True)
                        print(token_str, end="", flush=True)
        print("\n")
        reply = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        messages.append({"role": "assistant", "content": reply})


@app.command()
def info():
    """Display system hardware, GPU VRAM budget, and quantbench-engine compression profiles."""
    import torch
    from rich.table import Table

    console.print("[bold cyan]mini-infer System Diagnostics[/bold cyan]")
    console.print(f"PyTorch version: {torch.__version__}")
    cuda_avail = torch.cuda.is_available()
    console.print(f"CUDA available: [{'green' if cuda_avail else 'red'}]{cuda_avail}[/]")

    if cuda_avail:
        device_name = torch.cuda.get_device_name(0)
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        console.print(f"GPU Device: [bold green]{device_name}[/bold green]")
        console.print(f"Total VRAM: [bold yellow]{total_vram_gb:.2f} GB[/bold yellow]")

    # Precision & Quantization Memory Footprint Matrix (quantbench-engine integration)
    table = Table(
        title="Model Footprint by Quantization Scheme (quantbench-engine)",
        header_style="bold magenta",
    )
    table.add_column("Scheme", style="cyan", justify="left")
    table.add_column("Precision", justify="center")
    table.add_column("Qwen2.5-0.5B", justify="right")
    table.add_column("Qwen2.5-1.5B", justify="right")
    table.add_column("Max KV Blocks (6 GB VRAM)", justify="right", style="green")

    table.add_row("FP16 (Dense)", "16-bit Float", "0.98 GB", "3.08 GB", "~1,800 blocks")
    table.add_row("INT8 Absmax", "8-bit Signed", "0.51 GB", "1.58 GB", "~3,200 blocks")
    table.add_row("INT4 Packed", "4-bit Nibble", "0.28 GB", "0.84 GB", "~4,800 blocks")
    table.add_row("BitNet Ternary", "1.58-bit {-1,0,1}", "0.16 GB", "0.48 GB", "~5,600 blocks")
    table.add_row("Ampere 2:4 Sparse", "50% Structured", "0.54 GB", "1.65 GB", "~3,100 blocks")
    console.print()
    console.print(table)


# ==============================================================================
# Agent Memory Subcommands
# ==============================================================================
memory_app = typer.Typer(
    name="memory",
    help="Manage persistent Agent Memory (facts, preferences, decisions, and episodic context).",
    no_args_is_help=True,
)


@memory_app.command("add")
def memory_add(
    content: str = typer.Argument(..., help="Memory content or fact to store"),
    category: str = typer.Option(
        "project", "--category", "-c", help="Category: core, project, decision, episodic"
    ),
    importance: float = typer.Option(
        1.0, "--importance", "-i", help="Importance weight (0.1 to 2.0)"
    ),
):
    """Add a verified fact or cognitive memory."""
    from mini_infer.memory import MemoryCategory, MemoryEngine

    engine = MemoryEngine()
    try:
        cat = MemoryCategory(category.lower())
    except ValueError:
        console.print(
            f"[bold red]Error:[/bold red] Invalid category '{category}'. Choose from: core, project, decision, episodic."
        )
        raise typer.Exit(1) from None

    item = engine.add(content, category=cat, importance=importance)
    console.print(
        f"[bold green][Memory Stored]:[/bold green] [{item.category.value}] {item.content} (id: {item.id})"
    )


@memory_app.command("list")
def memory_list(
    category: str | None = typer.Option(
        None, "--category", "-c", help="Filter by category (core, project, decision, episodic)"
    ),
    limit: int = typer.Option(25, "--limit", "-n", help="Maximum items to display"),
):
    """List persistent agent memories."""
    from rich.table import Table

    from mini_infer.memory import MemoryCategory, MemoryEngine

    engine = MemoryEngine()
    cat_filter = None
    if category:
        try:
            cat_filter = MemoryCategory(category.lower())
        except ValueError:
            console.print(f"[bold red]Error:[/bold red] Invalid category '{category}'.")
            raise typer.Exit(1) from None

    items = engine.store.list_all(category=cat_filter)[:limit]
    if not items:
        console.print("[dim]No memories found in store.[/dim]")
        return

    table = Table(title=f"Persistent Agent Memories ({len(items)} items)", header_style="bold cyan")
    table.add_column("ID", style="dim", justify="left")
    table.add_column("Category", style="magenta", justify="center")
    table.add_column("Content", style="green", justify="left")
    table.add_column("Imp", justify="center")
    table.add_column("Hits", justify="center")
    table.add_column("Decay", justify="right")

    for item in items:
        decay = item.compute_decay()
        table.add_row(
            item.id,
            item.category.value,
            item.content,
            f"{item.importance:.1f}",
            str(item.access_count),
            f"{decay:.2f}",
        )

    console.print(table)


@memory_app.command("search")
def memory_search(
    query: str = typer.Argument(..., help="Query or phrase to retrieve memories for"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of results to return"),
    threshold: float = typer.Option(0.10, "--threshold", "-t", help="Minimum relevance threshold"),
):
    """Search agent memories using hybrid BM25 + dense subword feature ranking."""
    from rich.table import Table

    from mini_infer.memory import MemoryEngine

    engine = MemoryEngine()
    results = engine.search(query, top_k=top_k, threshold=threshold)
    if not results:
        console.print(f"[yellow]No matching memories found for query: '{query}'[/yellow]")
        return

    table = Table(title=f"Hybrid Memory Search: '{query}'", header_style="bold green")
    table.add_column("Score", style="bold yellow", justify="right")
    table.add_column("Category", style="magenta", justify="center")
    table.add_column("Content", style="cyan", justify="left")
    table.add_column("Accesses", justify="center")

    for item, score in results:
        table.add_row(
            f"{score:.4f}",
            item.category.value,
            item.content,
            str(item.access_count),
        )

    console.print(table)


@memory_app.command("stats")
def memory_stats():
    """Display memory database size, category distribution, and storage path."""
    from rich.table import Table

    from mini_infer.memory import MemoryEngine

    engine = MemoryEngine()
    stats = engine.get_stats()

    console.print("[bold cyan]Agent Memory Engine Telemetry[/bold cyan]")
    console.print(f"Store Path: [yellow]{stats['db_path']}[/yellow]")
    console.print(f"Database Size: [bold green]{stats['db_size_kb']} KB[/bold green]")
    console.print(f"Total Memories: [bold]{stats['total_memories']}[/bold]\n")

    table = Table(title="Memory Distribution by Category", header_style="bold magenta")
    table.add_column("Category", style="cyan")
    table.add_column("Count", justify="right", style="green")

    for cat, count in stats["by_category"].items():
        table.add_row(cat.capitalize(), str(count))

    console.print(table)


@memory_app.command("clear")
def memory_clear(
    category: str | None = typer.Option(
        None, "--category", "-c", help="Category to purge (omit to clear entire memory)"
    ),
    force: bool = typer.Option(False, "--force", "-f", help="Bypass confirmation prompt"),
):
    """Purge memories from persistent storage."""
    from mini_infer.memory import MemoryEngine

    engine = MemoryEngine()
    target = f"category '{category}'" if category else "ALL persistent memories"
    if not force:
        confirm = typer.confirm(f"Are you sure you want to permanently clear {target}?")
        if not confirm:
            console.print("[dim]Aborted.[/dim]")
            return

    purged = engine.clear(category=category)
    console.print(f"[bold red]Purged {purged} memory item(s).[/bold red]")


@memory_app.command("consolidate")
def memory_consolidate(
    max_items: int = typer.Option(500, "--max-items", help="Maximum memories to retain"),
):
    """Run cognitive garbage collection, pruning decayed episodic items while preserving core rules."""
    from mini_infer.memory import MemoryEngine

    engine = MemoryEngine()
    pruned = engine.consolidate(max_items=max_items)
    console.print(
        f"[bold green]Consolidation complete:[/bold green] pruned {pruned} decayed item(s)."
    )


app.add_typer(memory_app, name="memory")


@app.command()
def code(
    task: str | None = typer.Argument(
        None, help="Coding task to execute autonomously (omit for interactive loop)"
    ),
    path: str = typer.Option(".", "--path", "-p", help="Target workspace root directory"),
    model: str = typer.Option(
        "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "--model",
        "-m",
        help="Model path or HuggingFace repo ID",
    ),
    max_steps: int = typer.Option(8, "--max-steps", help="Maximum tool-use iterations per task"),
    max_tokens: int = typer.Option(1024, "--max-tokens", help="Maximum tokens per generation step"),
    num_blocks: int = typer.Option(1024, "--num-blocks", help="Number of physical Paged KV blocks"),
    device: str = typer.Option("auto", "--device", help="Device (cuda/cpu/auto)"),
    kv_cache_dtype: str = typer.Option(
        "int8",
        "--kv-cache-dtype",
        help="KV-cache precision: auto, int8, fp8, or int4",
    ),
    quant: str | None = typer.Option(
        None,
        "--quant",
        "-q",
        help="Sub-byte weight quantization scheme: int4, int8, ternary, sparse24",
    ),
    group_size: int = typer.Option(64, "--group-size", help="Block size for weight quantization"),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Auto-approve file writes and shell commands without confirmation",
    ),
    memory: bool = typer.Option(
        True, "--memory/--no-memory", help="Enable persistent Agent Memory recall"
    ),
    test_cmd: str | None = typer.Option(
        None,
        "--test-cmd",
        help="Command run before each task (e.g. 'pytest -q'); its output is added to the task",
    ),
):
    """Autonomous terminal coding agent with workspace-confined tools and diff approval."""
    from pathlib import Path

    import torch
    from transformers import AutoTokenizer

    from mini_infer.coding_agent import CodingAgent
    from mini_infer.engine import InferenceEngine
    from mini_infer.memory import MemoryEngine
    from mini_infer.models.loader import load_model_from_safetensors

    workspace = Path(path).resolve()
    if not workspace.is_dir():
        console.print(f"[bold red]Error:[/bold red] Workspace directory '{path}' does not exist.")
        raise typer.Exit(1)

    selected_device = _validate_and_select_device(quant, kv_cache_dtype, device)
    console.print(
        f"[bold cyan]mini-infer code[/bold cyan] ({selected_device}, model={model}, kv={kv_cache_dtype})"
    )

    tokenizer = AutoTokenizer.from_pretrained(model)
    model_instance, config = load_model_from_safetensors(
        model, device=selected_device, quant_scheme=quant, group_size=group_size
    )
    engine = InferenceEngine(
        model=model_instance,
        config=config,
        num_blocks=num_blocks,
        block_size=16,
        device=torch.device(selected_device),
        kv_cache_dtype=kv_cache_dtype,
        enable_prefix_caching=True,
    )
    memory_engine = MemoryEngine() if memory else None

    def _confirm_action(title: str, preview: str) -> bool:
        console.print(f"\n[bold yellow]Pending action:[/bold yellow] {title}")
        console.print(preview)
        return typer.confirm("Apply this action?", default=False)

    def _on_tool(name: str, args: dict, obs: str) -> None:
        short_obs = obs.splitlines()[0] if obs else ""
        console.print(f"[magenta][tool][/magenta] {name}({args}) -> {short_obs}")

    agent = CodingAgent(
        engine=engine,
        tokenizer=tokenizer,
        workspace=workspace,
        memory_engine=memory_engine,
        max_steps=max_steps,
        max_tokens=max_tokens,
        auto_approve=yes,
        confirm_fn=_confirm_action,
        test_cmd=test_cmd,
    )

    def _run_one(prompt_task: str) -> None:
        res = agent.run_task(prompt_task, tool_cb=_on_tool)
        console.print(
            f"\n[bold cyan]Result ({res.steps} step(s), {res.tool_calls_made} tool call(s)):[/bold cyan]"
        )
        console.print(res.final_text)
        if res.hit_max_steps:
            console.print("[yellow]Reached max_steps limit before final response.[/yellow]")

    if task:
        _run_one(task)
        return

    while True:
        try:
            prompt_task = typer.prompt("Task")
        except (KeyboardInterrupt, EOFError):
            break
        if prompt_task.strip().lower() in ("exit", "quit", "q"):
            break
        if prompt_task.strip():
            _run_one(prompt_task)


if __name__ == "__main__":
    app()
