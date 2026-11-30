"""Workspace-confined coding tool schemas and safe execution runner for mini-infer agents."""

from __future__ import annotations

import difflib
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mini_infer.repomap import DEFAULT_IGNORES

CODING_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a relative workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative directory path (default '.')",
                    },
                    "max_entries": {"type": "integer", "description": "Maximum files to list"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read numbered lines from a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "start_line": {"type": "integer", "description": "1-based start line"},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search workspace text files using a regular expression pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to match"},
                    "path": {"type": "string", "description": "Relative directory or file path"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace either an exact unique search string or a 1-based line range [start_line, end_line] after reading the file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "search": {
                        "type": "string",
                        "description": "Exact existing text block (unique match)",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "Optional 1-based start line (use with end_line instead of search)",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Optional 1-based inclusive end line",
                    },
                    "replace": {"type": "string", "description": "Replacement text block"},
                },
                "required": ["path", "replace"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "content": {"type": "string", "description": "Full file content"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command inside the workspace (e.g. pytest, ruff).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds"},
                },
                "required": ["command"],
            },
        },
    },
]

_MAX_OUTPUT_CHARS = 4000


def _indent_of(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _match_indent(replace: str, first_old_line: str) -> str:
    """Add the replaced line's indentation when the replacement has none at all.

    Small models often write `return x` for an indented line, which breaks Python.
    A replacement that already carries any indentation is left as is.
    """
    base = _indent_of(first_old_line)
    rep_lines = replace.splitlines(keepends=True)
    if not base or not rep_lines or any(_indent_of(ln) for ln in rep_lines if ln.strip()):
        return replace
    return "".join(base + ln if ln.strip() else ln for ln in rep_lines)


def _find_ignoring_whitespace(text: str, search: str) -> tuple[int, int] | None:
    """1-based (start, end) of the one place where `search` matches, ignoring indentation
    and trailing spaces on each line. None if it matches nowhere or more than once."""
    want = [ln.strip() for ln in search.strip("\n").splitlines()]
    if not want or not any(want):
        return None
    have = [ln.strip() for ln in text.splitlines()]
    hits = [i for i in range(len(have) - len(want) + 1) if have[i : i + len(want)] == want]
    if len(hits) != 1:
        return None
    return hits[0] + 1, hits[0] + len(want)


def _search_not_found(rel: str, text: str, search: str) -> str:
    """Error for a missing search block that shows the closest real lines with numbers."""
    lines = text.splitlines()
    probe = next((ln.strip() for ln in search.splitlines() if ln.strip()), "")
    stripped = [ln.strip() for ln in lines]
    close = difflib.get_close_matches(probe, stripped, n=3, cutoff=0.3) if probe else []
    msg = f"Error: search block not found in {rel}."
    if close:
        nums = sorted({i + 1 for i, ln in enumerate(stripped) if ln in close})[:3]
        shown = "\n".join(f"{n}: {lines[n - 1]}" for n in nums)
        msg += (
            f" Closest lines:\n{shown}\n"
            "Copy the exact text from read_file, or pass start_line/end_line with these numbers instead of search."
        )
    else:
        msg += f" Call read_file on '{rel}' to see the exact lines first."
    return msg


class WorkspaceToolRunner:
    """Execute coding tools strictly confined to a root workspace directory."""

    def __init__(
        self,
        root_dir: str | Path,
        confirm_fn: Callable[[str, str], bool] | None = None,
        command_timeout: int = 30,
    ):
        self.root = Path(root_dir).resolve()
        self.confirm_fn = confirm_fn or (lambda _title, _preview: False)
        self.command_timeout = command_timeout

    def _resolve_path(self, rel_path: str) -> Path:
        candidate = (self.root / rel_path).resolve()
        if not candidate.is_relative_to(self.root):
            raise PermissionError(f"Path '{rel_path}' resolves outside workspace root.")
        return candidate

    def _is_ignored(self, path: Path) -> bool:
        try:
            parts = path.relative_to(self.root).parts
        except ValueError:
            return True
        return any(part in DEFAULT_IGNORES or part.startswith(".") for part in parts[:-1])

    def _rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        """Dispatch a tool invocation and return bounded text output."""
        args = arguments or {}
        handlers = {
            "list_files": self._list_files,
            "read_file": self._read_file,
            "search_files": self._search_files,
            "edit_file": self._edit_file,
            "write_file": self._write_file,
            "run_command": self._run_command,
        }
        handler = handlers.get(name)
        if handler is None:
            return f"Error: Unknown tool '{name}'."
        try:
            return handler(args)
        except PermissionError as exc:
            return f"Error: {exc}"
        except Exception as exc:
            return f"Error: {type(exc).__name__}: {exc}"

    def _list_files(self, args: dict[str, Any]) -> str:
        target = self._resolve_path(str(args.get("path", ".")))
        max_entries = max(1, min(500, int(args.get("max_entries", 100))))
        if not target.exists():
            return f"Error: Directory not found: {self._rel(target)}"
        if target.is_file():
            return self._rel(target)

        entries: list[str] = []
        for p in sorted(target.rglob("*")):
            if not p.is_file() or self._is_ignored(p) or p.name.startswith("."):
                continue
            entries.append(self._rel(p))
            if len(entries) >= max_entries:
                break
        return "\n".join(entries) if entries else "(no files found)"

    def _read_file(self, args: dict[str, Any]) -> str:
        target = self._resolve_path(str(args["path"]))
        if not target.is_file():
            return f"Error: File not found: {args['path']}"
        raw = target.read_bytes()
        if b"\x00" in raw:
            return f"Error: Binary file cannot be displayed as text: {self._rel(target)}"
        lines = raw.decode("utf-8", errors="replace").splitlines()
        start = max(1, int(args.get("start_line", 1)))
        end = max(start, int(args.get("end_line", start + 199)))
        slice_lines = lines[start - 1 : end]
        numbered = [f"{idx}: {line}" for idx, line in enumerate(slice_lines, start=start)]
        text = "\n".join(numbered)
        return text[:_MAX_OUTPUT_CHARS]

    def _search_files(self, args: dict[str, Any]) -> str:
        pattern = str(args["pattern"])
        regex = re.compile(pattern)
        target = self._resolve_path(str(args.get("path", ".")))
        if not target.exists():
            return f"Error: Path not found: {args.get('path', '.')}"

        files = (
            [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
        )
        hits: list[str] = []
        for p in files:
            if self._is_ignored(p):
                continue
            raw = p.read_bytes()
            if b"\x00" in raw:
                continue
            for lineno, line in enumerate(
                raw.decode("utf-8", errors="replace").splitlines(), start=1
            ):
                if regex.search(line):
                    hits.append(f"{self._rel(p)}:{lineno}: {line.strip()}")
                    if len(hits) >= 60:
                        return "\n".join(hits)
        return "\n".join(hits) if hits else "(no matches)"

    def _edit_file(self, args: dict[str, Any]) -> str:
        target = self._resolve_path(str(args["path"]))
        if not target.is_file():
            return f"Error: File not found: {args['path']}"
        old_text = target.read_text(encoding="utf-8")
        replace = str(args["replace"])

        if args.get("start_line") is not None and not args.get("search"):
            lines = old_text.splitlines(keepends=True)
            start = int(args["start_line"])
            end = int(args.get("end_line", start))
            if start < 1 or end < start or end > len(lines):
                return f"Error: Invalid line range {start}..{end} for {self._rel(target)} ({len(lines)} lines)."
            return self._replace_lines(target, old_text, lines, start, end, replace)

        if "search" not in args:
            return "Error: edit_file requires either 'search' or 'start_line'/'end_line'."
        search = str(args["search"])
        matches = old_text.count(search)
        # A wrong `search` is never replaced by `start_line`/`end_line` given alongside it: when the
        # two disagree the intent is unclear, and applying the range wrote garbage over kv.py in the
        # eval (Qwen2.5-Coder-1.5B). Refuse and show the real lines instead.
        if matches == 0:
            loose = _find_ignoring_whitespace(old_text, search)
            if loose is not None:
                lines = old_text.splitlines(keepends=True)
                return self._replace_lines(target, old_text, lines, loose[0], loose[1], replace)
            return _search_not_found(self._rel(target), old_text, search)
        if matches > 1:
            return (
                f"Error: search block matched multiple ({matches}) locations in "
                f"{self._rel(target)}; provide more surrounding lines, or pass start_line/end_line "
                "without search."
            )
        new_text = old_text.replace(search, replace, 1)
        return self._confirm_and_write(target, old_text, new_text, f"edit_file {self._rel(target)}")

    def _replace_lines(
        self, target: Path, old_text: str, lines: list[str], start: int, end: int, replace: str
    ) -> str:
        """Replace 1-based lines start..end, re-indenting `replace` if the model dropped it."""
        replace = _match_indent(replace, lines[start - 1])
        rep_with_nl = (
            replace
            if (not replace or replace.endswith("\n") or not lines[end - 1].endswith("\n"))
            else f"{replace}\n"
        )
        new_text = "".join(lines[: start - 1]) + rep_with_nl + "".join(lines[end:])
        return self._confirm_and_write(target, old_text, new_text, f"edit_file {self._rel(target)}")

    def _write_file(self, args: dict[str, Any]) -> str:
        target = self._resolve_path(str(args["path"]))
        old_text = target.read_text(encoding="utf-8") if target.is_file() else ""
        new_text = str(args["content"])
        return self._confirm_and_write(
            target, old_text, new_text, f"write_file {self._rel(target)}"
        )

    def _confirm_and_write(self, target: Path, old_text: str, new_text: str, title: str) -> str:
        diff = "".join(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{self._rel(target)}",
                tofile=f"b/{self._rel(target)}",
            )
        )
        preview = diff or f"(create {self._rel(target)}, {len(new_text)} chars)"
        if not self.confirm_fn(title, preview[:_MAX_OUTPUT_CHARS]):
            return f"Cancelled by user: {title}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(new_text, encoding="utf-8")
        return f"Updated {self._rel(target)} ({len(new_text)} bytes)."

    def _run_command(self, args: dict[str, Any]) -> str:
        command = str(args["command"])
        timeout = max(1, min(120, int(args.get("timeout", self.command_timeout))))
        if not self.confirm_fn(f"run_command ({self.root.name})", command):
            return f"Cancelled by user: {command}"
        proc = subprocess.run(
            command,
            shell=True,
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        combined = f"exit_code={proc.returncode}\n"
        if proc.stdout:
            combined += f"stdout:\n{proc.stdout}"
        if proc.stderr:
            combined += f"\nstderr:\n{proc.stderr}"
        return combined.strip()[:_MAX_OUTPUT_CHARS]
