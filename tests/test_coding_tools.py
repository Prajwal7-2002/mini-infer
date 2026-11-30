"""Tests for workspace-confined coding tools, path safety, diff edits, and confirmation gates."""

from pathlib import Path

from mini_infer.coding_tools import CODING_TOOLS, WorkspaceToolRunner


def test_coding_tool_schemas_are_valid_openai_functions():
    names = {t["function"]["name"] for t in CODING_TOOLS}
    assert names == {
        "list_files",
        "read_file",
        "search_files",
        "edit_file",
        "write_file",
        "run_command",
    }
    for tool in CODING_TOOLS:
        assert tool["type"] == "function"
        assert "parameters" in tool["function"]


def test_read_list_and_search_within_workspace(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "math_ops.py").write_text(
        "def add(a, b):\n    return a - b\n", encoding="utf-8"
    )
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("hidden\n", encoding="utf-8")

    runner = WorkspaceToolRunner(tmp_path, confirm_fn=lambda *_: True)
    listed = runner.execute("list_files", {"path": "."})
    assert "src/math_ops.py" in listed
    assert ".git/config" not in listed

    read_out = runner.execute(
        "read_file", {"path": "src/math_ops.py", "start_line": 1, "end_line": 2}
    )
    assert "1: def add(a, b):" in read_out
    assert "2:     return a - b" in read_out

    search_out = runner.execute("search_files", {"pattern": r"return a - b"})
    assert "src/math_ops.py:2:" in search_out


def test_path_traversal_is_blocked(tmp_path: Path):
    runner = WorkspaceToolRunner(tmp_path, confirm_fn=lambda *_: True)

    res_read = runner.execute("read_file", {"path": "../secret.txt"})
    assert "Error:" in res_read and "outside workspace" in res_read

    outside_abs = str(tmp_path.parent / "outside_write.txt")
    res_write = runner.execute("write_file", {"path": outside_abs, "content": "boom"})
    assert "Error:" in res_write and "outside workspace" in res_write
    assert not (tmp_path.parent / "outside_write.txt").exists()


def test_edit_file_uniqueness_and_confirmation_gate(tmp_path: Path):
    target = tmp_path / "app.py"
    target.write_text("x = 1\nx = 1\n", encoding="utf-8")

    previews: list[tuple[str, str]] = []
    deny_runner = WorkspaceToolRunner(
        tmp_path, confirm_fn=lambda t, p: previews.append((t, p)) or False
    )

    dup_err = deny_runner.execute(
        "edit_file", {"path": "app.py", "search": "x = 1", "replace": "x = 2"}
    )
    assert "multiple" in dup_err

    miss_err = deny_runner.execute(
        "edit_file", {"path": "app.py", "search": "def x(): ...", "replace": "y"}
    )
    assert "read_file" in miss_err

    target.write_text("def val():\n    return 1\n", encoding="utf-8")
    cancelled = deny_runner.execute(
        "edit_file", {"path": "app.py", "search": "return 1", "replace": "return 2"}
    )
    assert "Cancelled" in cancelled
    assert "return 1" in target.read_text(encoding="utf-8")
    assert (
        len(previews) == 1
        and "-    return 1" in previews[0][1]
        and "+    return 2" in previews[0][1]
    )

    allow_runner = WorkspaceToolRunner(tmp_path, confirm_fn=lambda *_: True)
    applied = allow_runner.execute(
        "edit_file", {"path": "app.py", "search": "return 1", "replace": "return 2"}
    )
    assert "Updated" in applied
    assert "return 2" in target.read_text(encoding="utf-8")

    # Line-range edit using start_line / end_line from read_file line numbers
    target.write_text("line1\nline2\nline3\n", encoding="utf-8")
    ranged = allow_runner.execute(
        "edit_file",
        {
            "path": "app.py",
            "search": None,
            "start_line": 2,
            "end_line": 2,
            "replace": "line2_fixed",
        },
    )
    assert "Updated" in ranged
    assert target.read_text(encoding="utf-8") == "line1\nline2_fixed\nline3\n"


def test_run_command_respects_confirmation_and_cwd(tmp_path: Path):
    deny_runner = WorkspaceToolRunner(tmp_path, confirm_fn=lambda *_: False)
    denied = deny_runner.execute("run_command", {"command": "python -c \"print('ran')\""})
    assert "Cancelled" in denied

    allow_runner = WorkspaceToolRunner(tmp_path, confirm_fn=lambda *_: True)
    ok = allow_runner.execute(
        "run_command", {"command": 'python -c "import pathlib; print(pathlib.Path.cwd().name)"'}
    )
    assert "exit_code=0" in ok
    assert tmp_path.name in ok


def test_edit_file_recovers_from_small_model_mistakes(tmp_path: Path):
    # Mistakes measured with Qwen2.5-Coder-1.5B on the coding-agent eval
    target = tmp_path / "ops.py"
    src = "def clamp(x, lo, hi):\n    return min(hi, max(lo, x + 1))\n"
    runner = WorkspaceToolRunner(tmp_path, confirm_fn=lambda *_: True)

    # line-range replacement without indentation keeps the original indentation
    target.write_text(src, encoding="utf-8")
    out = runner.execute(
        "edit_file",
        {"path": "ops.py", "start_line": 2, "end_line": 2, "replace": "return min(hi, max(lo, x))"},
    )
    assert "Updated" in out
    assert target.read_text(encoding="utf-8").endswith("\n    return min(hi, max(lo, x))\n")

    # wrong search text plus a line range: refused, file untouched (intent is unclear)
    target.write_text(src, encoding="utf-8")
    out = runner.execute(
        "edit_file",
        {
            "path": "ops.py",
            "search": "key:value",
            "start_line": 2,
            "end_line": 2,
            "replace": "key:value",
        },
    )
    assert "not found" in out and target.read_text(encoding="utf-8") == src

    # search that only differs in indentation still matches its one location
    target.write_text(src, encoding="utf-8")
    out = runner.execute(
        "edit_file",
        {"path": "ops.py", "search": "return min(hi, max(lo, x + 1))  ", "replace": "return x"},
    )
    assert "Updated" in out
    assert target.read_text(encoding="utf-8") == "def clamp(x, lo, hi):\n    return x\n"

    # a search that is nowhere near: the error shows the closest real lines with numbers
    target.write_text(src, encoding="utf-8")
    err = runner.execute(
        "edit_file", {"path": "ops.py", "search": "return min(hi, lo)", "replace": "y"}
    )
    assert "not found" in err and "2:     return min(hi, max(lo, x + 1))" in err
    assert "start_line" in err and target.read_text(encoding="utf-8") == src
