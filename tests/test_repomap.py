import tempfile
from pathlib import Path

from mini_infer.repomap import build_repo_map, estimate_tokens, extract_file_skeleton


def test_extract_file_skeleton():
    sample_code = '''"""Sample module docstring."""

from typing import Optional

CONSTANT_VAL = 42

class DemoService:
    """Service class for demo purposes."""

    def __init__(self, host: str, port: int = 8080) -> None:
        self.host = host
        self.port = port

    def run(self, timeout: Optional[float] = 5.0) -> bool:
        """Run the service loop."""
        return True

    def _private_helper(self) -> None:
        pass


def global_compute(x: int, y: int = 10) -> int:
    """Compute something."""
    return x + y
'''

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(sample_code)
        temp_path = Path(f.name)

    try:
        # Public skeleton
        skel = extract_file_skeleton(temp_path, include_docstrings=True, include_private=False)
        assert "class DemoService:" in skel
        assert "def __init__(self, host: str, port: int = 8080) -> None: ..." in skel
        assert "def run(self, timeout: Optional[float] = 5.0) -> bool: ..." in skel
        assert "def global_compute(x: int, y: int = 10) -> int: ..." in skel
        assert "_private_helper" not in skel
        assert "Sample module docstring." in skel
    finally:
        temp_path.unlink(missing_ok=True)


def test_build_repo_map_budget_and_filtering():
    with tempfile.TemporaryDirectory() as tmp_dir:
        root = Path(tmp_dir)

        # File 1 in main
        (root / "main.py").write_text(
            "class MainApp:\n    def start(self) -> None: pass\n", encoding="utf-8"
        )

        # File 2 in subfolder
        sub = root / "pkg"
        sub.mkdir()
        (sub / "util.py").write_text(
            "def helper(data: list[str]) -> int:\n    return len(data)\n", encoding="utf-8"
        )

        # Ignored folder
        ignored = root / ".venv" / "lib"
        ignored.mkdir(parents=True)
        (ignored / "vendor.py").write_text("def vendor_func(): pass\n", encoding="utf-8")

        # Build repo map
        map_out = build_repo_map(root, max_tokens=1000)

        assert "main.py" in map_out
        assert "class MainApp:" in map_out
        assert "util.py" in map_out
        assert "def helper(data: list[str]) -> int: ..." in map_out
        assert "vendor_func" not in map_out
        assert estimate_tokens(map_out) <= 1000


def test_extract_multilang_skeletons(tmp_path: Path):
    ts_file = tmp_path / "service.ts"
    ts_file.write_text(
        "export interface UserSpec { id: string; }\n"
        "export class AuthClient {\n"
        "  verify(token: string): boolean {\n"
        "    const secretBody = true;\n"
        "    return secretBody;\n"
        "  }\n"
        "}\n"
        "export async function fetchUser(id: string): Promise<UserSpec> {\n"
        "  return { id };\n"
        "}\n",
        encoding="utf-8",
    )
    rs_file = tmp_path / "lib.rs"
    rs_file.write_text(
        "pub struct Engine {\n    pub blocks: usize,\n}\n"
        "pub trait Stepper {\n    fn step(&mut self);\n}\n"
        "pub fn run_loop(steps: usize) -> usize {\n"
        "    let internal_var = steps * 2;\n"
        "    internal_var\n"
        "}\n",
        encoding="utf-8",
    )
    go_file = tmp_path / "server.go"
    go_file.write_text(
        "package main\n"
        "type Server struct {\n    Port int\n}\n"
        "func (s *Server) Start(addr string) error {\n"
        "    hiddenImpl := addr\n"
        "    _ = hiddenImpl\n"
        "    return nil\n"
        "}\n",
        encoding="utf-8",
    )
    cpp_file = tmp_path / "kv.hpp"
    cpp_file.write_text(
        "class PagedPool {\npublic:\n    int allocate(int n);\n};\n"
        "int free_blocks(int count) {\n    int secret_cpp = count;\n    return secret_cpp;\n}\n",
        encoding="utf-8",
    )

    ts_skel = extract_file_skeleton(ts_file)
    assert "export interface UserSpec" in ts_skel
    assert "export class AuthClient" in ts_skel
    assert "export async function fetchUser" in ts_skel
    assert "secretBody" not in ts_skel

    rs_skel = extract_file_skeleton(rs_file)
    assert "pub struct Engine" in rs_skel
    assert "pub trait Stepper" in rs_skel
    assert "pub fn run_loop(steps: usize) -> usize" in rs_skel
    assert "internal_var" not in rs_skel

    go_skel = extract_file_skeleton(go_file)
    assert "type Server struct" in go_skel
    assert "func (s *Server) Start(addr string) error" in go_skel
    assert "hiddenImpl" not in go_skel

    cpp_skel = extract_file_skeleton(cpp_file)
    assert "class PagedPool" in cpp_skel
    assert "int free_blocks(int count)" in cpp_skel
    assert "secret_cpp" not in cpp_skel


def test_build_repo_map_fences_and_binary_skip(tmp_path: Path):
    (tmp_path / "app.ts").write_text("export function boot(): void {}\n", encoding="utf-8")
    (tmp_path / "main.rs").write_text("pub fn main() {}\n", encoding="utf-8")
    (tmp_path / "worker.go").write_text("func Run() {}\n", encoding="utf-8")
    (tmp_path / "corrupt.ts").write_bytes(b"export function bad()\x00\xff\xfe")

    map_out = build_repo_map(tmp_path, max_tokens=1000)
    assert "```ts\n" in map_out
    assert "```rust\n" in map_out
    assert "```go\n" in map_out
    assert "corrupt.ts" not in map_out
    assert estimate_tokens(map_out) <= 1000

