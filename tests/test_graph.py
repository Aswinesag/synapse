"""Tests for synapse.graph."""
from pathlib import Path

from synapse.graph import build_dependency_graph, discover_python_files

DEMO_REPO = Path(__file__).resolve().parent.parent / "test_fixtures" / "demo_repo"


def test_discover_skips_ignored_dirs(tmp_path: Path) -> None:
    (tmp_path / "ok.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "ignored.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "cached.py").write_text("z = 3\n", encoding="utf-8")

    files = discover_python_files(tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in files] == ["ok.py"]


def test_demo_repo_graph_resolves_local_and_external_edges() -> None:
    graph = build_dependency_graph(DEMO_REPO)
    service = (DEMO_REPO / "pkg" / "sub" / "service.py").resolve()
    core = (DEMO_REPO / "pkg" / "sub" / "core.py").resolve()
    utils = (DEMO_REPO / "pkg" / "utils.py").resolve()
    main = (DEMO_REPO / "main.py").resolve()

    assert main in graph.nodes
    assert service in graph.nodes

    # `from . import core` should resolve to core.py, NOT pkg/sub/__init__.py
    service_local_targets = {e.to_file for e in graph.edges_from(service) if not e.is_external}
    assert service_local_targets == {core}

    # `import requests` should be external
    service_ext = [e for e in graph.edges_from(service) if e.is_external]
    assert len(service_ext) == 1

    # `from ..utils import helper` in core.py resolves to pkg/utils.py
    core_local_targets = {e.to_file for e in graph.edges_from(core) if not e.is_external}
    assert core_local_targets == {utils}


def test_discover_handles_directory_loop(tmp_path: Path, monkeypatch) -> None:
    """Simulated symlink/junction loop pointing back to an ancestor dir must not infinite-recurse."""
    sub = tmp_path / "sub"
    sub.mkdir()
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (sub / "b.py").write_text("y = 2\n", encoding="utf-8")
    loop = sub / "loop"
    loop.mkdir()

    orig_resolve = Path.resolve
    orig_iterdir = Path.iterdir

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self == loop:
            return orig_resolve(tmp_path, strict=strict)
        return orig_resolve(self, strict=strict)

    def fake_iterdir(self: Path):
        if self == loop:
            return orig_iterdir(tmp_path)
        return orig_iterdir(self)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    monkeypatch.setattr(Path, "iterdir", fake_iterdir)
    files = discover_python_files(tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in files] == ["a.py", "sub/b.py"]
