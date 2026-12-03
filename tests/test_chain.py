"""Tests for synapse.chain."""
from pathlib import Path

import pytest

from synapse.chain import extract_chain
from synapse.graph import build_dependency_graph

DEMO_REPO = Path(__file__).resolve().parent.parent / "test_fixtures" / "demo_repo"


def test_extract_chain_depth_and_truncation() -> None:
    graph = build_dependency_graph(DEMO_REPO)
    main = (DEMO_REPO / "main.py").resolve()

    chain_d1 = extract_chain(graph, main, max_depth=1)
    assert [f.relative_to(DEMO_REPO).as_posix() for f in chain_d1.files] == [
        "main.py",
        "pkg/sub/service.py",
    ]
    assert chain_d1.truncated is True

    chain_d3 = extract_chain(graph, main, max_depth=3)
    assert [f.relative_to(DEMO_REPO).as_posix() for f in chain_d3.files] == [
        "main.py",
        "pkg/sub/service.py",
        "pkg/sub/core.py",
        "pkg/utils.py",
    ]
    assert chain_d3.truncated is False
    service_node = chain_d3.nodes[1]
    assert service_node.external_deps == ["requests"]


def test_extract_chain_handles_circular_imports(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("import b\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("import a\n", encoding="utf-8")

    graph = build_dependency_graph(tmp_path)
    chain = extract_chain(graph, tmp_path / "a.py", max_depth=5)
    assert [n.file.name for n in chain.nodes] == ["a.py", "b.py"]
    assert chain.truncated is False


def test_extract_chain_missing_target_raises(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    graph = build_dependency_graph(tmp_path)
    with pytest.raises(ValueError, match="Target file not found"):
        extract_chain(graph, tmp_path / "missing.py")


def test_external_deps_excludes_same_line_local_import(tmp_path: Path) -> None:
    (tmp_path / "local_mod.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "main.py").write_text("import local_mod, requests\n", encoding="utf-8")

    graph = build_dependency_graph(tmp_path)
    chain = extract_chain(graph, tmp_path / "main.py", max_depth=1)
    assert chain.nodes[0].external_deps == ["requests"]


def test_external_deps_relative_namespace_import_not_empty_string(tmp_path: Path) -> None:
    pkg = tmp_path / "nspkg"
    pkg.mkdir()
    (pkg / "a.py").write_text("from . import missing\n", encoding="utf-8")

    graph = build_dependency_graph(tmp_path)
    chain = extract_chain(graph, pkg / "a.py", max_depth=1)
    assert "" not in chain.nodes[0].external_deps
    assert chain.nodes[0].external_deps == [".missing"]


def test_reexport_through_init_resolved_at_depth_one(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from .impl import Used\nfrom .other import Unused\n", encoding="utf-8")
    (pkg / "impl.py").write_text("class Used:\n    pass\n", encoding="utf-8")
    (pkg / "other.py").write_text("class Unused:\n    pass\n", encoding="utf-8")
    (tmp_path / "main.py").write_text("from pkg import Used\n", encoding="utf-8")

    graph = build_dependency_graph(tmp_path)
    chain_d1 = extract_chain(graph, tmp_path / "main.py", max_depth=1)
    files_d1 = [n.file.relative_to(tmp_path).as_posix() for n in chain_d1.nodes]
    assert "pkg/impl.py" in files_d1
    assert "pkg/other.py" not in files_d1


def test_star_import_resolves_all_exports(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from .a import foo\n__all__ = ['foo']\n", encoding="utf-8")
    (pkg / "a.py").write_text("def foo(): return 1\n", encoding="utf-8")
    (pkg / "b.py").write_text("def bar(): return 2\n", encoding="utf-8")
    (tmp_path / "main.py").write_text("from pkg import *\n", encoding="utf-8")

    graph = build_dependency_graph(tmp_path)
    chain_d1 = extract_chain(graph, tmp_path / "main.py", max_depth=1)
    files_d1 = [n.file.relative_to(tmp_path).as_posix() for n in chain_d1.nodes]
    assert "pkg/a.py" in files_d1
    assert "pkg/b.py" not in files_d1


def test_extract_chain_can_exclude_type_checking_imports(tmp_path: Path) -> None:
    (tmp_path / "types_mod.py").write_text("class Heavy: pass\n", encoding="utf-8")
    (tmp_path / "runtime_mod.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "main.py").write_text(
        "from typing import TYPE_CHECKING\n"
        "import runtime_mod\n"
        "if TYPE_CHECKING:\n"
        "    import mypy_extensions\n"
        "    from types_mod import Heavy\n",
        encoding="utf-8",
    )

    graph = build_dependency_graph(tmp_path)
    included = extract_chain(graph, tmp_path / "main.py", max_depth=2, include_type_checking=True)
    assert [n.file.name for n in included.nodes] == ["main.py", "runtime_mod.py", "types_mod.py"]
    assert "mypy_extensions" in included.nodes[0].external_deps

    excluded = extract_chain(graph, tmp_path / "main.py", max_depth=2, include_type_checking=False)
    assert [n.file.name for n in excluded.nodes] == ["main.py", "runtime_mod.py"]
    assert "mypy_extensions" not in excluded.nodes[0].external_deps
