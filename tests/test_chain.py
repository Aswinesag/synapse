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
