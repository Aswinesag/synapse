"""Tests for symbol-level dependency chain extraction (synapse.symbols)."""
from pathlib import Path

from synapse.graph import build_dependency_graph
from synapse.symbols import extract_symbol_chain


def test_symbol_extraction_pulls_only_used_defs_and_transitive_helpers(tmp_path: Path) -> None:
    (tmp_path / "utils.py").write_text(
        "import math\n"
        "USED_CONST = 10\n"
        "UNUSED_CONST = 999\n"
        "\n"
        "def _private_helper(x):\n"
        "    return x + USED_CONST\n"
        "\n"
        "@staticmethod\n"
        "def _unused_helper():\n"
        "    return UNUSED_CONST\n"
        "\n"
        "def public_used(x):\n"
        "    return math.sqrt(_private_helper(x))\n"
        "\n"
        "def public_unused():\n"
        "    return _unused_helper()\n",
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text(
        "from utils import public_used\n"
        "\n"
        "def run():\n"
        "    return public_used(5)\n",
        encoding="utf-8",
    )

    graph = build_dependency_graph(tmp_path)
    chain = extract_symbol_chain(graph, tmp_path / "main.py", max_depth=2)
    by_name = {item.file.name: item for item in chain.items}

    assert set(by_name) == {"main.py", "utils.py"}
    # Target file (depth 0) stays intact
    assert "def run():" in by_name["main.py"].source

    utils_src = by_name["utils.py"].source
    assert "import math" in utils_src
    assert "USED_CONST = 10" in utils_src
    assert "def _private_helper(x):" in utils_src
    assert "def public_used(x):" in utils_src
    assert "public_unused" not in utils_src
    assert "_unused_helper" not in utils_src
    assert "UNUSED_CONST" not in utils_src


def test_symbol_extraction_across_reexports_skips_unused_submodules(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "from .impl import UsedClass\n"
        "from .other import UnusedClass\n",
        encoding="utf-8",
    )
    (pkg / "impl.py").write_text(
        "class UsedClass:\n"
        "    def ok(self):\n"
        "        return 1\n"
        "\n"
        "def extra_unused():\n"
        "    return 2\n",
        encoding="utf-8",
    )
    (pkg / "other.py").write_text(
        "class UnusedClass:\n"
        "    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text("from pkg import UsedClass\n", encoding="utf-8")

    graph = build_dependency_graph(tmp_path)
    chain = extract_symbol_chain(graph, tmp_path / "main.py", max_depth=2)
    files = [item.file.relative_to(tmp_path).as_posix() for item in chain.items]

    assert "pkg/impl.py" in files
    assert "pkg/other.py" not in files

    impl_item = next(i for i in chain.items if i.file.name == "impl.py")
    assert "class UsedClass:" in impl_item.source
    assert "extra_unused" not in impl_item.source


def test_symbol_extraction_tracks_cross_file_calls_only_from_used_symbols(tmp_path: Path) -> None:
    (tmp_path / "needed_dep.py").write_text("def a(): return 1\ndef b(): return 2\n", encoding="utf-8")
    (tmp_path / "dead_dep.py").write_text("def c(): return 3\n", encoding="utf-8")
    (tmp_path / "mid.py").write_text(
        "from needed_dep import a\n"
        "from dead_dep import c\n"
        "\n"
        "def used_fn():\n"
        "    return a()\n"
        "\n"
        "def unused_fn():\n"
        "    return c()\n",
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text("from mid import used_fn\n", encoding="utf-8")

    graph = build_dependency_graph(tmp_path)
    chain = extract_symbol_chain(graph, tmp_path / "main.py", max_depth=3)
    names = [item.file.name for item in chain.items]
    assert "needed_dep.py" in names
    assert "dead_dep.py" not in names

    needed_src = next(i for i in chain.items if i.file.name == "needed_dep.py").source
    assert "def a():" in needed_src
    assert "def b():" not in needed_src


def test_symbol_extraction_module_attribute_access_slices_target(tmp_path: Path) -> None:
    (tmp_path / "helpers.py").write_text(
        "def one(): return 1\n"
        "def two(): return 2\n",
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text(
        "import helpers\n"
        "\n"
        "def run():\n"
        "    return helpers.one()\n",
        encoding="utf-8",
    )

    graph = build_dependency_graph(tmp_path)
    chain = extract_symbol_chain(graph, tmp_path / "main.py", max_depth=2)
    helpers_src = next(i for i in chain.items if i.file.name == "helpers.py").source
    assert "def one():" in helpers_src
    assert "def two():" not in helpers_src
