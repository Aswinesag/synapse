"""Tests for synapse.parser."""
from pathlib import Path

from synapse.parser import parse_file

FIXTURES = Path(__file__).resolve().parent.parent / "test_fixtures"


def test_parse_imports_and_definitions_with_nested_context() -> None:
    smap = parse_file(FIXTURES / "sample_with_methods.py")
    assert smap.parse_error is None

    imports = {(i.module, tuple(i.names), i.alias, i.is_relative, i.level) for i in smap.imports}
    assert ("", ("utils",), None, True, 1) in imports
    assert ("core", ("helpers",), "h", True, 2) in imports
    assert ("numpy", (), "np", False, 0) in imports

    defs = {(d.name, d.kind, d.parent) for d in smap.definitions}
    assert ("Foo", "class", None) in defs
    assert ("bar", "method", "Foo") in defs
    assert ("inner", "function", None) in defs
    assert ("baz", "method", "Foo") in defs
    assert ("Nested", "class", "Foo") in defs
    assert ("method", "method", "Nested") in defs
    assert ("top_level_async", "async_function", None) in defs


def test_parse_syntax_error_records_parse_error() -> None:
    smap = parse_file(FIXTURES / "broken.py")
    assert smap.parse_error is not None
    assert smap.parse_error.startswith("syntax_error:")
    assert smap.imports == []
    assert smap.definitions == []


def test_parse_missing_file_records_read_error(tmp_path: Path) -> None:
    smap = parse_file(tmp_path / "does_not_exist.py")
    assert smap.parse_error is not None
    assert smap.parse_error.startswith("read_error:")


def test_parse_lazy_and_conditional_imports(tmp_path: Path) -> None:
    f = tmp_path / "lazy.py"
    f.write_text(
        "def fn():\n"
        "    import json\n"
        "try:\n"
        "    import orjson\n"
        "except ImportError:\n"
        "    pass\n",
        encoding="utf-8",
    )
    smap = parse_file(f)
    assert smap.parse_error is None
    modules = {i.module for i in smap.imports}
    assert modules == {"json", "orjson"}


def test_parse_utf8_bom_file(tmp_path: Path) -> None:
    f = tmp_path / "with_bom.py"
    f.write_bytes(b"\xef\xbb\xbfimport os\n\ndef greet():\n    return 'hi'\n")
    smap = parse_file(f)
    assert smap.parse_error is None
    assert [i.module for i in smap.imports] == ["os"]
    assert [d.name for d in smap.definitions] == ["greet"]


def test_parse_pep263_coding_cookie_latin1(tmp_path: Path) -> None:
    f = tmp_path / "latin1.py"
    f.write_bytes(b"# -*- coding: latin-1 -*-\n# caf\xe9\nimport sys\n")
    smap = parse_file(f)
    assert smap.parse_error is None
    assert [i.module for i in smap.imports] == ["sys"]
