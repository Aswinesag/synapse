"""Tests for synapse.tokens."""
from pathlib import Path

import synapse.tokens as tokens_mod
from synapse.chain import extract_chain
from synapse.graph import build_dependency_graph
from synapse.tokens import compute_chain_tokens, count_tokens, strip_source


def test_strip_source_removes_comments_docstrings_and_blank_lines() -> None:
    src = (
        '"""Module doc."""\n'
        "\n"
        "# leading comment\n"
        "def fn():\n"
        '    """Function doc."""\n'
        "    x = 1  # inline\n"
        "\n"
        "    return x\n"
    )
    stripped = strip_source(src)
    assert "Module doc" not in stripped
    assert "Function doc" not in stripped
    assert "leading comment" not in stripped
    assert "inline" not in stripped
    assert "def fn():" in stripped
    assert "return x" in stripped
    assert all(line.strip() != "" for line in stripped.splitlines())


def test_count_tokens_fallback_when_encoder_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(tokens_mod, "_encoder_load_attempted", True)
    monkeypatch.setattr(tokens_mod, "_encoder_cache", {tokens_mod.TOKEN_ENCODING_NAME: None})

    res = count_tokens("abcd" * 5)
    assert res.exact is False
    assert res.count == 5

    empty = count_tokens("")
    assert empty.exact is False
    assert empty.count == 0


def test_compute_chain_tokens_budget_flag(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(tokens_mod, "_encoder_load_attempted", True)
    monkeypatch.setattr(tokens_mod, "_encoder_cache", {tokens_mod.TOKEN_ENCODING_NAME: None})

    (tmp_path / "main.py").write_text("x = " + "1 + " * 40 + "1\n", encoding="utf-8")
    graph = build_dependency_graph(tmp_path)
    chain = extract_chain(graph, tmp_path / "main.py", max_depth=1)

    over = compute_chain_tokens(chain, budget=5)
    assert over.over_budget is True
    assert over.any_approximate is True

    under = compute_chain_tokens(chain, budget=10_000)
    assert under.over_budget is False


def test_strip_source_handles_syntax_error_without_crashing() -> None:
    broken = "def broken(:\n    pass\n"
    assert strip_source(broken) == "def broken(:\n    pass"


def test_strip_source_preserves_one_line_function_with_docstring() -> None:
    src = 'def foo(): """doc"""; return 1\n'
    stripped = strip_source(src)
    assert "def foo():" in stripped
    assert "return 1" in stripped
    assert "doc" not in stripped


def test_strip_source_trims_trailing_whitespace_after_comment_removal() -> None:
    src = "x = 1    # inline comment\n"
    stripped = strip_source(src)
    assert stripped == "x = 1"


def test_compute_chain_tokens_reads_bom_and_latin1_cookie(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(tokens_mod, "_encoder_load_attempted", True)
    monkeypatch.setattr(tokens_mod, "_encoder_cache", {tokens_mod.TOKEN_ENCODING_NAME: None})

    bom_file = tmp_path / "bom.py"
    bom_file.write_bytes(b"\xef\xbb\xbfimport latin\n")
    latin_file = tmp_path / "latin.py"
    latin_file.write_bytes(b"# -*- coding: latin-1 -*-\n# caf\xe9\nVAL = 1\n")

    graph = build_dependency_graph(tmp_path)
    chain = extract_chain(graph, bom_file, max_depth=1)
    report = compute_chain_tokens(chain)
    assert len(report.files) == 2


def test_compute_chain_tokens_retains_stripped_source(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(tokens_mod, "_encoder_load_attempted", True)
    monkeypatch.setattr(tokens_mod, "_encoder_cache", {tokens_mod.TOKEN_ENCODING_NAME: None})

    (tmp_path / "main.py").write_text("# comment\nx = 1\n", encoding="utf-8")
    graph = build_dependency_graph(tmp_path)
    chain = extract_chain(graph, tmp_path / "main.py", max_depth=1)
    report = compute_chain_tokens(chain)
    assert report.files[0].stripped_source == "x = 1"
