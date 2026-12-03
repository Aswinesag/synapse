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
