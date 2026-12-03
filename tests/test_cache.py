"""Tests for synapse.cache."""
import os
from pathlib import Path

from synapse.cache import build_dependency_graph_cached


def test_cache_hits_touched_misses_and_dropped(tmp_path: Path) -> None:
    a = tmp_path / "a.py"
    b = tmp_path / "b.py"
    a.write_text("import b\n", encoding="utf-8")
    b.write_text("VAL = 1\n", encoding="utf-8")

    # Cold run: all misses, .gitignore created
    g1, s1 = build_dependency_graph_cached(tmp_path)
    assert len(g1.nodes) == 2
    assert (s1.hits, s1.touched, s1.misses, s1.dropped) == (0, 0, 2, 0)
    assert s1.gitignore_updated is True
    assert ".synapse/" in (tmp_path / ".gitignore").read_text(encoding="utf-8")

    # Warm run: all hits, .gitignore not updated again
    _, s2 = build_dependency_graph_cached(tmp_path)
    assert (s2.hits, s2.touched, s2.misses, s2.dropped) == (2, 0, 0, 0)
    assert s2.gitignore_updated is False

    # Touch b.py without content change -> touched=1
    stat = b.stat()
    os.utime(b, (stat.st_atime, stat.st_mtime + 10))
    _, s3 = build_dependency_graph_cached(tmp_path)
    assert (s3.hits, s3.touched, s3.misses, s3.dropped) == (1, 1, 0, 0)

    # Modify a.py and delete b.py -> miss=1, dropped=1
    a.write_text("VAL = 2\n", encoding="utf-8")
    b.unlink()
    _, s4 = build_dependency_graph_cached(tmp_path)
    assert (s4.hits, s4.touched, s4.misses, s4.dropped) == (0, 0, 1, 1)


def test_corrupted_cache_recovers_cleanly(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / ".synapse").mkdir()
    (tmp_path / ".synapse" / "cache.json").write_text("{not valid json", encoding="utf-8")

    graph, stats = build_dependency_graph_cached(tmp_path)
    assert len(graph.nodes) == 1
    assert stats.misses == 1


def test_cache_uses_schema_version_and_posix_keys(tmp_path: Path) -> None:
    import json

    sub = tmp_path / "pkg"
    sub.mkdir()
    (sub / "mod.py").write_text("x = 1\n", encoding="utf-8")

    build_dependency_graph_cached(tmp_path)
    raw = json.loads((tmp_path / ".synapse" / "cache.json").read_text(encoding="utf-8"))
    assert raw["schema_version"] == 2
    assert "pkg/mod.py" in raw["entries"]
    assert "pkg\\mod.py" not in raw["entries"]


def test_cache_invalidates_incompatible_or_unversioned_schema(tmp_path: Path) -> None:
    import json

    f = tmp_path / "a.py"
    f.write_text("x = 1\n", encoding="utf-8")
    mt = f.stat().st_mtime
    (tmp_path / ".synapse").mkdir()
    # Unversioned legacy/incompatible payload that previously raised TypeError on extra_field
    (tmp_path / ".synapse" / "cache.json").write_text(
        json.dumps(
            {
                "a.py": {
                    "mtime": mt,
                    "symbol_map": {
                        "path": "a.py",
                        "imports": [
                            {
                                "module": "x",
                                "names": [],
                                "alias": None,
                                "lineno": 1,
                                "is_relative": False,
                                "level": 0,
                                "extra_field": 1,
                            }
                        ],
                        "definitions": [],
                        "parse_error": None,
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    graph, stats = build_dependency_graph_cached(tmp_path)
    assert len(graph.nodes) == 1
    assert stats.misses == 1


def test_warm_cache_skips_disk_rewrite_when_unchanged(tmp_path: Path, monkeypatch) -> None:
    import synapse.cache as cache_mod

    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    build_dependency_graph_cached(tmp_path)

    save_calls = 0
    orig_save = cache_mod._save_raw_cache

    def counted_save(*args, **kwargs):
        nonlocal save_calls
        save_calls += 1
        return orig_save(*args, **kwargs)

    monkeypatch.setattr(cache_mod, "_save_raw_cache", counted_save)
    _, stats = build_dependency_graph_cached(tmp_path)
    assert stats.hits == 1
    assert save_calls == 0
