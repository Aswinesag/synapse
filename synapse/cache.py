"""
synapse.cache
=============

Phase 6: Caching layer.

Caches per-file PARSED SYMBOL MAPS (the expensive AST work from Phase 1),
keyed by content hash, invalidated via a two-tier check:
  1. mtime unchanged -> trust cache immediately, no hashing.
  2. mtime changed -> hash the file; if the hash still matches, this was a
     touch/checkout with no real content change, so reuse the cached parse
     (and refresh the stored mtime so tier 1 is fast again next run).
  3. hash differs (or no cache entry exists) -> real change, re-parse.

Edge resolution (Phase 2's assemble_graph) is NEVER cached — it's cheap
(dictionary lookups, no I/O) and always re-run in full so it can never go
stale independently of the symbol maps it depends on.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from synapse.graph import DependencyGraph, assemble_graph, discover_python_files
from synapse.parser import DefinitionRecord, FileSymbolMap, ImportRecord, parse_file

CACHE_DIRNAME = ".synapse"
CACHE_FILENAME = "cache.json"
CACHE_SCHEMA_VERSION = 2


@dataclass
class CacheStats:
    hits: int = 0       # reused from cache without re-parsing
    touched: int = 0    # mtime changed but content hash matched (reused, mtime refreshed)
    misses: int = 0     # actually re-parsed (new file or real content change)
    dropped: int = 0    # was in old cache, no longer exists on disk
    gitignore_updated: bool = False  # True if .gitignore was just created/modified this run


def _cache_path(root: Path) -> Path:
    return root / CACHE_DIRNAME / CACHE_FILENAME


def _hash_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _serialize_symbol_map(fsm: FileSymbolMap, root: Path) -> dict:
    return {
        "path": fsm.path.relative_to(root).as_posix(),
        "imports": [asdict(i) for i in fsm.imports],
        "definitions": [asdict(d) for d in fsm.definitions],
        "parse_error": fsm.parse_error,
        "all_exports": fsm.all_exports,
        "has_code": fsm.has_code,
    }


def _deserialize_symbol_map(data: dict, root: Path) -> FileSymbolMap:
    return FileSymbolMap(
        path=root / data["path"],
        imports=[ImportRecord(**i) for i in data["imports"]],
        definitions=[DefinitionRecord(**d) for d in data["definitions"]],
        parse_error=data["parse_error"],
        all_exports=data.get("all_exports"),
        has_code=data.get("has_code", True),
    )


def _load_raw_cache(root: Path) -> dict:
    path = _cache_path(root)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        # Corrupted cache file should never crash the tool — just treat as empty.
        return {}
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != CACHE_SCHEMA_VERSION
        or not isinstance(data.get("entries"), dict)
    ):
        return {}
    return data["entries"]


def _save_raw_cache(root: Path, entries: dict) -> None:
    path = _cache_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {"schema_version": CACHE_SCHEMA_VERSION, "entries": entries},
        separators=(",", ":"),
    )
    tmp_fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".cache_", suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(payload)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_or_parse_files(
    root: Path, files: list[Path]
) -> tuple[dict[Path, FileSymbolMap], CacheStats, dict]:
    """
    For each file, either reuse a cached parse or parse fresh, per the
    two-tier mtime/hash invalidation strategy described above.

    Returns (nodes, stats, new_cache_entries) — new_cache_entries is the
    dict to persist via _save_raw_cache after this call.
    """
    old_cache = _load_raw_cache(root)
    new_cache: dict = {}
    nodes: dict[Path, FileSymbolMap] = {}
    stats = CacheStats()

    current_relpaths = {f.relative_to(root).as_posix() for f in files}
    stats.dropped = sum(1 for k in old_cache if k not in current_relpaths)

    for f in files:
        relpath = f.relative_to(root).as_posix()
        try:
            current_mtime = f.stat().st_mtime
        except OSError:
            # File vanished between discovery and stat (rare race) — parse
            # will fail cleanly via parse_file's own error handling.
            current_mtime = None

        cached_entry = old_cache.get(relpath)

        if isinstance(cached_entry, dict) and cached_entry.get("mtime") == current_mtime:
            # Tier 1: mtime unchanged, trust cache without hashing.
            try:
                nodes[f] = _deserialize_symbol_map(cached_entry["symbol_map"], root)
                new_cache[relpath] = cached_entry
                stats.hits += 1
                continue
            except (KeyError, TypeError, ValueError):
                pass

        current_hash = _hash_file(f)

        if isinstance(cached_entry, dict) and cached_entry.get("hash") == current_hash:
            # Tier 2: mtime changed but content identical (touch/checkout).
            # Reuse the parse, but refresh mtime so next run hits tier 1 again.
            try:
                nodes[f] = _deserialize_symbol_map(cached_entry["symbol_map"], root)
                new_cache[relpath] = {**cached_entry, "mtime": current_mtime}
                stats.touched += 1
                continue
            except (KeyError, TypeError, ValueError):
                pass

        # Tier 3: real miss — new file or actual content change.
        symbol_map = parse_file(f)
        nodes[f] = symbol_map
        new_cache[relpath] = {
            "mtime": current_mtime,
            "hash": current_hash,
            "symbol_map": _serialize_symbol_map(symbol_map, root),
        }
        stats.misses += 1

    return nodes, stats, new_cache


GITIGNORE_ENTRY = ".synapse/"
_GITIGNORE_ALREADY_PRESENT_VARIANTS = {".synapse/", ".synapse"}


def ensure_gitignore_entry(root: Path) -> bool:
    """
    Ensure `.synapse/` is listed in the repo's .gitignore so the cache
    directory (which can grow large — it stores full parsed AST data per
    file) never gets accidentally committed.

    Returns True if the file was created or modified, False if the entry
    was already present (so the caller can decide whether to notify the
    user — this should only be announced the first time, not every run).

    Design decision: we check for BOTH ".synapse/" and ".synapse" as
    already-present variants, since a user or another tool might have
    added either form manually — duplicating the entry would be noisy
    and pointless.
    """
    gitignore_path = root / ".gitignore"

    if not gitignore_path.exists():
        gitignore_path.write_text(GITIGNORE_ENTRY + "\n", encoding="utf-8")
        return True

    try:
        content = gitignore_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False  # don't risk corrupting a .gitignore we can't safely read

    existing_lines = {line.strip() for line in content.splitlines()}
    if existing_lines & _GITIGNORE_ALREADY_PRESENT_VARIANTS:
        return False  # already covered, nothing to do

    separator = "" if content.endswith("\n") or content == "" else "\n"
    gitignore_path.write_text(content + separator + GITIGNORE_ENTRY + "\n", encoding="utf-8")
    return True


def build_dependency_graph_cached(root: str | Path) -> tuple[DependencyGraph, CacheStats]:
    """
    Cache-aware equivalent of graph.build_dependency_graph(). Parses only
    changed files, reuses cached parses for everything else, then always
    re-derives the full edge graph fresh (cheap, see module docstring).
    """
    root = Path(root).resolve()
    files = discover_python_files(root)
    nodes, stats, new_cache = load_or_parse_files(root, files)
    if stats.misses or stats.touched or stats.dropped or not _cache_path(root).exists():
        _save_raw_cache(root, new_cache)
    stats.gitignore_updated = ensure_gitignore_entry(root)
    graph = assemble_graph(root, files, nodes)
    return graph, stats
