"""
synapse.graph
=============

Phase 2: Repo-wide dependency graph.

Responsible for:
  1. Discovering all .py files in a repo (respecting ignore rules).
  2. Building a "dotted module path -> file path" index, mirroring how
     Python's own import system would resolve names, based on directory
     structure.
  3. Resolving each file's ImportRecords (from Phase 1) against that index
     to produce actual file-to-file edges — distinguishing LOCAL deps
     (resolved to a real file in this repo) from EXTERNAL deps (stdlib/
     third-party, which we can't and don't want to trace into).

This module does NOT do chain extraction (Phase 3) or token counting
(Phase 4). It only produces the graph structure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from synapse.parser import FileSymbolMap, ImportRecord, parse_file

DEFAULT_IGNORE_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "env",
    "node_modules", ".mypy_cache", ".pytest_cache",
    "build", "dist", ".tox", ".synapse",
}


@dataclass
class Edge:
    """A single resolved (or unresolved) dependency edge from one file."""

    from_file: Path
    to_file: Path | None       # None if this import could not be resolved locally (external)
    imported_names: list[str]  # symbols imported, e.g. ["helpers"] or [] for whole-module import
    is_external: bool          # True = stdlib/third-party, not traced further
    lineno: int
    module_name: str = ""      # normalized import target for diagnostics (e.g. "requests", ".missing")


@dataclass
class DependencyGraph:
    """Full repo graph: every parsed file + every resolved/unresolved edge."""

    root: Path
    nodes: dict[Path, FileSymbolMap] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    module_index: dict[str, Path] = field(default_factory=dict)

    def edges_from(self, file_path: Path) -> list[Edge]:
        return [e for e in self.edges if e.from_file == file_path]

    def edges_to(self, file_path: Path) -> list[Edge]:
        return [e for e in self.edges if e.to_file == file_path]


def discover_python_files(root: str | Path, ignore_dirs: set[str] | None = None) -> list[Path]:
    """
    Recursively find all .py files under root, skipping known noise directories.

    Design decision: we prune ignored directories DURING the walk (not filter
    after), because walking into a real .venv can mean tens of thousands of
    files — pruning early is a meaningful performance difference on real repos,
    not just a style choice.
    """
    root = Path(root).resolve()
    ignore = ignore_dirs if ignore_dirs is not None else DEFAULT_IGNORE_DIRS
    results: list[Path] = []
    visited_dirs: set[Path] = {root}

    def walk(dir_path: Path) -> None:
        try:
            entries = list(dir_path.iterdir())
        except OSError:
            return
        for entry in entries:
            if entry.is_dir():
                if entry.name in ignore:
                    continue
                try:
                    resolved_dir = entry.resolve()
                except OSError:
                    continue
                if resolved_dir in visited_dirs:
                    continue
                visited_dirs.add(resolved_dir)
                walk(entry)
            elif entry.is_file() and entry.suffix == ".py":
                results.append(entry)

    walk(root)
    return sorted(results)


def _file_to_module_path(file_path: Path, root: Path) -> str:
    """
    Convert a file path to its dotted module path relative to root.

    e.g. root/pkg/sub/mod.py         -> "pkg.sub.mod"
         root/pkg/sub/__init__.py    -> "pkg.sub"        (package itself, not "pkg.sub.__init__")
         root/standalone.py          -> "standalone"

    This mirrors how Python's import system treats __init__.py as the
    package's own namespace rather than a submodule.
    """
    rel = file_path.relative_to(root)
    parts = list(rel.parts)
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][:-3]  # strip ".py"
    return ".".join(parts)


def build_module_index(root: Path, files: list[Path]) -> dict[str, Path]:
    """Map every discoverable dotted module path -> its file path."""
    index: dict[str, Path] = {}
    for f in files:
        module_path = _file_to_module_path(f, root)
        if module_path:  # skip the pathological empty case
            index[module_path] = f
    return index


def _importing_file_package(file_path: Path, root: Path) -> list[str]:
    """
    Get the package path (as list of parts) that `file_path` resides in,
    used as the anchor for resolving relative imports.

    If file_path is itself a package's __init__.py, its own package IS
    its directory. Otherwise, its package is its parent directory.
    """
    rel = file_path.relative_to(root)
    parts = list(rel.parts)
    if parts[-1] == "__init__.py":
        return parts[:-1]
    return parts[:-1]  # drop filename, keep containing directory chain


def _resolve_relative_import(
    file_path: Path, imp: ImportRecord, root: Path
) -> str | None:
    """
    Resolve a relative import (level > 0) to an absolute dotted module path,
    anchored at the importing file's package.

    level=1 ("from . import x")   -> anchor at the file's own package
    level=2 ("from .. import x")  -> anchor one package up
    etc.

    Returns None if the relative import climbs above the repo root
    (which means it's resolving outside what we can see — e.g. importing
    from an installed package that happens to sit above root, or a
    malformed relative import).
    """
    package_parts = _importing_file_package(file_path, root)

    # level=1 means "current package" -> climb 0 extra levels from package_parts
    climb = imp.level - 1
    if climb > len(package_parts):
        return None
    anchor_parts = package_parts[: len(package_parts) - climb] if climb else package_parts

    if imp.module:
        anchor_parts = anchor_parts + imp.module.split(".")

    return ".".join(anchor_parts) if anchor_parts else None


def _resolve_import(
    file_path: Path, imp: ImportRecord, root: Path, module_index: dict[str, Path]
) -> Path | None:
    """
    Resolve a single ImportRecord to a local file path, or None if it's
    external (not found in this repo's module index).

    Resolution order per import, mirroring Python's OWN precedence:
      1. For `from X import Y` style, Y is checked as a submodule of X FIRST
         (e.g. `from pkg import utils` where pkg/utils.py exists) — this is
         what Python's import system actually does: it tries to import
         X.Y as a module before falling back to "Y is an attribute defined
         inside X's __init__.py".
      2. Only if no submodule match exists do we fall back to the bare
         module/package path itself (covers `import pkg.sub` with no
         `import ... from`, or re-exported names living in __init__.py
         that we can't further resolve at this phase).

    Bug history: an earlier version checked the bare module path FIRST,
    which meant `from . import core` (a submodule) incorrectly resolved
    to the package's __init__.py instead of core.py. Order matters here.
    """
    if imp.is_relative:
        dotted = _resolve_relative_import(file_path, imp, root)
        if dotted is None:
            return None
        submodule_candidates = [f"{dotted}.{name}" if dotted else name for name in imp.names]
        candidates = submodule_candidates + [dotted]
    else:
        submodule_candidates = [
            f"{imp.module}.{name}" if imp.module else name for name in imp.names
        ]
        candidates = submodule_candidates + [imp.module]

    for candidate in candidates:
        if candidate in module_index:
            return module_index[candidate]
    return None


def _format_import_module(imp: ImportRecord) -> str:
    """Return a non-empty module identifier for an ImportRecord."""
    if not imp.is_relative:
        return imp.module
    prefix = "." * imp.level
    if imp.module:
        return f"{prefix}{imp.module}"
    if imp.names:
        return f"{prefix}{imp.names[0]}"
    return prefix


def assemble_graph(root: Path, files: list[Path], nodes: dict[Path, FileSymbolMap]) -> DependencyGraph:
    """
    Build a DependencyGraph from an ALREADY-PARSED set of files.

    Split out from build_dependency_graph() so that Phase 6's caching layer
    can supply a mix of freshly-parsed and cache-loaded FileSymbolMaps here
    without duplicating the module-index/edge-resolution logic. This is the
    "cheap" half of graph construction — no filesystem reads or AST work,
    just dictionary lookups against the module index — which is precisely
    why it's safe to always re-run this in full even when parsing was
    skipped for most files via cache.
    """
    module_index = build_module_index(root, files)
    graph = DependencyGraph(root=root, module_index=module_index, nodes=dict(nodes))

    for f in files:
        symbol_map = nodes[f]
        if symbol_map.parse_error:
            continue  # can't extract edges from a file that failed to parse

        for imp in symbol_map.imports:
            resolved = _resolve_import(f, imp, root, module_index)
            graph.edges.append(
                Edge(
                    from_file=f,
                    to_file=resolved,
                    imported_names=list(imp.names),
                    is_external=resolved is None,
                    lineno=imp.lineno,
                    module_name=_format_import_module(imp),
                )
            )

    return graph


def build_dependency_graph(root: str | Path) -> DependencyGraph:
    """
    Entry point for Phase 2: parse every file in the repo and resolve
    every import into a graph edge (local or external).

    This always parses fresh (no cache) — see synapse.cache for the
    cache-aware equivalent used by the CLI by default.
    """
    root = Path(root).resolve()
    files = discover_python_files(root)
    nodes = {f: parse_file(f) for f in files}
    return assemble_graph(root, files, nodes)

