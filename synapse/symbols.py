"""
synapse.symbols
===============

Symbol-level dependency chain extraction.

Given a DependencyGraph and target file, traces which specific top-level
definitions (functions, classes, constants, imports) are actually referenced
across local dependencies, and slices dependency files down to just those
definitions plus their transitive intra-file dependencies.
"""

from __future__ import annotations

import ast
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from synapse.chain import _external_modules_for
from synapse.graph import DependencyGraph, Edge
from synapse.parser import read_python_source


@dataclass
class SymbolItem:
    """A single file (full or symbol-sliced) in a SymbolChain."""

    file: Path
    depth: int
    source: str
    symbols: list[str] = field(default_factory=list)
    is_full_file: bool = True
    reached_via: list[str] = field(default_factory=list)
    external_deps: list[str] = field(default_factory=list)


@dataclass
class SymbolChain:
    """Surgical symbol-level extraction result for one target file."""

    target: Path
    max_depth: int
    items: list[SymbolItem] = field(default_factory=list)
    truncated: bool = False


@dataclass
class _TopLevelStmt:
    index: int
    start_line: int
    end_line: int
    bound_names: set[str]
    referenced_names: set[str]


@dataclass
class _ParsedModule:
    source: str
    lines: list[str]
    tree: ast.Module | None
    stmts: list[_TopLevelStmt]
    name_to_stmts: dict[str, list[int]]


def _collect_target_names(target: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.update(_collect_target_names(elt))
    elif isinstance(target, ast.Starred):
        names.update(_collect_target_names(target.value))
    return names


def _collect_referenced_names(node: ast.AST) -> set[str]:
    refs: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
            refs.add(child.id)
    return refs


def _statement_bound_names(stmt: ast.stmt) -> set[str]:
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {stmt.name}
    if isinstance(stmt, ast.Assign):
        bound: set[str] = set()
        for t in stmt.targets:
            bound.update(_collect_target_names(t))
        return bound
    if isinstance(stmt, (ast.AnnAssign, ast.AugAssign)) and isinstance(stmt.target, ast.Name):
        return {stmt.target.id}
    if isinstance(stmt, ast.Import):
        return {alias.asname or alias.name.split(".")[0] for alias in stmt.names}
    if isinstance(stmt, ast.ImportFrom):
        return {alias.asname or alias.name for alias in stmt.names if alias.name != "*"}
    return set()


def _parse_module(file_path: Path) -> _ParsedModule | None:
    try:
        source = read_python_source(file_path)
    except (OSError, UnicodeDecodeError, SyntaxError, LookupError):
        return None
    lines = source.splitlines(keepends=True)
    try:
        tree = ast.parse(source, filename=str(file_path))
    except SyntaxError:
        return _ParsedModule(source=source, lines=lines, tree=None, stmts=[], name_to_stmts={})

    stmts: list[_TopLevelStmt] = []
    name_to_stmts: dict[str, list[int]] = {}
    for idx, stmt in enumerate(tree.body):
        decs = getattr(stmt, "decorator_list", [])
        start_line = min([stmt.lineno] + [d.lineno for d in decs])
        end_line = getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno
        bound = _statement_bound_names(stmt)
        refs = _collect_referenced_names(stmt) - bound
        stmts.append(
            _TopLevelStmt(
                index=idx,
                start_line=start_line,
                end_line=end_line,
                bound_names=bound,
                referenced_names=refs,
            )
        )
        for name in bound:
            name_to_stmts.setdefault(name, []).append(idx)

    return _ParsedModule(
        source=source,
        lines=lines,
        tree=tree,
        stmts=stmts,
        name_to_stmts=name_to_stmts,
    )


def _attr_chain(node: ast.AST) -> list[str] | None:
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


def _module_attrs_used(tree: ast.Module | None, binding_parts: list[str]) -> tuple[set[str], bool]:
    """
    Find attribute names accessed on a bound module (e.g. `helpers.one` -> `{"one"}`).
    Returns `(attrs, needs_full_file)`. Falls back to full file if the module object
    is passed as a bare value or no specific attribute accesses are detected.
    """
    if tree is None or not binding_parts:
        return set(), True

    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent

    attrs: set[str] = set()
    root_name = binding_parts[0]
    depth = len(binding_parts)

    for node in ast.walk(tree):
        if not (isinstance(node, ast.Name) and node.id == root_name and isinstance(node.ctx, ast.Load)):
            continue
        cur: ast.AST = node
        matched = True
        for expected in binding_parts[1:]:
            parent = parents.get(id(cur))
            if isinstance(parent, ast.Attribute) and parent.value is cur and parent.attr == expected:
                cur = parent
            else:
                matched = False
                break
        if not matched:
            continue
        outer = parents.get(id(cur))
        if isinstance(outer, ast.Attribute) and outer.value is cur:
            attrs.add(outer.attr)
        elif depth == 1 and isinstance(outer, ast.Import):
            continue
        else:
            # Module object referenced directly without `.attr` (e.g. passed to a function).
            return set(), True

    if not attrs:
        return set(), True
    return attrs, False


def _select_statement_indices(
    parsed: _ParsedModule,
    requested: set[str],
    is_init: bool,
) -> tuple[list[int], bool]:
    """Return `(sorted_stmt_indices, fallback_full_file)`."""
    if parsed.tree is None:
        return [], True

    selected: set[int] = set()
    queue: deque[str] = deque(sorted(requested))
    visited_names: set[str] = set()

    while queue:
        sym = queue.popleft()
        if sym in visited_names:
            continue
        visited_names.add(sym)

        indices = parsed.name_to_stmts.get(sym)
        if not indices:
            if sym in requested and not is_init:
                return [], True
            continue

        for idx in indices:
            if idx in selected:
                continue
            selected.add(idx)
            for ref in parsed.stmts[idx].referenced_names:
                if ref in parsed.name_to_stmts and ref not in visited_names:
                    queue.append(ref)

    return sorted(selected), False


def _edge_requested_symbols(
    edge: Edge,
    from_parsed: _ParsedModule | None,
    graph: DependencyGraph,
) -> tuple[set[str], bool]:
    """Determine `(requested_names, needs_full_file)` for a local Edge."""
    if "*" in edge.imported_names:
        return set(), True

    if edge.imported_names:
        # Check if an imported name is itself a submodule (e.g. `from pkg import mod`).
        target_is_module = (
            edge.to_file is not None
            and from_parsed is not None
            and any(name == edge.to_file.stem or edge.to_file.name == "__init__.py" for name in edge.imported_names)
        )
        # If `from pkg import mod` resolved directly to `pkg/mod.py`, inspect `mod.<attr>`.
        if (
            edge.to_file is not None
            and edge.to_file.name != "__init__.py"
            and len(edge.imported_names) == 1
            and edge.imported_names[0] == edge.to_file.stem
        ):
            sym_map = graph.nodes.get(edge.from_file)
            alias = edge.imported_names[0]
            if sym_map is not None:
                for imp in sym_map.imports:
                    if imp.lineno == edge.lineno and imp.names == edge.imported_names and imp.alias:
                        alias = imp.alias
                        break
            attrs, full = _module_attrs_used(from_parsed.tree if from_parsed else None, [alias])
            if not full:
                return attrs, False
            return set(), True
        return set(edge.imported_names), False

    # Whole-module import (`import helpers` or `import pkg.helpers as h`)
    sym_map = graph.nodes.get(edge.from_file)
    binding_parts: list[str] = []
    if sym_map is not None:
        for imp in sym_map.imports:
            if imp.lineno == edge.lineno and not imp.names:
                binding_parts = [imp.alias] if imp.alias else imp.module.split(".")
                break
    if not binding_parts and edge.module_name:
        binding_parts = edge.module_name.split(".")
    return _module_attrs_used(from_parsed.tree if from_parsed else None, binding_parts)


def _render_sliced_source(parsed: _ParsedModule, indices: list[int]) -> str:
    if not indices:
        return ""
    chunks: list[str] = []
    for idx in indices:
        stmt = parsed.stmts[idx]
        chunk = "".join(parsed.lines[stmt.start_line - 1 : stmt.end_line]).rstrip("\r\n")
        chunks.append(chunk)
    return "\n".join(chunks)


def extract_symbol_chain(
    graph: DependencyGraph,
    target: str | Path,
    max_depth: int = 2,
    include_type_checking: bool = True,
) -> SymbolChain:
    """
    Extract a symbol-sliced dependency chain outward from `target` up to `max_depth`.

    Target (`depth == 0`) is always kept intact. Dependency files (`depth >= 1`) are
    sliced to only the top-level definitions/imports referenced (transitively) by
    importing modules, falling back to full-file when dynamic usage prevents slicing.
    """
    target = Path(target).resolve()
    if target not in graph.nodes:
        raise ValueError(f"Target file not found in graph: {target}")

    parsed_cache: dict[Path, _ParsedModule | None] = {}

    def get_parsed(path: Path) -> _ParsedModule | None:
        if path not in parsed_cache:
            parsed_cache[path] = _parse_module(path)
        return parsed_cache[path]

    depths: dict[Path, int] = {target: 0}
    full_flags: dict[Path, bool] = {target: True}
    needed_syms: dict[Path, set[str]] = {target: set()}
    reached_via_map: dict[Path, list[str]] = {target: []}
    order: list[Path] = [target]

    queue: deque[tuple[Path, int]] = deque([(target, 0)])
    processed_states: dict[Path, tuple[bool, frozenset[str]]] = {}
    truncated = False

    while queue:
        current, depth = queue.popleft()
        cur_full = full_flags.get(current, False)
        cur_syms = frozenset(needed_syms.get(current, set()))
        state = (cur_full, cur_syms)
        if processed_states.get(current) == state:
            continue
        processed_states[current] = state

        cur_parsed = get_parsed(current)
        if cur_full or cur_parsed is None or cur_parsed.tree is None:
            active_line_ranges: list[tuple[int, int]] | None = None
        else:
            sel_indices, fallback_full = _select_statement_indices(
                cur_parsed, set(cur_syms), is_init=(current.name == "__init__.py")
            )
            if fallback_full:
                full_flags[current] = True
                active_line_ranges = None
            else:
                active_line_ranges = [
                    (cur_parsed.stmts[i].start_line, cur_parsed.stmts[i].end_line)
                    for i in sel_indices
                ]

        for edge in graph.edges_from(current):
            if edge.is_external or edge.to_file is None:
                continue
            if not include_type_checking and edge.is_type_checking:
                continue
            if active_line_ranges is not None and not any(
                lo <= edge.lineno <= hi for lo, hi in active_line_ranges
            ):
                continue

            if depth >= max_depth:
                truncated = True
                continue

            next_file = edge.to_file
            next_depth = depth + 1
            req_syms, req_full = _edge_requested_symbols(edge, cur_parsed, graph)

            is_new = next_file not in depths
            if is_new:
                depths[next_file] = next_depth
                order.append(next_file)
                reached_via_map[next_file] = []
                full_flags[next_file] = req_full
                needed_syms[next_file] = set(req_syms)
            else:
                if next_depth < depths[next_file]:
                    depths[next_file] = next_depth
                if req_full:
                    full_flags[next_file] = True
                needed_syms.setdefault(next_file, set()).update(req_syms)

            for name in edge.imported_names:
                if name not in reached_via_map[next_file]:
                    reached_via_map[next_file].append(name)

            next_state = (full_flags[next_file], frozenset(needed_syms[next_file]))
            if processed_states.get(next_file) != next_state:
                queue.append((next_file, depths[next_file]))

    items: list[SymbolItem] = []
    for f in order:
        parsed = get_parsed(f)
        if parsed is None:
            continue
        is_full = full_flags.get(f, True)
        syms = sorted(needed_syms.get(f, set()))
        if is_full or parsed.tree is None:
            src = parsed.source
            actual_full = True
            used_names: list[str] = []
        else:
            sel_indices, fallback_full = _select_statement_indices(
                parsed, set(syms), is_init=(f.name == "__init__.py")
            )
            if fallback_full:
                src = parsed.source
                actual_full = True
                used_names = []
            else:
                src = _render_sliced_source(parsed, sel_indices)
                if not src.strip() and f.name == "__init__.py":
                    continue
                actual_full = False
                used_names = sorted(
                    {n for i in sel_indices for n in parsed.stmts[i].bound_names}
                )

        items.append(
            SymbolItem(
                file=f,
                depth=depths[f],
                source=src,
                symbols=used_names,
                is_full_file=actual_full,
                reached_via=reached_via_map.get(f, []),
                external_deps=_external_modules_for(
                    graph, f, include_type_checking=include_type_checking
                ),
            )
        )

    return SymbolChain(target=target, max_depth=max_depth, items=items, truncated=truncated)
