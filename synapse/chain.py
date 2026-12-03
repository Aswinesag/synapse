"""
synapse.chain
=============

Phase 3: Surgical dependency chain extraction.

Given a target file and a depth budget, traverse the DependencyGraph
(built in Phase 2) outward via import edges to find exactly the set of
files that are ACTUALLY relevant to understanding/modifying the target —
as opposed to naively including "everything in the same folder," which
is the generic approach this tool exists to avoid.

This module does NOT compute tokens (Phase 4) and does NOT format output
for the CLI (Phase 5). It only produces an ordered, deduplicated chain.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from synapse.graph import DependencyGraph


@dataclass
class ChainNode:
    """A single file in the extracted chain, annotated with how it got there."""

    file: Path
    depth: int                     # shortest distance from the target (0 = target itself)
    reached_via: list[str]         # imported symbol names that pulled this file in
    external_deps: list[str]       # third-party/stdlib modules this file itself imports


@dataclass
class DependencyChain:
    """The full surgical extraction result for one target file."""

    target: Path
    max_depth: int
    nodes: list[ChainNode] = field(default_factory=list)  # ordered by depth, then discovery order
    truncated: bool = False        # True if depth budget cut off further-reachable files

    @property
    def files(self) -> list[Path]:
        return [n.file for n in self.nodes]


def extract_chain(
    graph: DependencyGraph,
    target: str | Path,
    max_depth: int = 2,
    include_type_checking: bool = True,
) -> DependencyChain:
    """
    BFS outward from `target` along LOCAL import edges only, up to max_depth.

    Design decisions worth flagging explicitly:

    - We track shortest depth per file via a `visited: dict[Path, int]`
      (file -> depth first reached), not a plain set. This matters because
      in a real repo, a file can be reachable both directly (depth 1) and
      through a longer chain (depth 3, via some other file). We want the
      shortest path to decide whether it's in-budget — a set alone can't
      tell us that once a node is marked "seen."

    - `reached_via` accumulates ACROSS multiple edges to the same file.
      If two different files at the same BFS layer both import from the
      same target file, we want both reasons recorded, not just the first
      one found — otherwise the output silently loses information about
      why a file is included.

    - External deps are recorded PER FILE in the chain (not traversed into),
      so the final chain output tells you not just "these are the local
      files" but also "and here's what non-local things they touch" —
      useful context for the LLM without bloating the actual pack.
    """
    target = Path(target).resolve()

    if target not in graph.nodes:
        raise ValueError(f"Target file not found in graph: {target}")

    visited: dict[Path, int] = {target: 0}
    reached_via_map: dict[Path, list[str]] = {target: []}
    order: list[Path] = [target]  # preserves BFS discovery order for stable output

    queue: deque[tuple[Path, int]] = deque([(target, 0)])
    truncated = False

    while queue:
        current, depth = queue.popleft()

        if depth >= max_depth:
            # We won't expand further from this node, but if it HAS further
            # local edges we didn't explore, flag truncation so the caller
            # knows the chain may be incomplete (not silently partial).
            if any(
                not e.is_external
                and e.to_file is not None
                and (include_type_checking or not e.is_type_checking)
                for e in graph.edges_from(current)
            ):
                truncated = True
            continue

        for edge in graph.edges_from(current):
            if edge.is_external or edge.to_file is None:
                continue  # external deps don't get traversed; recorded separately below
            if not include_type_checking and edge.is_type_checking:
                continue

            next_file = edge.to_file
            next_depth = depth + 1

            if next_file not in visited or next_depth < visited[next_file]:
                # First time seeing it, OR found a shorter path to it than before.
                is_new = next_file not in visited
                visited[next_file] = next_depth
                if is_new:
                    order.append(next_file)
                    reached_via_map[next_file] = []
                queue.append((next_file, next_depth))

            # Record the reason regardless of whether depth improved —
            # multiple import paths to the same file are all valid context.
            reached_via_map.setdefault(next_file, [])
            for name in edge.imported_names:
                if name not in reached_via_map[next_file]:
                    reached_via_map[next_file].append(name)

    nodes: list[ChainNode] = []
    for f in order:
        nodes.append(
            ChainNode(
                file=f,
                depth=visited[f],
                reached_via=reached_via_map.get(f, []),
                external_deps=_external_modules_for(graph, f, include_type_checking=include_type_checking),
            )
        )

    return DependencyChain(target=target, max_depth=max_depth, nodes=nodes, truncated=truncated)


def _external_modules_for(
    graph: DependencyGraph, file_path: Path, include_type_checking: bool = True
) -> list[str]:
    """Collect the distinct external (non-local) module names a file imports."""
    seen: list[str] = []
    for edge in graph.edges_from(file_path):
        if not include_type_checking and edge.is_type_checking:
            continue
        if edge.is_external and edge.module_name and edge.module_name not in seen:
            seen.append(edge.module_name)
    return seen
