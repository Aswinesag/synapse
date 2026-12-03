"""
synapse.tokens
==============

Phase 4: Token counting + budget engine.

Responsible for:
  1. Counting tokens for extracted source (via tiktoken when available,
     falling back to a documented approximation when it isn't — e.g. on
     networks that block tiktoken's encoding-file download).
  2. Optionally stripping comments/docstrings/blank lines from source
     before counting, to reduce token bloat without changing code semantics.
  3. Producing a per-file + total token report for a DependencyChain
     (Phase 3), flagging when the chain exceeds a budget.
"""

from __future__ import annotations

import ast
import io
import tokenize
from dataclasses import dataclass, field
from pathlib import Path

from synapse.chain import DependencyChain
from synapse.parser import read_python_source

TOKEN_ENCODING_NAME = "cl100k_base"

# Fallback heuristic when tiktoken's encoding file can't be fetched (e.g. the
# openaipublic.blob.core.windows.net download is blocked by a firewall/proxy —
# this is common in corporate environments, not just sandboxes). This ratio is
# OpenAI's own documented rule of thumb (~4 chars/token for English/code text),
# NOT a precise substitute — every approximate count is labeled as such so
# users don't mistake it for an exact budget guarantee.
APPROX_CHARS_PER_TOKEN = 4.0

_encoder_cache: dict[str, object | None] = {}
_encoder_load_attempted = False


def _get_encoder():
    """
    Attempt to load the tiktoken encoder ONCE per process, caching the result
    (including failure) so we don't retry a slow/blocked network call on
    every single file in a large repo.
    """
    global _encoder_load_attempted

    if _encoder_load_attempted:
        return _encoder_cache.get(TOKEN_ENCODING_NAME)

    _encoder_load_attempted = True
    try:
        import tiktoken

        encoder = tiktoken.get_encoding(TOKEN_ENCODING_NAME)
        _encoder_cache[TOKEN_ENCODING_NAME] = encoder
        return encoder
    except Exception:
        # Covers: tiktoken not installed, network blocked fetching the BPE
        # file, corrupted cache, or any other load failure. All of these
        # should degrade gracefully, not crash the whole CLI.
        _encoder_cache[TOKEN_ENCODING_NAME] = None
        return None


@dataclass
class TokenCount:
    count: int
    exact: bool  # False if this came from the approximation fallback


def count_tokens(text: str) -> TokenCount:
    """Count tokens in text, exact via tiktoken if available, else approximate."""
    encoder = _get_encoder()
    if encoder is not None:
        return TokenCount(count=len(encoder.encode(text)), exact=True)
    approx = max(1, round(len(text) / APPROX_CHARS_PER_TOKEN)) if text else 0
    return TokenCount(count=approx, exact=False)


def strip_source(
    source: str,
    strip_comments: bool = True,
    strip_docstrings: bool = True,
    strip_blank_lines: bool = True,
) -> str:
    """
    Remove non-semantic bloat from source before token counting.

    Comments and docstrings are handled via DIFFERENT mechanisms deliberately:
      - Comments: stripped via the `tokenize` module, which gives exact
        (line, col) spans for COMMENT tokens. We blank those spans in the
        original text, preserving all other formatting exactly.
      - Docstrings: stripped via `ast`, since they're just string literal
        expression statements — tokenize has no concept of "this string is
        a docstring vs a random string in the code." We find them (first
        statement of Module/ClassDef/FunctionDef bodies, if it's a bare
        string constant) and blank their line ranges.

    Both operate on the ORIGINAL source's line/col positions, not by
    re-serializing via ast.unparse() — unparsing would reformat the entire
    file and could subtly change meaning-adjacent things like string quote
    style, which is more disruptive than necessary for a token-reduction step.
    """
    lines = source.splitlines(keepends=True)

    if strip_comments:
        lines = _blank_comment_spans(source, lines)

    if strip_docstrings:
        lines = _blank_docstring_spans(source, lines)

    result = "".join(lines)

    if strip_blank_lines:
        result = "\n".join(line for line in result.splitlines() if line.strip() != "")

    return result


def _blank_comment_spans(source: str, lines: list[str]) -> list[str]:
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError):
        return lines  # if tokenizing fails, leave source untouched rather than corrupt it

    lines = lines.copy()
    for tok in tokens:
        if tok.type == tokenize.COMMENT:
            start_line, start_col = tok.start
            end_line, end_col = tok.end
            idx = start_line - 1
            if start_line == end_line:
                line = lines[idx]
                lines[idx] = line[:start_col].rstrip() + line[end_col:]
            # Comments are always single-line in Python's tokenizer, so no
            # multi-line case exists here — unlike strings/docstrings below.
    return lines


def _slice_utf8_prefix(line: str, byte_offset: int) -> str:
    return line.encode("utf-8")[:byte_offset].decode("utf-8", errors="ignore")


def _slice_utf8_suffix(line: str, byte_offset: int) -> str:
    return line.encode("utf-8")[byte_offset:].decode("utf-8", errors="ignore")


def _blank_docstring_spans(source: str, lines: list[str]) -> list[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return lines

    lines = lines.copy()
    docstring_owners: list[ast.AST] = [tree]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            docstring_owners.append(node)

    for owner in docstring_owners:
        body = getattr(owner, "body", None)
        if not body:
            continue
        first = body[0]
        is_docstring = (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        )
        if not is_docstring:
            continue
        start_line = first.lineno
        end_line = getattr(first, "end_lineno", start_line) or start_line
        start_idx = start_line - 1
        end_idx = end_line - 1
        if not (0 <= start_idx < len(lines) and 0 <= end_idx < len(lines)):
            continue

        col_offset = getattr(first, "col_offset", 0)
        end_col_offset = getattr(first, "end_col_offset", None)

        if start_line == end_line and end_col_offset is not None:
            line = lines[start_idx]
            prefix = _slice_utf8_prefix(line, col_offset)
            suffix = _slice_utf8_suffix(line, end_col_offset)
            if prefix.strip() == "" and suffix.strip() == "":
                lines[start_idx] = ""
            else:
                # Preserve surrounding code on single-line definitions (e.g. `def f(): """doc"""; return 1`).
                if suffix.lstrip().startswith(";"):
                    suffix = suffix.lstrip()[1:]
                lines[start_idx] = prefix.rstrip(" ") + (" " + suffix.lstrip(" ") if suffix.strip() else suffix)
            continue

        prefix = _slice_utf8_prefix(lines[start_idx], col_offset)
        lines[start_idx] = "" if prefix.strip() == "" else prefix.rstrip() + "\n"
        for line_no in range(start_line + 1, end_line):
            idx = line_no - 1
            lines[idx] = ""
        if end_col_offset is not None:
            suffix = _slice_utf8_suffix(lines[end_idx], end_col_offset)
            lines[end_idx] = "" if suffix.strip() == "" else suffix
        else:
            lines[end_idx] = ""
    return lines


@dataclass
class FileTokenInfo:
    file: Path
    raw_tokens: TokenCount
    stripped_tokens: TokenCount
    depth: int
    stripped_source: str = ""


@dataclass
class ChainTokenReport:
    target: Path
    files: list[FileTokenInfo] = field(default_factory=list)
    budget: int | None = None

    @property
    def total_raw(self) -> int:
        return sum(f.raw_tokens.count for f in self.files)

    @property
    def total_stripped(self) -> int:
        return sum(f.stripped_tokens.count for f in self.files)

    @property
    def any_approximate(self) -> bool:
        return any(not f.raw_tokens.exact for f in self.files)

    @property
    def over_budget(self) -> bool:
        if self.budget is None:
            return False
        return self.total_stripped > self.budget


def compute_sources_tokens(
    target: Path,
    entries: list[tuple[Path, int, str]],
    budget: int | None = None,
    strip_comments: bool = True,
    strip_docstrings: bool = True,
    strip_blank_lines: bool = True,
) -> ChainTokenReport:
    """Compute raw and stripped token counts for pre-loaded `(file, depth, source)` entries."""
    report = ChainTokenReport(target=target, budget=budget)

    for file_path, depth, source in entries:
        raw = count_tokens(source)
        stripped_source = strip_source(
            source,
            strip_comments=strip_comments,
            strip_docstrings=strip_docstrings,
            strip_blank_lines=strip_blank_lines,
        )
        stripped = count_tokens(stripped_source)

        report.files.append(
            FileTokenInfo(
                file=file_path,
                raw_tokens=raw,
                stripped_tokens=stripped,
                depth=depth,
                stripped_source=stripped_source,
            )
        )

    return report


def compute_chain_tokens(
    chain: DependencyChain,
    budget: int | None = None,
    strip_comments: bool = True,
    strip_docstrings: bool = True,
    strip_blank_lines: bool = True,
) -> ChainTokenReport:
    """
    Compute raw and stripped token counts for every file in a DependencyChain.

    Reads files fresh from disk here (not reusing Phase 1's already-parsed
    AST) because token counting needs the literal source TEXT, and stripping
    needs to produce a modified text too — the AST from parse_file() doesn't
    retain enough to reconstruct stripped source cheaply.
    """
    entries: list[tuple[Path, int, str]] = []
    for node in chain.nodes:
        try:
            source = read_python_source(node.file)
        except (OSError, UnicodeDecodeError, SyntaxError, LookupError):
            continue  # unreadable file: skip rather than crash the whole report
        entries.append((node.file, node.depth, source))

    return compute_sources_tokens(
        chain.target,
        entries,
        budget=budget,
        strip_comments=strip_comments,
        strip_docstrings=strip_docstrings,
        strip_blank_lines=strip_blank_lines,
    )
