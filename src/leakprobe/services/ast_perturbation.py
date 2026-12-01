"""
Complexity-Preserving Sub-Token Identifier Perturbation Engine (`ASTPerturbationService`).

Operationalizes two foundational principles from our reference literature:
  1. *Stability of Complexity* (Chen et al., 2025, §4.3.4): Var(Psi(x) - Psi(x_tilde)) = 0,
     ensuring perturbed code twins preserve exact McCabe cyclomatic complexity so score
     shifts reflect memorization rather than algorithmic difficulty changes.
  2. *Sub-Token User-Defined Identifier Perturbation* (Yang et al., ISSTA 2026, §2.5.1):
     Perturbs ~20%-25% of user-defined variable/identifier sub-tokens while preserving
     keywords, built-ins, imports, attribute accesses, keyword-argument labels, comments,
     string literals, and control-flow structure.

Supports Python (via `ast` + `tokenize` coordinate rewriting) as well as Java and C/C++
(via a comment/string-aware lexical scanner with invariant McCabe complexity verification).
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import io
import keyword
import re
import textwrap
import tokenize
import warnings
from typing import Optional, Sequence

from leakprobe.domain.entities import BenchmarkSample, PerturbedSamplePair
from leakprobe.persistence.repository import LeakageRepository

# Curated sub-token synonym table for natural, semantics-preserving identifier rewrites
_SUBTOKEN_SYNONYMS: dict[str, str] = {
    "val": "item",
    "value": "element",
    "values": "elements",
    "item": "entry",
    "items": "entries",
    "elem": "member",
    "elements": "members",
    "num": "scalar",
    "nums": "scalars",
    "number": "quantity",
    "numbers": "quantities",
    "cnt": "tally",
    "count": "tally",
    "counter": "tracker",
    "total": "aggregate",
    "sum": "accum",
    "idx": "pos",
    "index": "offset",
    "indices": "offsets",
    "pos": "cursor",
    "left": "low",
    "right": "high",
    "lo": "left_bound",
    "hi": "right_bound",
    "start": "begin",
    "end": "finish",
    "mid": "pivot",
    "res": "outcome",
    "result": "outcome",
    "results": "outcomes",
    "ans": "solution_val",
    "out": "output_buf",
    "output": "produced",
    "ret": "reply",
    "arr": "seq",
    "array": "sequence",
    "lst": "collection",
    "data": "payload",
    "buf": "buffer",
    "temp": "scratch",
    "tmp": "scratch",
    "cur": "active",
    "curr": "active",
    "current": "active",
    "prev": "prior",
    "next": "succ",
    "node": "vertex",
    "nodes": "vertices",
    "edge": "link",
    "edges": "links",
    "graph": "network",
    "visited": "seen_set",
    "seen": "marked",
    "queue": "frontier",
    "stack": "worklist",
    "row": "r_idx",
    "col": "c_idx",
    "rows": "num_rows",
    "cols": "num_cols",
    "key": "lookup_k",
    "keys": "lookup_keys",
    "field": "slot",
    "name": "identifier",
    "names": "identifiers",
    "msg": "notice",
    "text": "content_str",
    "word": "lexeme",
    "words": "lexemes",
    "line": "row_text",
    "lines": "row_texts",
    "flag": "indicator",
    "found": "matched",
    "best": "optimal",
    "max": "peak",
    "min": "floor",
    "diff": "delta",
    "dist": "span",
    "cost": "weight",
    "dp": "memo_tbl",
    "memo": "cache_tbl",
    "a": "lhs_val",
    "b": "rhs_val",
    "n": "limit_n",
    "m": "limit_m",
    "i": "iter_i",
    "j": "iter_j",
    "k": "iter_k",
    "x": "coord_x",
    "y": "coord_y",
    "s": "text_s",
}

_PYTHON_BUILTINS: frozenset[str] = (
    frozenset(dir(builtins))
    | frozenset(keyword.kwlist)
    | frozenset(getattr(keyword, "softkwlist", []))
    | frozenset({"self", "cls", "__init__", "__call__", "__name__", "__main__", "_"})
)

_C_JAVA_RESERVED: frozenset[str] = frozenset(
    {
        # Java & C/C++ keywords
        "abstract", "assert", "auto", "boolean", "bool", "break", "byte", "case", "catch",
        "char", "class", "const", "continue", "default", "delete", "do", "double", "else",
        "enum", "explicit", "export", "extends", "extern", "false", "final", "finally",
        "float", "for", "friend", "goto", "if", "implements", "import", "inline", "instanceof",
        "int", "interface", "long", "mutable", "namespace", "native", "new", "noexcept",
        "null", "nullptr", "operator", "package", "private", "protected", "public", "register",
        "reinterpret_cast", "return", "short", "signed", "sizeof", "static", "static_cast",
        "strictfp", "struct", "super", "switch", "synchronized", "template", "this", "throw",
        "throws", "transient", "true", "try", "typedef", "typeid", "typename", "union",
        "unsigned", "using", "virtual", "void", "volatile", "wchar_t", "while",
        # Common standard library types & identifiers to never rename
        "String", "Integer", "Long", "Double", "Float", "Boolean", "Character", "Byte",
        "Short", "Object", "Class", "System", "Math", "Arrays", "Collections", "List",
        "ArrayList", "LinkedList", "Map", "HashMap", "TreeMap", "Set", "HashSet", "Queue",
        "Deque", "Optional", "Stream", "Collectors", "StringBuilder", "StringBuffer",
        "Exception", "RuntimeException", "IllegalArgumentException", "IOException",
        "Override", "SuppressWarnings", "Deprecated", "out", "err", "println", "print",
        "printf", "scanf", "cout", "cin", "endl", "std", "vector", "string", "map",
        "unordered_map", "set", "unordered_set", "pair", "make_pair", "size_t", "int64_t",
        "uint64_t", "int32_t", "uint32_t", "malloc", "calloc", "realloc", "free", "memcpy",
        "memset", "strlen", "strcmp", "strcpy", "main", "length", "size", "append", "add",
        "get", "put", "remove", "contains", "equals", "hashCode", "toString", "valueOf",
    }
)

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\b)|\d+")


def _try_parse_python(code: str) -> Optional[ast.AST]:
    """Attempt to parse Python code directly or after dedenting indented bodies."""
    if not code or not code.strip():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for candidate in (code, textwrap.dedent(code)):
            try:
                return ast.parse(candidate)
            except SyntaxError:
                continue
    return None


def _strip_comments_and_strings_lexical(code: str) -> str:
    """
    Replace string/char literals and comments in C/Java/Python fragments with spaces.

    Ensures control-flow complexity counting on non-AST fragments is never tricked
    by keywords like `if` or `while` appearing inside string literals or comments.
    """
    pattern = re.compile(
        r'//.*?$|/\*[\s\S]*?\*/|#.*?$|"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        re.MULTILINE,
    )
    return pattern.sub(lambda m: " " * len(m.group(0)), code)


def compute_cyclomatic_complexity(code: str, language: str = "python") -> float:
    """
    Compute McCabe Cyclomatic Complexity Psi(x) = 1 + decision_points(x).

    Uses exact Python AST traversal when `language == 'python'` and the snippet parses;
    otherwise uses a comment-and-string-masked lexical branch counter supporting
    Java, C/C++, and partial code patches.
    """
    if not code or not code.strip():
        return 1.0

    lang = language.strip().lower()
    if lang == "python":
        tree = _try_parse_python(code)
        if tree is not None:
            decisions = 0
            for node in ast.walk(tree):
                if isinstance(
                    node,
                    (
                        ast.If,
                        ast.IfExp,
                        ast.For,
                        ast.AsyncFor,
                        ast.While,
                        ast.ExceptHandler,
                    ),
                ):
                    decisions += 1
                elif isinstance(node, ast.comprehension):
                    decisions += 1 + len(node.ifs)
                elif isinstance(node, ast.BoolOp):
                    decisions += max(0, len(node.values) - 1)
                elif node.__class__.__name__ == "match_case":
                    decisions += 1
            return float(1 + decisions)

    cleaned = _strip_comments_and_strings_lexical(code)
    branch_kw = re.findall(
        r"\b(?:if|elif|for|while|case|catch|except|and|or)\b",
        cleaned,
    )
    branch_ops = re.findall(r"&&|\|\||\?", cleaned)
    return float(1 + len(branch_kw) + len(branch_ops))


def perturb_identifier_subtokens(
    identifier: str,
    existing_symbols: set[str],
    seed_salt: str = "",
) -> str:
    """
    Deterministically perturb a user-defined identifier at the sub-token level.

    Preserves naming convention (`snake_case` vs `camelCase`) and guarantees zero
    collisions against `existing_symbols`, language keywords, and Python built-ins.
    """
    leading_underscores = len(identifier) - len(identifier.lstrip("_"))
    core = identifier[leading_underscores:]
    prefix = "_" * leading_underscores

    if not core:
        return identifier

    digest = hashlib.sha256(f"{seed_salt}::{identifier}".encode("utf-8")).digest()

    if "_" in core:
        parts = [p for p in core.split("_") if p]
        new_parts = list(parts)
        replaced = False
        start_idx = digest[0] % max(1, len(parts))
        for offset in range(len(parts)):
            idx = (start_idx + offset) % len(parts)
            low = parts[idx].lower()
            if low in _SUBTOKEN_SYNONYMS:
                syn = _SUBTOKEN_SYNONYMS[low]
                new_parts[idx] = syn.upper() if parts[idx].isupper() else syn
                replaced = True
                break
        if not replaced:
            suffix = ("alt", "var", "ref", "node")[digest[1] % 4]
            new_parts[-1] = f"{new_parts[-1]}_{suffix}"
        candidate = prefix + "_".join(new_parts)
    else:
        subtokens = _CAMEL_SPLIT_RE.findall(core)
        if len(subtokens) > 1:
            new_subs = list(subtokens)
            replaced = False
            start_idx = digest[0] % len(subtokens)
            for offset in range(len(subtokens)):
                idx = (start_idx + offset) % len(subtokens)
                low = subtokens[idx].lower()
                if low in _SUBTOKEN_SYNONYMS:
                    syn = _SUBTOKEN_SYNONYMS[low].replace("_", "")
                    if idx == 0 and subtokens[idx][0].islower():
                        new_subs[idx] = syn.lower()
                    else:
                        new_subs[idx] = syn[:1].upper() + syn[1:]
                    replaced = True
                    break
            if not replaced:
                tail = ("Alt", "Val", "Ref", "Item")[digest[1] % 4]
                new_subs.append(tail)
            candidate = prefix + "".join(new_subs)
        else:
            low = core.lower()
            if low in _SUBTOKEN_SYNONYMS:
                syn = _SUBTOKEN_SYNONYMS[low]
                if core[0].isupper():
                    syn_clean = syn.replace("_", "")
                    candidate = prefix + syn_clean[:1].upper() + syn_clean[1:]
                else:
                    candidate = prefix + syn
            else:
                suffix = ("_alt", "_val", "_ref", "_item")[digest[1] % 4]
                candidate = prefix + core + suffix

    # Ensure collision-free result against all existing identifiers and reserved words
    attempt = 1
    base_candidate = candidate
    while (
        candidate == identifier
        or candidate in existing_symbols
        or candidate in _PYTHON_BUILTINS
        or candidate in _C_JAVA_RESERVED
    ):
        candidate = f"{base_candidate}_{attempt}"
        attempt += 1

    existing_symbols.add(candidate)
    return candidate


def _extract_test_keyword_args(test_code: Optional[str]) -> tuple[set[str], bool]:
    """
    Extract keyword-argument names and signature-reflection flags from `test_code`.

    Ensures prompt parameter perturbation never renames parameters that unit tests
    pass by keyword (`candidate(nums=[1, 2])`) or inspect via `inspect.signature`.
    """
    if not test_code or not test_code.strip():
        return set(), False

    has_reflection = any(
        marker in test_code
        for marker in ("inspect.signature", "signature(", "getfullargspec(", "__code__.co_varnames")
    )
    kw_names: set[str] = set()
    tree = _try_parse_python(test_code)
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg:
                        kw_names.add(kw.arg)
    else:
        for match in re.finditer(r"[(,]\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", test_code):
            kw_names.add(match.group(1))

    return kw_names, has_reflection


def _collect_python_candidate_identifiers(
    tree: ast.AST,
    entry_point: Optional[str] = None,
    allow_param_renaming: bool = False,
    extra_protected: Optional[set[str]] = None,
) -> tuple[list[str], set[str]]:
    """
    Extract safe user-defined variable identifiers and all existing symbols from a Python AST.

    Excludes:
      - Built-ins and keywords
      - Imported module names and aliases (`import x as y`, `from m import z`)
      - Top-level / nested function and class names (`def foo`, `class Bar`)
      - Function parameters when `allow_param_renaming=False` (or class methods / kwargs)
      - Call-site keyword argument names (`func(kw=val)`) so helper signatures never desync
      - PEP 701 debug f-string self-documenting expressions (`f"{val=}"`)
      - Dynamic local-scope reflection (`locals()`, `vars()`, `eval()`, `exec()`)
      - Attribute names (`obj.attr`), `match` keyword attributes, and `global`/`nonlocal` names
    """
    all_symbols: set[str] = set()
    protected: set[str] = set(_PYTHON_BUILTINS)
    if entry_point:
        protected.add(entry_point)
    if extra_protected:
        protected.update(extra_protected)

    class_method_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for body_item in node.body:
                if isinstance(body_item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    class_method_nodes.add(id(body_item))

    local_assigned: list[str] = []
    param_names: list[str] = []
    has_scope_reflection = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            all_symbols.add(node.id)
            if isinstance(node.ctx, ast.Store):
                local_assigned.append(node.id)
        elif isinstance(node, ast.Attribute):
            all_symbols.add(node.attr)
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg:
                    protected.add(kw.arg)
                    all_symbols.add(kw.arg)
            if isinstance(node.func, ast.Name) and node.func.id in (
                "locals",
                "vars",
                "eval",
                "exec",
            ):
                has_scope_reflection = True
        elif isinstance(node, ast.JoinedStr):
            # Protect self-documenting debug f-strings `f"{val=}"` whose literal output embeds `val=`
            vals = node.values
            for idx, part in enumerate(vals[:-1]):
                if (
                    isinstance(part, ast.Constant)
                    and isinstance(part.value, str)
                    and part.value.rstrip().endswith("=")
                    and isinstance(vals[idx + 1], ast.FormattedValue)
                ):
                    for sub in ast.walk(vals[idx + 1].value):
                        if isinstance(sub, ast.Name):
                            protected.add(sub.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_symbols.add(node.name)
            protected.add(node.name)
            is_class_method = id(node) in class_method_nodes
            for arg_node in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            ):
                all_symbols.add(arg_node.arg)
                if not allow_param_renaming or is_class_method:
                    protected.add(arg_node.arg)
                elif node.name == entry_point or entry_point is None:
                    param_names.append(arg_node.arg)
                else:
                    protected.add(arg_node.arg)
            if node.args.vararg:
                all_symbols.add(node.args.vararg.arg)
                protected.add(node.args.vararg.arg)
            if node.args.kwarg:
                all_symbols.add(node.args.kwarg.arg)
                protected.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Lambda):
            for arg_node in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            ):
                all_symbols.add(arg_node.arg)
                if not allow_param_renaming or node.args.defaults or node.args.kw_defaults:
                    protected.add(arg_node.arg)
            if node.args.vararg:
                all_symbols.add(node.args.vararg.arg)
                protected.add(node.args.vararg.arg)
            if node.args.kwarg:
                all_symbols.add(node.args.kwarg.arg)
                protected.add(node.args.kwarg.arg)
        elif isinstance(node, ast.ClassDef):
            all_symbols.add(node.name)
            protected.add(node.name)
            # Protect class-body attribute assignments (e.g., dataclass fields)
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name):
                            protected.add(target.id)
                elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    protected.add(stmt.target.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                protected.add(bound)
                all_symbols.add(bound)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound = alias.asname or alias.name
                protected.add(bound)
                all_symbols.add(bound)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                protected.add(name)
        elif node.__class__.__name__ == "MatchClass":
            for kwd_attr in getattr(node, "kwd_attrs", ()):
                protected.add(kwd_attr)
                all_symbols.add(kwd_attr)

    if has_scope_reflection:
        return [], all_symbols

    seen: set[str] = set()
    ordered_candidates: list[str] = []
    for ident in local_assigned + (param_names if allow_param_renaming else []):
        if (
            ident not in protected
            and not (ident.startswith("__") and ident.endswith("__"))
            and ident not in seen
        ):
            seen.add(ident)
            ordered_candidates.append(ident)

    return ordered_candidates, all_symbols


def _rewrite_python_tokens_preserving_layout(
    code: str,
    mapping: dict[str, str],
) -> str:
    """
    Rewrite mapped `NAME` tokens in Python source without touching formatting or comments.

    Safeguards:
      - Never rewrites attribute accesses (`prev_sig_token == '.'`).
      - Never rewrites keyword-argument labels at call sites (`func(label=val)`), while still
        rewriting the value expression (`func(label=mapped_val)`).
    """
    if not mapping or not code:
        return code

    try:
        raw_tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except tokenize.TokenError:
        return code

    significant_indices = [
        idx
        for idx, tok in enumerate(raw_tokens)
        if tok.type
        not in (
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.COMMENT,
            tokenize.ENCODING,
            tokenize.ENDMARKER,
        )
    ]
    # Track whether each significant token lies inside a function/class `def` header's
    # parameter list (`def foo(x=1):`) vs a runtime call expression (`foo(x=1)`).
    in_def_signature: set[int] = set()
    pos = 0
    while pos < len(significant_indices):
        tok = raw_tokens[significant_indices[pos]]
        if tok.type == tokenize.NAME and tok.string in ("def", "lambda"):
            if tok.string == "def" and pos + 2 < len(significant_indices):
                # Expect `def <name> ( ... )`
                if raw_tokens[significant_indices[pos + 2]].string == "(":
                    depth = 0
                    k = pos + 2
                    while k < len(significant_indices):
                        s = raw_tokens[significant_indices[k]].string
                        if s == "(":
                            depth += 1
                        elif s == ")":
                            depth -= 1
                            if depth == 0:
                                break
                        in_def_signature.add(significant_indices[k])
                        k += 1
        pos += 1

    # Track parentheses depth for call-site keyword argument protection
    paren_stack: list[bool] = []  # True if '(' belongs to a call `name(` or `)(` or `](`
    replacements_by_line: dict[int, list[tuple[int, int, str]]] = {}

    for pos_idx, raw_idx in enumerate(significant_indices):
        tok = raw_tokens[raw_idx]
        prev_tok = raw_tokens[significant_indices[pos_idx - 1]] if pos_idx > 0 else None
        next_tok = (
            raw_tokens[significant_indices[pos_idx + 1]]
            if pos_idx + 1 < len(significant_indices)
            else None
        )

        if tok.string == "(":
            is_call_open = (
                prev_tok is not None
                and raw_idx not in in_def_signature
                and (
                    (prev_tok.type == tokenize.NAME and not keyword.iskeyword(prev_tok.string))
                    or prev_tok.string in (")", "]")
                )
            )
            paren_stack.append(is_call_open)
            continue
        if tok.string == ")":
            if paren_stack:
                paren_stack.pop()
            continue

        if tok.type == tokenize.NAME and tok.string in mapping:
            # 1. Protect attribute access `obj.attr`
            if prev_tok is not None and prev_tok.string == ".":
                continue
            # 2. Protect call-site keyword argument labels `func(kw=val)`
            inside_call = bool(paren_stack and paren_stack[-1])
            if (
                inside_call
                and prev_tok is not None
                and prev_tok.string in ("(", ",")
                and next_tok is not None
                and next_tok.string == "="
            ):
                continue

            line_no, start_col = tok.start
            _, end_col = tok.end
            replacements_by_line.setdefault(line_no, []).append(
                (start_col, end_col, mapping[tok.string])
            )

    if not replacements_by_line:
        return code

    lines = code.splitlines(keepends=True)
    rebuilt: list[str] = []
    for line_idx, line_text in enumerate(lines, start=1):
        edits = replacements_by_line.get(line_idx)
        if not edits:
            rebuilt.append(line_text)
            continue
        modified = line_text
        for start_col, end_col, new_ident in sorted(edits, key=lambda item: item[0], reverse=True):
            modified = modified[:start_col] + new_ident + modified[end_col:]
        rebuilt.append(modified)

    return "".join(rebuilt)


_PYTHON_CODE_SIGNAL_RE = re.compile(
    r"^\s*(?:def|class|if|elif|else|for|while|return|import|from|try|except|with|raise|assert|yield)\b",
    re.MULTILINE,
)


def _perturb_lexical_fallback(
    code: str,
    target_ratio: float,
    seed_salt: str,
    require_python_keywords: bool = False,
) -> tuple[str, dict[str, str], int]:
    """
    Complexity-preserving identifier perturbation for Java, C/C++, or partial code snippets.

    Masks comments and string literals first so literal contents and comments are never
    altered, excludes language keywords, standard types, member accesses (`.foo`), and
    function/method calls (`foo(`), and rewrites only local identifier tokens.
    """
    if not code or not code.strip():
        return code, {}, 0

    masked = _strip_comments_and_strings_lexical(code)
    if not masked.strip():
        return code, {}, 0
    if require_python_keywords and not _PYTHON_CODE_SIGNAL_RE.search(masked):
        # Never corrupt plain natural-language text that failed Python AST parsing
        return code, {}, 0

    all_symbols = set(_IDENT_RE.findall(masked))

    candidate_counts: dict[str, int] = {}
    candidate_order: list[str] = []

    for match in _IDENT_RE.finditer(masked):
        ident = match.group(0)
        start, end = match.span()
        if ident in _C_JAVA_RESERVED or ident in _PYTHON_BUILTINS:
            continue
        if len(ident) <= 1 and ident not in {"a", "b", "i", "j", "k", "n", "m", "x", "y", "s"}:
            continue
        # Skip member access `.ident`
        before = masked[:start].rstrip()
        if before.endswith(".") or before.endswith("::") or before.endswith("->"):
            continue
        # Skip function/method/type invocation `ident(` or `ident<`
        after = masked[end:].lstrip()
        if after.startswith("(") or after.startswith("<"):
            continue
        # Skip UpperCamelCase class/type names
        if ident[0].isupper():
            continue

        if ident not in candidate_counts:
            candidate_order.append(ident)
            candidate_counts[ident] = 0
        candidate_counts[ident] += 1

    total_candidates = len(candidate_order)
    if total_candidates == 0:
        return code, {}, 0

    num_to_rename = max(1, round(total_candidates * target_ratio))
    ranked = sorted(
        candidate_order,
        key=lambda name: hashlib.sha256(f"{seed_salt}::select::{name}".encode("utf-8")).digest(),
    )
    chosen = set(ranked[:num_to_rename])

    mapping: dict[str, str] = {}
    for ident in candidate_order:
        if ident in chosen:
            mapping[ident] = perturb_identifier_subtokens(ident, all_symbols, seed_salt=seed_salt)

    # Apply replacements only at non-masked identifier spans that are not member/call sites
    spans_to_edit: list[tuple[int, int, str]] = []
    for match in _IDENT_RE.finditer(masked):
        ident = match.group(0)
        if ident not in mapping:
            continue
        start, end = match.span()
        before = masked[:start].rstrip()
        if before.endswith(".") or before.endswith("::") or before.endswith("->"):
            continue
        after = masked[end:].lstrip()
        if after.startswith("("):
            continue
        spans_to_edit.append((start, end, mapping[ident]))

    chars = list(code)
    for start, end, replacement in reversed(spans_to_edit):
        chars[start:end] = list(replacement)

    return "".join(chars), mapping, total_candidates


class ASTPerturbationService:
    """
    Business-logic service generating complexity-invariant AST-perturbed code twins.

    Interacts exclusively with `LeakageRepository` so switching between RAM and
    file-system storage requires zero modifications to this class.
    """

    def __init__(
        self,
        repository: LeakageRepository,
        target_perturbation_ratio: float = 0.25,
    ) -> None:
        if not (0.0 < target_perturbation_ratio <= 1.0):
            raise ValueError("target_perturbation_ratio must be in (0.0, 1.0].")
        self._repo = repository
        self._target_ratio = target_perturbation_ratio

    def perturb_code_snippet(
        self,
        code: str,
        language: str = "python",
        sample_id: str = "sample",
        entry_point: Optional[str] = None,
        allow_param_renaming: bool = False,
        extra_protected: Optional[set[str]] = None,
    ) -> tuple[str, dict[str, str], int, bool]:
        """
        Perturb user-defined identifiers in `code` while preserving McCabe complexity.

        Returns:
            Tuple `(perturbed_code, identifier_mapping, total_user_identifiers, syntax_valid)`.
        """
        if not code or not code.strip():
            return code, {}, 0, True

        lang = language.strip().lower()
        if lang == "python":
            is_dedented = False
            is_header_stub = False
            parse_target = code
            try:
                tree = ast.parse(code)
            except SyntaxError:
                dedented = textwrap.dedent(code)
                try:
                    tree = ast.parse(dedented)
                    parse_target = dedented
                    is_dedented = True
                except SyntaxError:
                    # Support signature-only prompts (`def foo(a: int) -> int:\n`)
                    stub_candidate = code.rstrip() + "\n    pass\n"
                    try:
                        tree = ast.parse(stub_candidate)
                        parse_target = stub_candidate
                        is_header_stub = True
                    except SyntaxError:
                        tree = None

            if tree is not None:
                candidates, all_symbols = _collect_python_candidate_identifiers(
                    tree,
                    entry_point=entry_point,
                    allow_param_renaming=allow_param_renaming,
                    extra_protected=extra_protected,
                )
                total_cands = len(candidates)
                if total_cands == 0:
                    return code, {}, 0, True

                num_to_rename = max(1, round(total_cands * self._target_ratio))
                ranked = sorted(
                    candidates,
                    key=lambda name: hashlib.sha256(
                        f"{sample_id}::select::{name}".encode("utf-8")
                    ).digest(),
                )
                chosen = set(ranked[:num_to_rename])
                mapping: dict[str, str] = {}
                for ident in candidates:
                    if ident in chosen:
                        mapping[ident] = perturb_identifier_subtokens(
                            ident,
                            all_symbols,
                            seed_salt=sample_id,
                        )

                # Rewrite directly on original `code` if tokenizable, else on `parse_target`
                perturbed = _rewrite_python_tokens_preserving_layout(code, mapping)
                if perturbed == code and is_dedented and not is_header_stub:
                    perturbed_dedent = _rewrite_python_tokens_preserving_layout(
                        parse_target, mapping
                    )
                    perturbed = perturbed_dedent

                check_source = (
                    perturbed.rstrip() + "\n    pass\n" if is_header_stub else perturbed
                )
                parsed_after = _try_parse_python(check_source)
                if parsed_after is None:
                    # Safety fallback: never emit broken Python syntax from a valid input
                    return code, {}, total_cands, True

                return perturbed, mapping, total_cands, True

        perturbed_lex, mapping_lex, total_lex = _perturb_lexical_fallback(
            code,
            target_ratio=self._target_ratio,
            seed_salt=sample_id,
            require_python_keywords=(lang == "python"),
        )
        return perturbed_lex, mapping_lex, total_lex, True

    def build_pair_for_sample(self, sample: BenchmarkSample) -> PerturbedSamplePair:
        """Construct a verified complexity-preserving `PerturbedSamplePair` for `sample`."""
        target_code = sample.probe_target_text()
        orig_psi = compute_cyclomatic_complexity(target_code, sample.language)
        test_kwargs, has_test_reflection = _extract_test_keyword_args(sample.test_code)

        perturbed_code, mapping, total_idents, syntax_ok = self.perturb_code_snippet(
            code=target_code,
            language=sample.language,
            sample_id=sample.sample_id,
            entry_point=sample.entry_point,
            allow_param_renaming=False,
            extra_protected=test_kwargs,
        )
        # If a tiny 1-line function has zero local variables (only parameters) and unit tests
        # do not invoke it with keyword arguments or signature reflection, allow parameter renaming.
        if (
            not mapping
            and sample.language.strip().lower() == "python"
            and not has_test_reflection
        ):
            perturbed_code, mapping, total_idents, syntax_ok = self.perturb_code_snippet(
                code=target_code,
                language=sample.language,
                sample_id=sample.sample_id,
                entry_point=sample.entry_point,
                allow_param_renaming=True,
                extra_protected=test_kwargs,
            )

        pert_psi = compute_cyclomatic_complexity(perturbed_code, sample.language)

        # Enforce strict McCabe complexity invariance: if any edge-case token edit
        # altered branch count, revert cleanly so Var(Psi(x) - Psi(x_tilde)) == 0.
        if abs(orig_psi - pert_psi) > 1e-9:
            perturbed_code = target_code
            mapping = {}
            pert_psi = orig_psi

        # Construct `perturbed_prompt` for downstream Pass@1 testing:
        # 1. For Program Repair (e.g., QuixBugs), apply `mapping` to the buggy body in `prompt_text`.
        # 2. For Code Generation (e.g., HumanEval, BigCodeBench-Hard) where `prompt_text` contains
        #    only the signature + docstring (no body locals), perturb non-kwarg-tested parameters
        #    so `variant='perturbed'` genuinely evaluates robustness to identifier renaming.
        perturbed_prompt = sample.prompt_text
        if sample.prompt_text and sample.language.strip().lower() == "python":
            if mapping:
                rewritten_prompt = _rewrite_python_tokens_preserving_layout(
                    sample.prompt_text,
                    mapping,
                )
                if _try_parse_python(rewritten_prompt) is not None or _try_parse_python(
                    sample.prompt_text
                ) is None:
                    perturbed_prompt = rewritten_prompt

            if perturbed_prompt == sample.prompt_text and not has_test_reflection:
                prompt_pert, _, _, _ = self.perturb_code_snippet(
                    code=sample.prompt_text,
                    language=sample.language,
                    sample_id=f"{sample.sample_id}::prompt",
                    entry_point=sample.entry_point,
                    allow_param_renaming=True,
                    extra_protected=test_kwargs,
                )
                perturbed_prompt = prompt_pert

        ratio = (len(mapping) / total_idents) if total_idents > 0 else 0.0

        return PerturbedSamplePair(
            sample_id=sample.sample_id,
            benchmark_name=sample.benchmark_name,
            language=sample.language,
            original_code=target_code,
            perturbed_code=perturbed_code,
            original_prompt=sample.prompt_text,
            perturbed_prompt=perturbed_prompt,
            perturbation_ratio=ratio,
            orig_complexity=orig_psi,
            pert_complexity=pert_psi,
            num_identifiers_total=total_idents,
            num_identifiers_renamed=len(mapping),
            identifier_mapping=mapping,
            syntax_valid=syntax_ok,
        )

    def generate_and_persist_twins(
        self,
        benchmark_name: Optional[str] = None,
    ) -> list[PerturbedSamplePair]:
        """
        Generate complexity-preserving twins for stored samples and persist via `LeakageRepository`.
        """
        samples = self._repo.get_samples(benchmark_name=benchmark_name)
        pairs = [self.build_pair_for_sample(sample) for sample in samples]
        self._repo.save_perturbed_pairs(pairs)
        return pairs
