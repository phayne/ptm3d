"""Config keys the engine reads from a YAML file, and their defaults.

``ConfigParser::loadFromYAML`` in ``src/cpp/tools/config_parser.cpp`` defines
which keys exist. No key is required, and a key the parser does not read has no
effect (the engine warns about it). This module derives the keys and defaults
from the C++ sources by a textual parse, and :data:`ENGINE_DEFAULTS` in
``ptm.engine_defaults`` holds the result committed. The same parse gives each
key's type, header comment, units and read condition, committed in
``ptm.engine_schema`` and served by :func:`ptm.config.schema`.
``test_config_parity`` re-derives both and fails when they differ from the
committed files, or when the parse finds too few keys or a different set of
sections. Regenerate both with ``python3 -m ptm.engine_config --regenerate``.
"""

from __future__ import annotations

import argparse

import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

from .engine_defaults import ENGINE_DEFAULTS, ENGINE_SECTIONS, KEYS_WITHOUT_DEFAULT

__all__ = [
    "ENGINE_DEFAULTS",
    "ENGINE_SECTIONS",
    "KEYS_WITHOUT_DEFAULT",
    "default_for",
    "flatten_config",
    "get_dotted",
    "known_keys",
    "parse_engine_config",
    "parse_engine_schema",
    "set_dotted",
    "unknown_keys",
]

_HEADER = "src/cpp/tools/config_parser.h"
_SOURCE = "src/cpp/tools/config_parser.cpp"

# C++ spellings of "empty string" / "empty container" used as defaults.
_EMPTY_LITERALS = {"std::string{}", "std::string()", 'std::string("")', '""', "{}"}


# --------------------------------------------------------------------------
# Public helpers
# --------------------------------------------------------------------------

def known_keys():
    """Dotted config keys the engine's YAML parser reads.

    Returns
    -------
    set of str
        Keys such as ``"thermal.use_gpu"``.
    """
    return set(ENGINE_DEFAULTS)


def default_for(key):
    """Engine default of one config key.

    Parameters
    ----------
    key : str
        Dotted key, e.g. ``"thermal.use_gpu"``.

    Returns
    -------
    object
        The default value. None means the parser reads the key without a
        literal default (a list, or a value read by subscript). Such keys are
        listed in :data:`KEYS_WITHOUT_DEFAULT`.

    Raises
    ------
    KeyError
        If the parser does not read ``key``.
    """
    return ENGINE_DEFAULTS[key]


def get_dotted(config, dotted):
    """Value of a nested config key given by a dotted path.

    Parameters
    ----------
    config : dict
        Loaded YAML config.
    dotted : str
        Dotted key, e.g. ``"thermal.use_gpu"``.

    Returns
    -------
    object
        The value, or None if any part of the path is absent.
    """
    node = config
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def set_dotted(config, dotted, value):
    """Set a nested config key given by a dotted path.

    Missing levels are created as dicts, and a level that holds a non-dict
    value is replaced by an empty dict.

    Parameters
    ----------
    config : dict
        Loaded YAML config, modified in place.
    dotted : str
        Dotted key, e.g. ``"thermal.use_gpu"``.
    value : object
        Value to store.
    """
    parts = dotted.split(".")
    node = config
    for part in parts[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            node[part] = nxt
        node = nxt
    node[parts[-1]] = value


def flatten_config(config, prefix=""):
    """Flatten a loaded YAML config to dotted keys.

    Every dict value is descended into and every other value is a leaf.
    ``engine_env`` is kept whole, because it is a free-form table of
    environment variables rather than a set of config keys.

    Parameters
    ----------
    config : dict or None
        Loaded YAML config.
    prefix : str, optional
        Dotted path of ``config`` itself, default ``""``.

    Returns
    -------
    dict
        ``{dotted key: value}``.
    """
    out = {}
    for key, value in (config or {}).items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if dotted == "engine_env":
            out[dotted] = value
        elif isinstance(value, dict):
            out.update(flatten_config(value, dotted))
        else:
            out[dotted] = value
    return out


def unknown_keys(config):
    """Dotted keys in a config that the engine's parser does not read.

    Such keys have no effect on a run. The engine warns about them but does not
    stop. ``engine_env`` is not checked.

    Parameters
    ----------
    config : dict or None
        Loaded YAML config.

    Returns
    -------
    list of str
        Sorted dotted keys.
    """
    known = known_keys()
    unknown = []
    for dotted in flatten_config(config):
        if dotted == "engine_env":
            continue
        if dotted in known:
            continue
        # A prefix of a known key is a section, not an unknown leaf.
        if any(k.startswith(dotted + ".") for k in known):
            continue
        unknown.append(dotted)
    return sorted(unknown)


# --------------------------------------------------------------------------
# Deriving the table from the C++ sources
# --------------------------------------------------------------------------

def _strip_comments(text):
    """C++ source text with ``//`` and ``/* */`` comments removed.

    Literals are respected (:func:`_split_comment`), so ``"https://..."`` in a
    message string does not cut the rest of its line.
    """
    out = []
    in_block = False
    for line in text.split("\n"):
        code, _, _, in_block = _split_comment(line, in_block)
        out.append(code)
    return "\n".join(out)


def _cxx_literal(token):
    """Convert a C++ default-initializer token to a Python value.

    Booleans, string literals, integers and floating-point literals (with an
    optional ``f`` suffix) are converted, and the empty-string and empty-brace
    spellings become ``""``.

    Parameters
    ----------
    token : str or None
        Initializer text. None (no initializer) gives None.

    Returns
    -------
    ok : bool
        False if the token is not a plain literal.
    value : object
        The converted value, or the stripped token when ``ok`` is False.
    """
    if token is None:
        return True, None
    tok = token.strip()
    if tok in _EMPTY_LITERALS:
        return True, ""
    if tok in ("true", "false"):
        return True, tok == "true"
    match = re.fullmatch(r'"((?:[^"\\]|\\.)*)"', tok)
    if match:
        return True, match.group(1).encode().decode("unicode_escape")
    if re.fullmatch(r"[+-]?\d+", tok):
        return True, int(tok)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?f?", tok):
        return True, float(tok.rstrip("f"))
    return False, tok


def _parse_struct_defaults(header_text):
    """Fields and default initializers of ``struct SimulationConfig``.

    Nested structs are flattened by their member name, one declaration per
    line, e.g. ``{'time.body': ('std::string', '"Europa"')}``.

    Parameters
    ----------
    header_text : str
        Text of ``config_parser.h``.

    Returns
    -------
    dict
        ``{dotted field: (type, initializer text or None)}``.

    Raises
    ------
    ValueError
        If the struct's braces do not balance.
    """
    return {name: (member.ctype, member.init)
            for name, member in _scan_header_members(header_text).items()}


class _Member:
    """One field of ``SimulationConfig`` with the comments next to it.

    Attributes
    ----------
    ctype : str
        C++ type, e.g. ``"double"`` or ``"std::vector<int>"``.
    init : str or None
        Initializer text, None if there is none.
    block : str
        The ``//`` comment lines directly above the run of declarations this
        field belongs to, joined by newlines. ``""`` if there are none.
    owns_block : bool
        True if the block is directly above this field (the first field of the
        run). A later field in the run shares the block only if the block names
        it (see :func:`_member_doc`).
    trailing : str
        The ``//`` comment on the field's own line, with any continuation lines
        aligned under it. ``""`` if there is none.
    """

    def __init__(self, ctype: str, init: Optional[str], block: str, owns_block: bool,
                 trailing: str) -> None:
        self.ctype = ctype
        self.init = init
        self.block = block
        self.owns_block = owns_block
        self.trailing = trailing


def _split_comment(line: str, in_block: bool) -> Tuple[str, Optional[str], int, bool]:
    """Split one source line into code and ``//`` comment.

    String and character literals are skipped, so a ``//`` or a quote inside
    one does not start a comment or a string. A quote between two digits is a
    digit separator.

    Parameters
    ----------
    line : str
        Raw source line.
    in_block : bool
        True if the line starts inside a ``/* */`` comment.

    Returns
    -------
    code : str
        The line with comments removed.
    comment : str or None
        The ``//`` comment, from the slashes to the end of the line.
    column : int
        Column of the ``//``, -1 if there is none.
    in_block : bool
        True if the line ends inside a ``/* */`` comment.
    """
    code = []
    quote = None
    i, n = 0, len(line)
    while i < n:
        if in_block:
            close = line.find("*/", i)
            if close < 0:
                return "".join(code), None, -1, True
            i, in_block = close + 2, False
            continue
        c = line[i]
        if quote:
            code.append(c)
            if c == "\\" and i + 1 < n:
                code.append(line[i + 1])
                i += 2
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        if c == '"' or (c == "'" and not (0 < i < n - 1 and line[i - 1].isdigit()
                                          and line[i + 1].isdigit())):
            quote = c
        elif line.startswith("//", i):
            return "".join(code), line[i:], i, False
        elif line.startswith("/*", i):
            in_block = True
            i += 2
            continue
        code.append(c)
        i += 1
    return "".join(code), None, -1, in_block


def _comment_text(comment: str) -> str:
    """Text of a ``//`` comment without the slashes and one following space."""
    text = comment[2:]
    return (text[1:] if text.startswith(" ") else text).rstrip()


def _struct_body(header_text: str) -> str:
    """Text between the braces of ``struct SimulationConfig``.

    Raises
    ------
    ValueError
        If the struct is not found or its braces do not balance.
    """
    start = header_text.index("struct SimulationConfig")
    brace = header_text.index("{", start)
    depth = 0
    for i in range(brace, len(header_text)):
        if header_text[i] == "{":
            depth += 1
        elif header_text[i] == "}":
            depth -= 1
            if depth == 0:
                return header_text[brace + 1:i]
    raise ValueError(f"{_HEADER}: struct SimulationConfig is not brace-balanced")


def _scan_header_members(header_text: str) -> Dict[str, _Member]:
    """Fields of ``struct SimulationConfig`` with their types, initializers and comments.

    Nested structs are flattened by their member name, one declaration per
    line, e.g. ``'time.body'``. A run is a sequence of declarations with no
    blank line, comment line or other code between them. The ``//`` lines
    directly above a run are its block. ``///`` and ``/* */`` comments
    document structs and functions, not fields, and are not used. A comment
    line directly below a declaration and aligned with its trailing comment
    continues that comment.

    Parameters
    ----------
    header_text : str
        Text of ``config_parser.h``.

    Returns
    -------
    dict
        ``{dotted field: _Member}``.

    Raises
    ------
    ValueError
        If the struct's braces do not balance.
    """
    frames = [{}]
    pending = []          # comment lines waiting for a declaration
    run_block = None      # block of the current run, None outside a run
    last = None           # (member, column of its trailing comment)
    in_block = False
    for raw in _struct_body(header_text).splitlines():
        code, comment, column, in_block = _split_comment(raw, in_block)
        line = code.strip()
        if not line:
            if comment is None or comment.startswith("///"):
                # Blank line, /* */ text, or a Doxygen line: ends the run
                pending, run_block, last = [], None, None
            elif last is not None and column == last[1]:
                last[0].trailing += "\n" + _comment_text(comment)
            else:
                pending.append(_comment_text(comment))
                last = None
            continue
        last = None
        if line.startswith("struct ") and line.endswith("{"):
            frames.append({})
            pending, run_block = [], None
            continue
        if line.startswith("}") and line.endswith(";") and len(frames) > 1:
            instance = line[1:-1].strip()
            closed = frames.pop()
            for name, value in closed.items():
                frames[-1][f"{instance}.{name}" if instance else name] = value
            pending, run_block = [], None
            continue
        if not line.endswith(";"):
            pending, run_block = [], None
            continue
        statement = line[:-1]
        if "=" in statement:
            decl, default = statement.split("=", 1)
            default = default.strip()
        else:
            decl, default = statement, None
        tokens = decl.replace("*", " ").split()
        name = tokens[-1] if len(tokens) >= 2 else ""
        if not re.fullmatch(r"[A-Za-z_]\w*", name):
            pending, run_block = [], None
            continue
        owns = bool(pending)
        if owns:
            run_block = "\n".join(pending)
        trailing = ""
        if comment is not None and not comment.startswith("///"):
            trailing = _comment_text(comment)
        member = _Member(" ".join(tokens[:-1]), default, run_block or "", owns, trailing)
        frames[-1][name] = member
        pending = []
        if trailing:
            last = (member, column)
    return frames[0]


_TOKEN_RE = re.compile(
    # const auto& alias = <node>["section"];
    r'const\s+auto&\s+(\w+)\s*=\s*(\w+)\["([^"]+)"\]'
    # getWithDefault(node, "key", config.<struct path>)
    r'|getWithDefault(?:<[^>]*>)?\(\s*(\w+)\s*,\s*"([^"]+)"\s*,\s*config\.([\w.]+)\s*\)'
    # getWithDefault(node, "key", <literal>)
    r'|getWithDefault(?:<[^>]*>)?\(\s*(\w+)\s*,\s*"([^"]+)"\s*,'
    r'\s*([^,()]*?(?:\([^()]*\)|\{[^{}]*\})?[^,()]*?)\s*\)'
    # node["key"] read directly (sequences, size_t, sub-nodes)
    r'|(\w+)\["([^"]+)"\]'
)

#: The ``const auto&`` binding alone, for the scan in :func:`_section_aliases`.
_BIND_RE = re.compile(r'const\s+auto&\s+(\w+)\s*=\s*(\w+)\["([^"]+)"\]')

#: Not preceded by an identifier character. A ``\b`` boundary would let an alias
#: ``d`` match the tail of ``rad``.
_WORD_L = r'(?<![A-Za-z0-9_])'


def _balanced_body(text, start):
    """Text from ``start`` to the close of the first brace-balanced block.

    If there is no opening brace or the braces do not balance, the rest of the
    text is returned. A broken parse is then caught by the key-count and
    section checks of the parity test.

    Parameters
    ----------
    text : str
        Source text.
    start : int
        Offset at which the block's header begins.

    Returns
    -------
    str
        ``text[start:]`` up to and including the closing brace.
    """
    open_at = text.find("{", start)
    if open_at < 0:
        return text[start:]
    depth = 0
    for i in range(open_at, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text[start:]


def _section_aliases(body):
    """Names bound by ``const auto& X = Y["Z"]`` that stand for sections.

    The parser binds both sections (``const auto& output = root["output"]``)
    and single keys (``const auto& d = output["map_depths_m"]``) this way. A
    name is a section if keys are read from it, as ``getWithDefault(X, "k",
    ...)`` or ``X["k"]``. A bound key is used as a value and is never
    subscripted with a key name. A section's keys are added to the table and
    the section itself is not, so reading a bound key as a section would drop
    the key from the table.

    Parameters
    ----------
    body : str
        Text of ``loadFromYAML`` with comments removed.

    Returns
    -------
    set of str
        Alias names used as sections.

    Raises
    ------
    ValueError
        If one name is bound more than once, because the classification is by
        name.
    """
    bound = {}
    for match in _BIND_RE.finditer(body):
        name = match.group(1)
        if name in bound:
            raise ValueError(
                f"{_SOURCE}: the node alias {name!r} is bound more than once "
                f"inside loadFromYAML ({bound[name]!r} and "
                f"{match.group(3)!r}). This extractor classifies an alias by "
                f"name, so it cannot tell the two apart; rename one.")
        bound[name] = match.group(3)
    # The name must not follow an identifier character. Otherwise a short alias
    # such as `d` would match inside `rad["` and be taken for a section
    # (test_config_parity.test_an_aliased_key_is_not_read_as_a_section).
    used_as_section = set()
    for name in bound:
        escaped = _WORD_L + re.escape(name)
        if re.search(r'getWithDefault(?:<[^>]*>)?\(\s*' + escaped + r'\s*,', body) \
                or re.search(escaped + r'\["', body):
            used_as_section.add(name)
    return used_as_section


def _load_body(source_text: str) -> str:
    """Text of ``loadFromYAML`` in ``config_parser.cpp``, comments removed.

    Only this function is read. The functions after it (saveToYAML, validate,
    overrideFromCommandLine) may bind the same alias names, which
    :func:`_section_aliases` rejects.

    Parameters
    ----------
    source_text : str
        Text of ``config_parser.cpp``.

    Returns
    -------
    str
        The function, from its signature to its closing brace.

    Raises
    ------
    ValueError
        If ``loadFromYAML`` is not found.
    """
    start = source_text.index("SimulationConfig ConfigParser::loadFromYAML")
    return _strip_comments(_balanced_body(source_text, start))


class _Reads:
    """What :func:`_scan_reads` finds in the body of ``loadFromYAML``.

    Attributes
    ----------
    body : str
        The function text, comments removed.
    alias : dict
        ``{node alias: dotted section}`` for aliases used as sections.
    sections : set of str
        Dotted sections (``thermal``, ``thermal.ice_stability``, ...).
    found : dict
        ``{dotted key or section: (kind, ref)}`` for the first read of each,
        in the order the parser reads them. ``kind`` is ``"struct"`` (ref is the
        field the default comes from), ``"literal"`` (ref is the C++ token) or
        ``"none"`` (read by subscript).
    struct_refs : dict
        ``{dotted key: set of fields}`` from every ``getWithDefault(..., config.X)``
        read of the key, not only the first.
    """

    def __init__(self, body: str, alias: Dict[str, str], sections: Set[str],
                 found: Dict[str, Tuple[str, Optional[str]]],
                 struct_refs: Dict[str, Set[str]]) -> None:
        self.body = body
        self.alias = alias
        self.sections = sections
        self.found = found
        self.struct_refs = struct_refs


def _scan_reads(body: str) -> _Reads:
    """Find every key ``loadFromYAML`` reads, and how.

    Parameters
    ----------
    body : str
        Text of ``loadFromYAML`` with comments removed (:func:`_load_body`).

    Returns
    -------
    _Reads
        Aliases, sections and reads.

    Raises
    ------
    ValueError
        If a node alias cannot be resolved to a section, or an alias is bound
        twice.
    """
    alias = {}
    sections = set()
    found = {}
    struct_refs = {}
    section_aliases = _section_aliases(body)
    for match in _TOKEN_RE.finditer(body):
        if match.group(1):
            base = match.group(2)
            prefix = "" if base == "root" else alias.get(base, "?" + base)
            full = (prefix + "." if prefix else "") + match.group(3)
            if match.group(1) in section_aliases:
                alias[match.group(1)] = full
                sections.add(full)
            else:
                # A key bound to a name is recorded as a direct read. The alias
                # is not registered, so a later subscript on it adds no key.
                found.setdefault(full, ("none", None))
        elif match.group(4):
            node = alias.get(match.group(4), "?" + match.group(4))
            key = f"{node}.{match.group(5)}"
            found.setdefault(key, ("struct", match.group(6)))
            struct_refs.setdefault(key, set()).add(match.group(6))
        elif match.group(7):
            node = alias.get(match.group(7), "?" + match.group(7))
            found.setdefault(f"{node}.{match.group(8)}", ("literal", match.group(9).strip()))
        elif match.group(10) and match.group(10) in alias:
            found.setdefault(f"{alias[match.group(10)]}.{match.group(11)}", ("none", None))

    unresolved = sorted({k.split(".")[0] for k in found if k.startswith("?")})
    if unresolved:
        raise ValueError(
            f"{_SOURCE}: could not resolve the YAML section for node alias(es) "
            f"{unresolved}; the parse would silently drop their keys"
        )
    return _Reads(body, alias, sections, found, struct_refs)


def parse_engine_config(repo_root):
    """Derive the config keys and their defaults from the C++ parser sources.

    Reads ``src/cpp/tools/config_parser.h`` (the defaults of the
    ``SimulationConfig`` fields) and the body of ``loadFromYAML`` in
    ``src/cpp/tools/config_parser.cpp`` (which key fills which field, or a
    literal default). Keys are read from ``getWithDefault(node, "key", ...)``
    calls and ``node["key"]`` subscripts, with sections bound as
    ``const auto& X = Y["Z"]``. A key read by subscript has no default.

    Parameters
    ----------
    repo_root : str or pathlib.Path
        Root of a PTM3D checkout.

    Returns
    -------
    defaults : dict
        ``{dotted key: default}`` for every key, None where there is no
        literal default.
    no_default : list of str
        Sorted keys read without a literal default.
    unparsed : list of tuple
        ``(key, C++ token)`` for defaults that are not plain literals. Their
        entry in ``defaults`` is None. Empty when the parse is complete.

    Raises
    ------
    ValueError
        If a node alias cannot be resolved to a section, an alias is bound
        twice, a default names a field that ``SimulationConfig`` lacks, the
        struct's braces do not balance, or ``struct SimulationConfig`` or
        ``loadFromYAML`` is not found.
    """
    root = Path(repo_root)
    header = (root / _HEADER).read_text()
    struct_defaults = _parse_struct_defaults(header)
    reads = _scan_reads(_load_body((root / _SOURCE).read_text()))
    found, sections = reads.found, reads.sections

    defaults = {}
    no_default = []
    unparsed = []
    for key in sorted(k for k in found if k not in sections):
        kind, ref = found[key]
        if kind == "struct":
            if ref not in struct_defaults:
                raise ValueError(
                    f"{_SOURCE}: '{key}' defaults to config.{ref}, which is not a "
                    f"field of SimulationConfig in {_HEADER}"
                )
            ok, value = _cxx_literal(struct_defaults[ref][1])
        elif kind == "literal":
            ok, value = _cxx_literal(ref)
        else:
            ok, value = True, None
            no_default.append(key)
        if not ok:
            unparsed.append((key, value))
            value = None
        defaults[key] = value

    return defaults, sorted(no_default), unparsed


# --------------------------------------------------------------------------
# Types, header docs, units and read conditions
# --------------------------------------------------------------------------

_DRIVER = "src/cpp/main/ptm_thermal_sim.cpp"

#: Python-side type names of C++ scalar member types.
_CXX_SCALARS = {
    "bool": "bool",
    "int": "int", "long": "int", "long long": "int", "size_t": "int",
    "unsigned": "int", "unsigned int": "int",
    "double": "float", "float": "float",
    "std::string": "str",
}

#: Bracketed text that is a unit: starts with a letter, no comma (which marks
#: a range such as [0, 2] or a list of units for several keys).
_UNIT_RE = re.compile(r"[A-Za-z][A-Za-z0-9^/\-. ]{0,39}")


def _schema_type(ctype: str, header_text: str) -> str:
    """Type name of a key from the C++ type of its field.

    Parameters
    ----------
    ctype : str
        C++ type, e.g. ``"double"`` or ``"std::vector<std::string>"``.
    header_text : str
        Text of ``config_parser.h``, to recognize a struct element type.

    Returns
    -------
    str
        ``"bool"``, ``"int"``, ``"float"``, ``"str"``, or ``"list[T]"`` with T
        one of those or ``"dict"`` for a list of structs.

    Raises
    ------
    ValueError
        If the type is none of these.
    """
    if ctype in _CXX_SCALARS:
        return _CXX_SCALARS[ctype]
    match = re.fullmatch(r"std::vector<\s*(.+?)\s*>", ctype)
    if match:
        elem = match.group(1)
        if elem in _CXX_SCALARS:
            return f"list[{_CXX_SCALARS[elem]}]"
        if re.search(r"\bstruct\s+" + re.escape(elem) + r"\s*\{", header_text):
            return "list[dict]"
    raise ValueError(f"{_HEADER}: no schema type for the C++ type {ctype!r}")


def _read_blocks(reads: _Reads, key: str) -> List[str]:
    """Bodies of the ``if (X["leaf"] ...) { ... }`` blocks that read ``key`` by subscript.

    Parameters
    ----------
    reads : _Reads
        Output of :func:`_scan_reads`.
    key : str
        Dotted key.

    Returns
    -------
    list of str
        One entry per such block, in source order.
    """
    section, leaf = key.rsplit(".", 1)
    blocks = []
    for name, dotted in reads.alias.items():
        if dotted != section:
            continue
        pattern = (r"if\s*\(\s*" + _WORD_L + re.escape(name)
                   + r'\["' + re.escape(leaf) + r'"\]')
        for match in re.finditer(pattern, reads.body):
            blocks.append((match.start(), _balanced_body(reads.body, match.start())))
    return [text for _, text in sorted(blocks)]


def _key_field(reads: _Reads, key: str, members: Dict[str, _Member]) -> Optional[str]:
    """Field of ``SimulationConfig`` a key fills, or None.

    The field of a ``getWithDefault(node, "key", config.X)`` read is X. A key
    read by subscript fills a ``config.X`` that is assigned, cleared or
    appended to inside its ``if (node["key"])`` blocks: the one whose name is
    the key's last part, otherwise the first, provided every such field has
    the same C++ type (``semi_axes_km`` fills ``semi_axis_a_km``, ``_b_``
    and ``_c_``).

    Parameters
    ----------
    reads : _Reads
        Output of :func:`_scan_reads`.
    key : str
        Dotted key.
    members : dict
        Output of :func:`_scan_header_members`.

    Returns
    -------
    str or None
        Dotted field, None for a key read only with a literal default.

    Raises
    ------
    ValueError
        If ``getWithDefault`` reads the key into two different fields, or a
        subscript read fills fields of different types and none is named
        after the key.
    """
    refs = reads.struct_refs.get(key, set())
    if len(refs) > 1:
        raise ValueError(f"{_SOURCE}: {key!r} is read into several fields {sorted(refs)}")
    if refs:
        return next(iter(refs))
    target = re.compile(r"config\.([\w.]+?)(?=\s*=(?!=)|\.clear\(|\.push_back\()")
    filled = []
    for block in _read_blocks(reads, key):
        filled.extend(m.group(1) for m in target.finditer(block) if m.group(1) not in filled)
    if not filled:
        return None
    leaf = key.rsplit(".", 1)[1]
    named = [f for f in filled if f.rsplit(".", 1)[-1] == leaf]
    if named:
        return named[0]
    types = {members[f].ctype if f in members else None for f in filled}
    if len(types) > 1:
        raise ValueError(f"{_SOURCE}: {key!r} is read by subscript into fields of "
                         f"different types {filled}; none is named after the key")
    return filled[0]


def _mentions(text: str, names: Sequence[str]) -> bool:
    """True if ``text`` names any of ``names`` as a whole identifier."""
    return any(re.search(_WORD_L + re.escape(n) + r"(?![A-Za-z0-9_])", text) for n in names)


def _member_doc(member: _Member, names: Sequence[str]) -> str:
    """Header comment of a field: its block (when it owns it or the block names it), then its trailing comment.

    Parameters
    ----------
    member : _Member
        The field.
    names : sequence of str
        The field's name and the YAML key's last part.

    Returns
    -------
    str
        The comment text, ``""`` if the header has none for this field.
    """
    parts = []
    if member.block and (member.owns_block or _mentions(member.block, names)):
        parts.append(member.block)
    if member.trailing:
        parts.append(member.trailing)
    return "\n".join(parts)


def _units(text: str) -> List[str]:
    """Bracketed units in ``text`` that pass :data:`_UNIT_RE`, in order."""
    # A bracket right after an identifier is a subscript (flux[t]), not a unit.
    return [u for u in re.findall(r"(?<![\w\]])\[([^\[\]]{1,40})\]", text)
            if _UNIT_RE.fullmatch(u)]


def _member_units(member: _Member, names: Sequence[str], shares_block: bool) -> str:
    """Units of a field, only where its header comment states them.

    In order: the one unit in the field's trailing comment; a unit right after
    the field's name or key in its comment (``ks, kd [W m^-1 K^-1]``,
    ``H_scale (key H) [m]``); the one unit in a block that documents this
    field alone. Otherwise ``""``.

    Parameters
    ----------
    member : _Member
        The field.
    names : sequence of str
        The field's name and the YAML key's last part.
    shares_block : bool
        True if another field of the run also takes the block as its doc.

    Returns
    -------
    str
        The unit, e.g. ``"W m^-2"``, or ``""``.
    """
    trailing = _units(member.trailing)
    if len(trailing) == 1:
        return trailing[0]
    text = " ".join((member.block + " " + member.trailing).split())
    for name in names:
        match = re.search(_WORD_L + re.escape(name)
                          + r"(?:\s*,\s*\w+)*(?:\s*\(key \w+\))?\s*\[([^\[\]]{1,40})\]", text)
        if match and _UNIT_RE.fullmatch(match.group(1)):
            return match.group(1)
    if member.owns_block and not shares_block:
        block = sorted(set(_units(member.block)))
        if len(block) == 1:
            return block[0]
    return ""


def _generic_body_condition(header_text: str, driver_text: str,
                            field_key: Dict[str, str]) -> Tuple[Tuple[str, str], ...]:
    """When the engine uses ``generic_body``, from ``GenericBodyParams::isConfigured``.

    Reads the return expression of ``isConfigured()`` and of the predicates it
    calls, and checks that the driver builds the generic body under
    ``if (sim_config.generic_body.isConfigured())``.

    Parameters
    ----------
    header_text : str
        Text of ``config_parser.h``.
    driver_text : str
        Text of ``ptm_thermal_sim.cpp``.
    field_key : dict
        ``{dotted field: dotted key}``.

    Returns
    -------
    tuple of tuple
        ``((key, test), ...)``, any one of which puts a generic body in use.
        ``test`` is ``"set"`` (not empty) or ``">0"``.

    Raises
    ------
    ValueError
        If the predicates have another form, name a field no key fills, or the
        driver test is not found.
    """
    if not re.search(r"if\s*\(\s*sim_config\.generic_body\.isConfigured\(\)\s*\)", driver_text):
        raise ValueError(f"{_DRIVER}: the generic body is not built under "
                         f"sim_config.generic_body.isConfigured(); update the read_when parse")
    start = header_text.index("struct GenericBodyParams")
    struct = _balanced_body(header_text, start)
    methods = dict(re.findall(r"bool\s+(\w+)\(\)\s*const\s*\{\s*return\s+(.*?);\s*\}", struct, re.S))
    if "isConfigured" not in methods:
        raise ValueError(f"{_HEADER}: GenericBodyParams::isConfigured() not found")

    def terms(expr: str, depth: int = 0) -> List[Tuple[str, str]]:
        out = []
        for term in (t.strip() for t in expr.split("||")):
            empty = re.fullmatch(r"!\s*(\w+)\.empty\(\)", term)
            positive = re.fullmatch(r"(\w+)\s*>\s*0(?:\.0*)?", term)
            call = re.fullmatch(r"(\w+)\(\)", term)
            if empty or positive:
                field = "generic_body." + (empty or positive).group(1)
                if field not in field_key:
                    raise ValueError(f"{_HEADER}: isConfigured() tests {field}, which no key fills")
                out.append((field_key[field], "set" if empty else ">0"))
            elif call and call.group(1) in methods and depth < 4:
                out.extend(terms(methods[call.group(1)], depth + 1))
            else:
                raise ValueError(f"{_HEADER}: isConfigured() term {term!r} is not a form "
                                 f"this parse reads; update _generic_body_condition")
        return out

    return tuple(terms(methods["isConfigured"]))


def _check_generic_body_uses(driver_text: str, trigger_fields: Set[str],
                             struct_names: Set[str]) -> None:
    """Check that the driver reads ``generic_body`` only where a generic body is in use.

    Every ``X.generic_body.f`` in the driver (comments removed) with ``f`` a
    field or method of ``GenericBodyParams``, and every bare ``X.generic_body``
    with ``X`` declared as a ``SimulationConfig``, must be the
    ``isConfigured()`` call, a field of the in-use test itself (set from the
    command line, for example), or sit inside a block opened by
    ``if (X.generic_body.isConfigured())``. A block opened by the negated test
    is the built-in-body path and does not count. Other structs with a
    ``generic_body`` member (the run provenance) are not this one.

    Parameters
    ----------
    driver_text : str
        Text of ``ptm_thermal_sim.cpp``.
    trigger_fields : set of str
        Field names in the in-use test, e.g. ``{"name", "config_file"}``.
    struct_names : set of str
        Field and method names of ``GenericBodyParams``.

    Raises
    ------
    ValueError
        If any other use is found, since ``read_when`` would then be wrong.
    """
    code = _strip_comments(driver_text)
    guarded = []
    for match in re.finditer(r"if\s*\(\s*\w+\.generic_body\.isConfigured\(\)\s*\)", code):
        guarded.append((match.start(), match.start() + len(_balanced_body(code, match.start()))))
    config_names = set(re.findall(r"\bSimulationConfig\s*(?:const\s*)?[&*]?\s*(\w+)", code))
    for match in re.finditer(r"\b(\w+)\.generic_body\b(?:\.(\w+))?", code):
        owner, field = match.group(1), match.group(2)
        if field is None and owner not in config_names:
            continue
        if field is not None and field not in struct_names:
            continue
        if field == "isConfigured" or field in trigger_fields:
            continue
        if any(lo <= match.start() < hi for lo, hi in guarded):
            continue
        line = code.count("\n", 0, match.start()) + 1
        raise ValueError(f"{_DRIVER}:{line}: {match.group(0)} is used outside "
                         f"isConfigured(); read_when of the generic_body keys would be wrong")


def _condition_text(condition: Sequence[Tuple[str, str]]) -> str:
    """Plain-text form of a :func:`_generic_body_condition` result."""
    parts = [f"{key} set" if test == "set" else f"{key} > 0" for key, test in condition]
    joined = ", ".join(parts[:-1]) + " or " + parts[-1] if len(parts) > 1 else parts[0]
    return f"generic body in use ({joined}). Ignored on a built-in body."


def parse_engine_schema(repo_root: Union[str, Path]
                        ) -> Tuple[List[Tuple[str, str, str, str, str]], Tuple[Tuple[str, str], ...]]:
    """Derive the type, header doc, units and read condition of every config key.

    Reads the same sources as :func:`parse_engine_config`, and the driver
    ``src/cpp/main/ptm_thermal_sim.cpp`` for the read condition of the
    ``generic_body`` keys.

    - type: from the C++ type of the field the key fills. A key read with a
      literal default and no field takes the type of the literal. A key the
      parser checks with ``requireYamlSequence`` is a list.
    - doc: the ``//`` comment of the field in ``config_parser.h`` (see
      :func:`_member_doc`). ``""`` where the header has none. No text is made up.
    - units: only where that comment states them (see :func:`_member_units`).
    - read_when: for the ``generic_body`` keys other than those of the in-use
      test, the condition under which the engine uses them (checked against
      the driver by :func:`_check_generic_body_uses`). ``""`` for every other
      key, including keys whose header comment says they act only under
      another setting, because that condition is free text the parse cannot
      read reliably.

    Parameters
    ----------
    repo_root : str or pathlib.Path
        Root of a PTM3D checkout.

    Returns
    -------
    rows : list of tuple
        ``(key, type, doc, units, read_when)`` per key, in the order
        ``loadFromYAML`` first reads them.
    generic_body_in_use : tuple of tuple
        ``((key, test), ...)`` from :func:`_generic_body_condition`.

    Raises
    ------
    ValueError
        As :func:`parse_engine_config`, and if a type, field or condition
        cannot be derived.
    """
    root = Path(repo_root)
    header = (root / _HEADER).read_text()
    reads = _scan_reads(_load_body((root / _SOURCE).read_text()))
    members = _scan_header_members(header)
    keys = [k for k in reads.found if k not in reads.sections]

    fields = {key: _key_field(reads, key, members) for key in keys}
    field_key = {}
    for key, field in fields.items():
        if field is not None:
            if field not in members:
                raise ValueError(f"{_SOURCE}: '{key}' fills config.{field}, which is not a "
                                 f"field of SimulationConfig in {_HEADER}")
            field_key.setdefault(field, key)
    driver = (root / _DRIVER).read_text()
    condition = _generic_body_condition(header, driver, field_key)
    triggers = {key for key, _ in condition}
    gb_struct = _balanced_body(header, header.index("struct GenericBodyParams"))
    struct_names = {f.split(".", 1)[1] for f in members if f.startswith("generic_body.")}
    struct_names |= set(re.findall(r"\bbool\s+(\w+)\(\)\s*const", gb_struct))
    _check_generic_body_uses(driver, {fields[key].rsplit(".", 1)[-1] for key in triggers},
                             struct_names)

    # A block is shared when more than one field of its run takes it as doc.
    takers = {}
    for key in keys:
        field = fields[key]
        if field is None:
            continue
        member = members[field]
        names = (field.rsplit(".", 1)[-1], key.rsplit(".", 1)[-1])
        if member.block and (member.owns_block or _mentions(member.block, names)):
            takers[member.block] = takers.get(member.block, 0) + 1

    rows = []
    for key in keys:
        field = fields[key]
        if field is None:
            ref = reads.found[key][1]
            ok, value = _cxx_literal(ref)
            if not ok or value is None:
                raise ValueError(f"{_SOURCE}: no field and no literal default for {key!r}")
            kind_type = {bool: "bool", int: "int", float: "float", str: "str"}[type(value)]
            rows.append((key, kind_type, "", "", ""))
            continue
        member = members[field]
        ktype = _schema_type(member.ctype, header)
        sequence = re.compile(r'requireYamlSequence\(\s*\w+\["'
                              + re.escape(key.rsplit(".", 1)[1]) + r'"\]')
        if not ktype.startswith("list[") and any(
                sequence.search(block) for block in _read_blocks(reads, key)):
            # A list read element by element into scalar fields (semi_axes_km)
            ktype = f"list[{ktype}]"
        names = (field.rsplit(".", 1)[-1], key.rsplit(".", 1)[-1])
        doc = _member_doc(member, names)
        # A unit belongs to a number. A path key whose comment gives the unit
        # of the file's contents (output.depths_file) gets none.
        units = ""
        if ktype in ("int", "float", "list[int]", "list[float]"):
            units = _member_units(member, names, takers.get(member.block, 0) > 1)
        read_when = ""
        if key.startswith("generic_body.") and key not in triggers:
            read_when = _condition_text(condition)
        rows.append((key, ktype, doc, units, read_when))
    return rows, condition


# --------------------------------------------------------------------------
# Regeneration
# --------------------------------------------------------------------------

_GENERATED_HEADER = '''\
"""Engine config keys and defaults -- GENERATED, do not edit by hand.

Derived from src/cpp/tools/config_parser.{{h,cpp}} by

    python3 -m ptm.engine_config --regenerate

src/python/tests/test_config_parity.py re-derives this from the C++ sources on
every run and fails if the two disagree, so an engine-side change to a default
shows up as a test failure and a diff to this file rather than as a Python
layer that quietly believes the old value.

{count} keys across {nsections} sections.
"""

#: Sections the parser reads at the top level of the YAML.
ENGINE_SECTIONS = {sections}

#: Keys read without a literal default: sequences, a size_t read directly, and
#: one nested list. Their entry in ENGINE_DEFAULTS is None, which means "no
#: default in the parser", not "defaults to null".
KEYS_WITHOUT_DEFAULT = {nodefault}

#: {{dotted YAML key: engine default}}. Every key is optional -- the parser has
#: no required key and an empty config file is valid.
ENGINE_DEFAULTS = {defaults}
'''


def _render_tuple(items):
    """Python source of a tuple literal, one item per line."""
    if not items:
        return "()"
    return "(\n" + "".join(f"    {item!r},\n" for item in items) + ")"


def _render_dict(mapping):
    """Python source of a dict literal sorted by key, one item per line."""
    if not mapping:
        return "{}"
    return "{\n" + "".join(
        f"    {key!r}: {mapping[key]!r},\n" for key in sorted(mapping)
    ) + "}"


def _render_module(defaults, no_default):
    """Source text of ``engine_defaults.py`` for a parsed table."""
    sections = sorted({k.split(".")[0] for k in defaults})
    return _GENERATED_HEADER.format(
        count=len(defaults),
        nsections=len(sections),
        sections=_render_tuple(sections),
        nodefault=_render_tuple(no_default),
        defaults=_render_dict(defaults),
    )


_SCHEMA_HEADER = '''\
"""Engine config key types, header docs, units and read conditions -- GENERATED, do not edit by hand.

Derived from src/cpp/tools/config_parser.{{h,cpp}} and the generic-body test in
src/cpp/main/ptm_thermal_sim.cpp by

    python3 -m ptm.engine_config --regenerate

which also writes ptm/engine_defaults.py. The defaults are kept there only, and
ptm.config.schema() joins the two. src/python/tests/test_config_parity.py
re-derives this file on every run and fails if it differs.

{count} keys.
"""

#: Any one of these puts a generic body in use, from
#: GenericBodyParams::isConfigured(). ("set" = not empty, ">0" = positive.)
GENERIC_BODY_IN_USE = {condition}

#: (key, type, doc, units, read_when) per key, in the order loadFromYAML first
#: reads them. doc is the header comment of the key's field, "" where the header
#: has none. units are given only where that comment states them.
KEY_ROWS = {rows}
'''


def _render_rows(rows: Sequence[Tuple[str, str, str, str, str]]) -> str:
    """Python source of the schema rows, one key per block of lines."""
    out = ["("]
    for key, ktype, doc, units, read_when in rows:
        out.append(f"    ({key!r}, {ktype!r},")
        out.append(f"     {doc!r},")
        out.append(f"     {units!r}, {read_when!r}),")
    out.append(")")
    return "\n".join(out)


def _render_schema_module(rows: Sequence[Tuple[str, str, str, str, str]],
                          condition: Sequence[Tuple[str, str]]) -> str:
    """Source text of ``engine_schema.py`` for a parsed schema."""
    return _SCHEMA_HEADER.format(
        count=len(rows),
        condition=_render_tuple(condition),
        rows=_render_rows(rows),
    )


def _main(argv=None):
    """Check or regenerate ``engine_defaults.py`` and ``engine_schema.py``.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments, default ``sys.argv[1:]``.

    Returns
    -------
    int
        0 if both files are current or were rewritten, 1 if either is out of date.
    """
    parser = argparse.ArgumentParser(
        description="Regenerate or check ptm/engine_defaults.py and ptm/engine_schema.py "
                    "against the C++ parser.")
    parser.add_argument("--repo-root", default=None,
                        help="PTM3D checkout (default: found by walking up from this file)")
    parser.add_argument("--regenerate", action="store_true",
                        help="rewrite both files from the C++ sources")
    args = parser.parse_args(argv)

    from . import paths
    root = Path(args.repo_root) if args.repo_root else paths.find_repo_root(Path(__file__))
    if root is None:
        parser.error("no PTM3D checkout found; pass --repo-root")

    defaults, no_default, unparsed = parse_engine_config(root)
    for key, token in unparsed:
        sys.stderr.write(f"[ptm] {key}: default {token!r} is not a plain literal\n")

    rows, condition = parse_engine_schema(root)
    outputs = (
        (Path(__file__).with_name("engine_defaults.py"), _render_module(defaults, no_default)),
        (Path(__file__).with_name("engine_schema.py"), _render_schema_module(rows, condition)),
    )
    if args.regenerate:
        for target, rendered in outputs:
            target.write_text(rendered)
            print(f"wrote {target} ({len(defaults)} keys)")
        return 0

    status = 0
    for target, rendered in outputs:
        current = target.read_text() if target.exists() else ""
        if current == rendered:
            print(f"{target.name} is current ({len(defaults)} keys)")
        else:
            print(f"{target.name} is STALE; rerun with --regenerate", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(_main())
