"""Config keys the engine reads from a YAML file, and their defaults.

``ConfigParser::loadFromYAML`` in ``src/cpp/tools/config_parser.cpp`` defines
which keys exist. No key is required, and a key the parser does not read has no
effect (the engine warns about it). This module derives the keys and defaults
from the C++ sources by a textual parse, and :data:`ENGINE_DEFAULTS` in
``ptm.engine_defaults`` holds the result committed. ``test_config_parity``
re-derives the table and fails when the two differ, or when the parse finds
too few keys or a different set of sections. Regenerate the table with
``python3 -m ptm.engine_config --regenerate``.
"""

from __future__ import annotations

import argparse

import re
import sys
from pathlib import Path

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
    """C++ source text with ``//`` and ``/* */`` comments removed."""
    text = re.sub(r"//[^\n]*", "", text)
    return re.sub(r"/\*.*?\*/", "", text, flags=re.S)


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
    start = header_text.index("struct SimulationConfig")
    brace = header_text.index("{", start)
    depth = 0
    body = None
    for i in range(brace, len(header_text)):
        if header_text[i] == "{":
            depth += 1
        elif header_text[i] == "}":
            depth -= 1
            if depth == 0:
                body = header_text[brace + 1:i]
                break
    if body is None:
        raise ValueError(f"{_HEADER}: struct SimulationConfig is not brace-balanced")

    frames = [{}]
    for raw in _strip_comments(body).splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("struct ") and line.endswith("{"):
            frames.append({})
            continue
        if line.startswith("}") and line.endswith(";") and len(frames) > 1:
            instance = line[1:-1].strip()
            closed = frames.pop()
            for name, value in closed.items():
                frames[-1][f"{instance}.{name}" if instance else name] = value
            continue
        if not line.endswith(";"):
            continue
        statement = line[:-1]
        if "=" in statement:
            decl, default = statement.split("=", 1)
            default = default.strip()
        else:
            decl, default = statement, None
        tokens = decl.replace("*", " ").split()
        if len(tokens) < 2:
            continue
        name = tokens[-1]
        if not re.fullmatch(r"[A-Za-z_]\w*", name):
            continue
        frames[-1][name] = (" ".join(tokens[:-1]), default)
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
    source = (root / _SOURCE).read_text()

    struct_defaults = _parse_struct_defaults(header)

    # Only the body of loadFromYAML is read. The functions after it
    # (saveToYAML, validate, overrideFromCommandLine) may bind the same alias
    # names, which _section_aliases rejects.
    start = source.index("SimulationConfig ConfigParser::loadFromYAML")
    body = _strip_comments(_balanced_body(source, start))

    alias = {}
    sections = set()
    found = {}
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
            found.setdefault(f"{node}.{match.group(5)}", ("struct", match.group(6)))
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


def _main(argv=None):
    """Check or regenerate ``engine_defaults.py``.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments, default ``sys.argv[1:]``.

    Returns
    -------
    int
        0 if the file is current or was rewritten, 1 if it is out of date.
    """
    parser = argparse.ArgumentParser(
        description="Regenerate or check ptm/engine_defaults.py against the C++ parser.")
    parser.add_argument("--repo-root", default=None,
                        help="PTM3D checkout (default: found by walking up from this file)")
    parser.add_argument("--regenerate", action="store_true",
                        help="rewrite ptm/engine_defaults.py from the C++ sources")
    args = parser.parse_args(argv)

    from . import paths
    root = Path(args.repo_root) if args.repo_root else paths.find_repo_root(Path(__file__))
    if root is None:
        parser.error("no PTM3D checkout found; pass --repo-root")

    defaults, no_default, unparsed = parse_engine_config(root)
    for key, token in unparsed:
        sys.stderr.write(f"[ptm] {key}: default {token!r} is not a plain literal\n")

    target = Path(__file__).with_name("engine_defaults.py")
    rendered = _render_module(defaults, no_default)
    if args.regenerate:
        target.write_text(rendered)
        print(f"wrote {target} ({len(defaults)} keys)")
        return 0

    current = target.read_text() if target.exists() else ""
    if current == rendered:
        print(f"engine_defaults.py is current ({len(defaults)} keys)")
        return 0
    print("engine_defaults.py is STALE; rerun with --regenerate", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(_main())
