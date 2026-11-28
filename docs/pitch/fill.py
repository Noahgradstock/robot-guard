"""Fill the {{KEY}} placeholders in the pitch documents from measured result files.

Numbers are never typed by hand. Each numeric key is mapped to a value inside a JSON
file (normally under ``results/`` or a run's ``derived/``), and this script reads it.
Only the keys in ``TEXT_KEYS`` (links and the disclosure line) may be given as text.

Usage (from the repo root)::

    uv run python docs/pitch/fill.py --map docs/pitch/numbers.map.json          # dry run: report
    uv run python docs/pitch/fill.py --map docs/pitch/numbers.map.json --write  # writes docs/pitch/build/
    uv run python docs/pitch/fill.py --check                                     # list keys still open

Map format (one entry per key)::

    {"N1_V0_FA": {"file": "results/paired.json", "paths": {"k": "v0.false_allow.k", "n": "v0.n"},
                  "fmt": "{k}/{n}"},
     "S1_JAW_CM": {"file": "examples/runs/nurse-v0/derived/incidents.json",
                   "paths": {"d": "0.facts.witness_depth_m"}, "fmt": "{d:.1f}", "scale": {"d": 100}},
     "VIDEO_URL": {"text": "https://..."}}

A path is dot-separated; integer parts index lists. A ``.jsonl`` file (a run's ``events.jsonl``)
is read as a list of its lines, so ``16.data.plan.n`` is line 16 (from 0); pin it with ``require``. ``scale`` multiplies a value first
(m -> cm is 100) and must be a power of ten. ``require`` (``{"0.type": "BLOCK"}``) pins facts in the
same file that must hold, e.g. which list element a path reads. ``fmt`` may only reference the path
names, each exactly once or more, and its literal text may not contain digits, so a number can never
be typed into the format. The templates are never edited: filled copies go to ``build/`` (HTML
values are escaped).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import string
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PITCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = PITCH_DIR.parents[1]
TEMPLATES = ("PITCH.md", "FINALIST_TALK.md", "QA.md", "VIDEO_SCRIPT.md", "ONE_PAGER.md", "slides.html")
PLACEHOLDER_RE = re.compile(r"\{\{([A-Z0-9_]+)\}\}")
TEXT_KEYS = frozenset({"VIDEO_URL", "REPO_URL", "AGENT_SOURCE", "REAL_ARM_STATUS"})
# The disclosure must be one of these, word for word.
AGENT_SOURCES = frozenset({"replayed from a scripted fixture",
                           "made live by a Claude Code session (Opus) via arm_session"})
ENTRY_FIELDS = frozenset({"file", "paths", "fmt", "scale", "require"})
SCALES = frozenset(10.0 ** k for k in range(-6, 7))
FIELD_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
FORMAT_SPEC_RE = re.compile(r",?(\.\d{1,3})?[dfg%]?")


class FillError(ValueError):
    """A map entry cannot be resolved to a measured value."""


@dataclass(frozen=True)
class Resolved:
    key: str
    value: str
    source: str


def declared_keys(placeholders_md: Path = PITCH_DIR / "PLACEHOLDERS.md") -> set[str]:
    """Keys declared in PLACEHOLDERS.md (the table's first column, written as `KEY`)."""
    text = placeholders_md.read_text(encoding="utf-8")
    return set(re.findall(r"^\|\s*`([A-Z0-9_]+)`\s*\|", text, flags=re.MULTILINE))


def used_keys(paths: list[Path]) -> dict[str, set[str]]:
    """Map each placeholder key to the template files that use it."""
    usage: dict[str, set[str]] = {}
    for path in paths:
        for key in PLACEHOLDER_RE.findall(path.read_text(encoding="utf-8")):
            usage.setdefault(key, set()).add(path.name)
    return usage


def _walk(doc: Any, dotted: str) -> Any:
    node = doc
    for part in dotted.split("."):
        if isinstance(node, list):
            if not part.lstrip("-").isdigit():
                raise FillError(f"path part {part!r} indexes a list but is not an integer")
            idx = int(part)
            if not -len(node) <= idx < len(node):
                raise FillError(f"index {idx} out of range in {dotted!r}")
            node = node[idx]
        elif isinstance(node, Mapping):
            if part not in node:
                raise FillError(f"key {part!r} missing in {dotted!r}")
            node = node[part]
        else:
            raise FillError(f"cannot descend into {type(node).__name__} at {part!r} in {dotted!r}")
    return node


def _number(value: Any, where: str) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FillError(f"{where} is {type(value).__name__}, expected a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise FillError(f"{where} is not finite ({value})")
    return value


def _resolve_text(key: str, entry: Mapping[str, Any]) -> Resolved:
    if key not in TEXT_KEYS:
        raise FillError(f"{key}: only {sorted(TEXT_KEYS)} may be given as text; numbers come from files")
    if set(entry) != {"text"}:
        raise FillError(f"{key}: a text entry has only the field 'text'")
    text = entry["text"]
    if not isinstance(text, str) or not text.strip():
        raise FillError(f"{key}: text must be a non-empty string")
    if key == "AGENT_SOURCE" and text not in AGENT_SOURCES:
        raise FillError(f"{key}: must be one of {sorted(AGENT_SOURCES)}")
    return Resolved(key, text, "text")


def check_entry(key: str, entry: Mapping[str, Any]) -> None:
    """Static checks on a numeric entry, before any file is read.

    The format may only reference the path names (no attribute or index access, no conversion),
    must use every path, and its literal text may not contain digits: otherwise a number could be
    typed into ``fmt`` and look measured.
    """
    unknown = set(entry) - ENTRY_FIELDS
    if unknown:
        raise FillError(f"{key}: unknown fields {sorted(unknown)}")
    rel, paths, fmt = entry.get("file"), entry.get("paths"), entry.get("fmt")
    if not isinstance(rel, str) or not isinstance(paths, Mapping) or not paths or not isinstance(fmt, str):
        raise FillError(f"{key}: entry needs 'file' (str), 'paths' (non-empty object) and 'fmt' (str)")
    if not all(isinstance(n, str) and FIELD_NAME_RE.fullmatch(n) and isinstance(p, str) and p
               for n, p in paths.items()):
        raise FillError(f"{key}: path names must be identifiers and paths non-empty strings")
    try:
        parts = list(string.Formatter().parse(fmt))
    except ValueError as exc:
        raise FillError(f"{key}: fmt {fmt!r} does not match paths ({exc})") from exc
    used: set[str] = set()
    for literal, field, spec, conversion in parts:
        if re.search(r"\d", literal):
            raise FillError(f"{key}: fmt {fmt!r} has digits in its literal text; numbers come from files")
        if field is None:
            continue
        if field not in paths or conversion is not None or not FORMAT_SPEC_RE.fullmatch(spec or ""):
            raise FillError(f"{key}: fmt {fmt!r} does not match paths (field {field!r}, spec {spec!r})")
        used.add(field)
    if used != set(paths):
        raise FillError(f"{key}: fmt {fmt!r} does not match paths (unused: {sorted(set(paths) - used)})")
    scale = entry.get("scale", {})
    if not isinstance(scale, Mapping) or not set(scale) <= set(paths):
        raise FillError(f"{key}: scale must map path names to powers of ten")
    for name, factor in scale.items():
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or float(factor) not in SCALES:
            raise FillError(f"{key}: scale.{name}={factor!r} is not a power of ten (unit conversion only)")
    require = entry.get("require", {})
    if not isinstance(require, Mapping) or not all(isinstance(p, str) and p for p in require):
        raise FillError(f"{key}: require must map dotted paths to expected values")


def _load_json(key: str, rel: str, root: Path) -> Any:
    source = (root / rel).resolve()
    if not source.is_relative_to(root.resolve()):
        raise FillError(f"{key}: {rel} is outside the repository")
    if not source.is_file():
        raise FillError(f"{key}: result file {rel} does not exist (run the measurement first)")
    try:
        text = source.read_text(encoding="utf-8")
        if source.suffix == ".jsonl":  # a black-box chain: one event per line, indexed from 0
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise FillError(f"{key}: {rel} is not valid JSON ({exc.msg})") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise FillError(f"{key}: cannot read {rel} ({exc})") from exc


def resolve(key: str, entry: Mapping[str, Any], root: Path = REPO_ROOT) -> Resolved:
    """Resolve one map entry to its display string, reading numbers from the named file."""
    if "text" in entry:
        return _resolve_text(key, entry)
    check_entry(key, entry)
    rel, paths, fmt = entry["file"], entry["paths"], entry["fmt"]
    doc = _load_json(key, rel, root)
    for dotted, expected in entry.get("require", {}).items():
        actual = _walk(doc, dotted)
        if actual != expected or type(actual) is not type(expected):
            raise FillError(f"{key}: require {rel}#{dotted} == {expected!r}, but it is {actual!r}")

    scale: Mapping[str, Any] = entry.get("scale", {})
    values: dict[str, float | int] = {}
    for name, dotted in paths.items():
        where = f"{key}: {rel}#{dotted}"
        value = _number(_walk(doc, dotted), where)
        if name in scale:
            value = _number(value * scale[name], f"{where} scaled")
        values[name] = value
    try:
        rendered = fmt.format(**values)
    except (KeyError, ValueError, IndexError, TypeError) as exc:
        raise FillError(f"{key}: fmt {fmt!r} does not match paths ({exc})") from exc
    return Resolved(key, rendered, f"{rel}#" + ",".join(f"{n}={p}" for n, p in paths.items()))


def resolve_all(mapping: Mapping[str, Any], root: Path = REPO_ROOT,
                declared: set[str] | None = None) -> tuple[dict[str, Resolved], list[str]]:
    """Resolve every entry; collect errors instead of stopping at the first one."""
    declared = declared_keys() if declared is None else declared
    done: dict[str, Resolved] = {}
    errors: list[str] = []
    for key, entry in mapping.items():
        if key.startswith("_"):
            continue  # comment fields such as "_note"
        if key not in declared:
            errors.append(f"{key}: not declared in PLACEHOLDERS.md (typo?)")
            continue
        if not isinstance(entry, Mapping):
            errors.append(f"{key}: entry must be an object")
            continue
        try:
            done[key] = resolve(key, entry, root)
        except FillError as exc:
            errors.append(str(exc))
    return done, errors


def render(text: str, values: Mapping[str, Resolved], *, as_html: bool = False) -> str:
    """Replace known placeholders; unknown ones stay visible as {{KEY}}. HTML values are escaped."""
    def sub(m: re.Match[str]) -> str:
        res = values.get(m.group(1))
        if res is None:
            return m.group(0)
        return html.escape(res.value) if as_html else res.value
    return PLACEHOLDER_RE.sub(sub, text)


def _templates() -> list[Path]:
    return [PITCH_DIR / name for name in TEMPLATES]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--map", type=Path, help="JSON map from placeholder key to result file/path")
    parser.add_argument("--write", action="store_true", help="write filled copies to docs/pitch/build/")
    parser.add_argument("--strict", action="store_true", help="exit 1 if any placeholder stays open")
    parser.add_argument("--check", action="store_true", help="only list the keys used by the templates")
    args = parser.parse_args(argv)

    usage = used_keys(_templates())
    undeclared = sorted(set(usage) - declared_keys())
    if undeclared:
        print(f"ERROR undeclared placeholders (add them to PLACEHOLDERS.md): {undeclared}", file=sys.stderr)
        return 1
    if args.check or args.map is None:
        for key in sorted(usage):
            print(f"{key:28s} {', '.join(sorted(usage[key]))}")
        return 0

    try:
        mapping = json.loads(args.map.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR cannot read map {args.map}: {exc}", file=sys.stderr)
        return 1
    if not isinstance(mapping, Mapping):
        print("ERROR map must be a JSON object", file=sys.stderr)
        return 1
    values, errors = resolve_all(mapping)
    for err in errors:
        print(f"ERROR {err}", file=sys.stderr)
    for res in sorted(values.values(), key=lambda r: r.key):
        print(f"{res.key:28s} = {res.value:24s} <- {res.source}")
    still_open = sorted(set(usage) - set(values))
    if still_open:
        print(f"OPEN {len(still_open)}: {', '.join(still_open)}")

    if args.write:
        out_dir = PITCH_DIR / "build"
        out_dir.mkdir(exist_ok=True)
        for path in _templates():
            filled = render(path.read_text(encoding="utf-8"), values, as_html=path.suffix == ".html")
            (out_dir / path.name).write_text(filled, encoding="utf-8")
        print(f"wrote {len(TEMPLATES)} files to {out_dir.relative_to(REPO_ROOT)}")
    if errors or (args.strict and still_open):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
