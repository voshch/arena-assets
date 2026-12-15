"""Pieces the semantic proposal commands share: Gemini options, the name pass, the review file and failures."""

import enum
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import typer
import yaml

from arena_assets.semantic import seats

NAMES_PER_REQUEST = 50


class Thinking(enum.StrEnum):
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


def fail(group: str, message: str) -> typer.Exit:
    typer.echo(f"arena-assets semantic {group}: {message}", err=True)
    return typer.Exit(1)


def usage(gemini: seats.Gemini) -> str:
    usage = gemini.usage
    return f"{usage['requests']} requests, {usage['input']} input, {usage['output']} output and {usage['thinking']} thinking tokens (thinking is billed as output)"


def describe(asset: str, path: Path) -> str:
    data = yaml.safe_load(path.read_text()) or {}
    return f"{asset}: {data.get('desc', '')}"


def read_proposals(group: str, out: Path, noun: str) -> dict:
    """The proposals file out holds, empty when it does not exist yet, failing on an unreadable one or one in a missing directory."""
    if not out.parent.is_dir():
        raise fail(group, f"--out {out} is in a missing directory, create {out.parent} first")
    try:
        proposals = (yaml.safe_load(out.read_text()) or {}) if out.is_file() else {}
    except yaml.YAMLError as e:
        raise fail(group, f"--out {out} exists but is not YAML ({e}), pass a new file or a proposals file 'propose' wrote") from None
    if not isinstance(proposals, dict):
        raise fail(group, f"--out {out} exists but does not map asset paths to {noun}, pass a new file or a proposals file 'propose' wrote")
    return proposals


def name_pass(gemini: seats.Gemini, group: str, prompt: str, schema: Mapping[str, object], parse: Callable[[Mapping[str, object], Sequence[str]], set[str]], assets: Sequence[str], files: Mapping[str, Path], hint: str) -> set[str]:
    """Assets the model answers yes for, asked in batches."""
    chosen: set[str] = set()
    for start in range(0, len(assets), NAMES_PER_REQUEST):
        batch = list(assets[start : start + NAMES_PER_REQUEST])
        listing = "\n".join(describe(asset, files[asset]) for asset in batch)
        try:
            answer = gemini.ask([prompt, listing], schema)
        except Exception as e:
            raise fail(group, f"name pass request for objects {start + 1} to {start + len(batch)} of {len(assets)} failed, {e!r}. Check GEMINI_API_KEY, --model and the quota, or {hint} to skip the name pass") from None
        chosen |= parse(answer, batch)
    return chosen
