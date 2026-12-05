# SPDX-FileCopyrightText: 2026 Jan Owoc
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scenario YAML or JSON text, or a YAML file -> a validated Scenario.

Three entry points, and they are for different callers.
:meth:`Scenario.model_validate` takes a mapping that is already in memory — a
test fixture, a scenario built in code. :func:`load_scenario` takes a path, and
is what a human's file goes through. :func:`scenario_from_text` takes text
already in memory (a request body), in YAML or JSON, with the same refusals as
a file; :func:`load_scenario` is the file path to it.

The difference is not only where the bytes come from. A YAML *file* can express
one thing a mapping cannot: the same key twice. ``yaml.safe_load`` keeps the
last of a repeated key and says nothing, so::

    asset_classes:
      equity: {real_mean: 0.05, vol: 0.16, ...}
      bonds:  {real_mean: 0.01, vol: 0.05, ...}
      equity: {real_mean: 0.02, vol: 0.04, ...}

parses to two classes with the third silently overwriting the first, and every
correlation and allocation below it now means something else. The schema cannot
catch that: by the time it sees a dict the duplicate is gone. So the parse here
rejects it, which is also the only place the scenario's "asset class names are
unique" rule can be enforced at all.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import ValidationError

from engine.params.loader import DuplicateYamlKeyError, YamlMergeKeyError, parse_yaml
from engine.scenario.schema import Scenario

__all__ = [
    "MAX_DOCUMENT_CHARACTERS",
    "MAX_DOCUMENT_VALUES",
    "MAX_REPORTED_ERRORS",
    "DuplicateKeyError",
    "InvalidScenarioError",
    "MalformedScenarioFileError",
    "ScenarioError",
    "ScenarioFileMissingError",
    "ScenarioFileUnreadableError",
    "load_scenario",
    "scenario_from_text",
    "validation_message",
]

# How much a scenario document may hold once each alias is expanded: values (the
# committed example holds 140) and characters of text, counting every string, every
# text or bytes key and every alias repeat (the example holds about 1,200). Merge keys are
# refused by the parser, engine.params.loader.parse_yaml.
MAX_DOCUMENT_VALUES = 100_000
MAX_DOCUMENT_CHARACTERS = 1_000_000

# How many validation errors a message lists; a body under every cap can still produce
# hundreds of thousands, and the message would be tens of megabytes.
MAX_REPORTED_ERRORS = 20

# How much of a key a message shows: a key that is not text, or a repeated JSON key.
_KEY_SHOWN_CHARACTERS = 40


class ScenarioError(Exception):
    """Base class for failures loading a scenario or checking it against its params."""


class ScenarioFileMissingError(ScenarioError):
    """No file is found at the path given (ENOENT or ENOTDIR), or a directory is there."""


class ScenarioFileUnreadableError(ScenarioError):
    """Reading the path given failed with an ``OSError`` other than ENOENT, ENOTDIR or EISDIR.

    For instance EACCES, when the file or a directory on the way to it refuses; ELOOP; or
    ENAMETOOLONG. A file may or may not exist at the path.
    """


class MalformedScenarioFileError(ScenarioError):
    """The text is not YAML or JSON, or its top level is not a mapping.

    Also raised when a document refers to itself through a YAML alias, holds more
    than :data:`MAX_DOCUMENT_VALUES` values or :data:`MAX_DOCUMENT_CHARACTERS` characters
    of text once its aliases are expanded, or is JSON
    that Python refuses (an integer too long to convert, nesting too deep), and when
    a file is not UTF-8. And raised when a mapping key is not text (a ``!!binary``
    key, or an unquoted ``2`` or ``true``; the keys of an ``!!omap`` or ``!!pairs`` are
    not checked for text) or a value is a set (``!!set``); only the first, in the order the
    parsed document holds them, is reported.

    Unlike a parameter file, an *empty* scenario file is malformed rather than
    a stub awaiting values. A parameter file with no values is the expected
    state of a tax year nobody has transcribed yet; a scenario with no values
    describes no household.
    """


class DuplicateKeyError(MalformedScenarioFileError):
    """The same key appears twice in one YAML mapping or JSON object.

    Accepted by both parsers and almost never intended. The parser would keep one
    and discard the rest without a word.
    """


class InvalidScenarioError(ScenarioError):
    """The text parsed but does not describe a valid scenario.

    Wraps the underlying :class:`pydantic.ValidationError`, which stays
    reachable as ``__cause__``, and adds the one thing it cannot know: which
    source the fields it names are in (a file path, or the request body). A run may
    load several scenarios, and a report of ``household.persons.0.birth_month``
    without its source sends the reader looking through all of them.
    """


def load_scenario(path: str | Path) -> Scenario:
    """Read, parse, and validate the scenario file at ``path``.

    Args:
        path: Path to a scenario YAML file. May be a ``*.local.yaml`` file,
            which is gitignored, so a real household's figures need never be
            committed.

    Returns:
        The validated, deeply immutable :class:`Scenario`.

    Raises:
        ScenarioFileMissingError: No file is found at ``path`` (ENOENT or ENOTDIR), or a
            directory is there.
        ScenarioFileUnreadableError: The read fails with any other ``OSError``, such as
            EACCES, ELOOP or ENAMETOOLONG. The message gives the operating system's reason,
            or the exception's own text when it carries none.
        MalformedScenarioFileError: Not valid UTF-8, not parseable as YAML, top level is not
            a mapping, a mapping repeats a key or uses a merge key (``<<``), the document
            refers to itself through a YAML alias, or it holds more than
            ``MAX_DOCUMENT_VALUES`` values counting each value an alias repeats, or more
            than ``MAX_DOCUMENT_CHARACTERS`` characters of text counting text and bytes keys
            and each string an alias repeats; or a mapping key is not text (an ``!!omap`` or
            ``!!pairs`` key aside), or a value is a set (``!!set``).
        InvalidScenarioError: Parsed, but a validation rule rejects it. The
            message names the offending field and this file.
    """
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ScenarioFileMissingError(f"No scenario file at {source}.") from exc
    except IsADirectoryError as exc:
        raise ScenarioFileMissingError(f"{source} is a directory, not a scenario file.") from exc
    except OSError as exc:
        raise ScenarioFileUnreadableError(
            f"Cannot read the scenario file at {source}: {exc.strerror or exc}."
        ) from exc
    except UnicodeDecodeError as exc:
        raise MalformedScenarioFileError(
            f"{source} is not valid UTF-8: {exc}. Save it as UTF-8."
        ) from exc
    return scenario_from_text(text, str(source), syntax="yaml")


def validation_message(exc: ValidationError) -> str:
    """``str(exc)``, listing at most ``MAX_REPORTED_ERRORS`` errors.

    Past the limit the first errors are rebuilt into a new exception, so each shown
    error reads as in ``str(exc)``, and a last line says how many more there were.
    The header then counts the shown errors only.
    """
    if exc.error_count() <= MAX_REPORTED_ERRORS:
        return str(exc)
    errors = exc.errors()
    shown = ValidationError.from_exception_data(
        exc.title,
        [
            {
                "type": e["type"],
                "loc": e["loc"],
                "input": e["input"],
                **({"ctx": e["ctx"]} if "ctx" in e else {}),
            }
            for e in errors[:MAX_REPORTED_ERRORS]
        ],
    )
    hidden = len(errors) - MAX_REPORTED_ERRORS
    return f"{shown}\n... and {hidden:,} more {'error' if hidden == 1 else 'errors'}, not shown."


def _unique_json_object(source: str, pairs: list[tuple[str, object]]) -> dict[str, object]:
    """``object_pairs_hook`` that refuses a repeated key rather than keeping the last.

    The message shows the key's repr cut at ``_KEY_SHOWN_CHARACTERS`` characters.
    """
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            shown = repr(key)
            if len(shown) > _KEY_SHOWN_CHARACTERS:
                shown = shown[:_KEY_SHOWN_CHARACTERS] + "…"
            raise DuplicateKeyError(
                f"{source}: key {shown} appears more than once in this object. JSON parsers "
                "differ on which value they keep, so one of them would be discarded silently."
            )
        out[key] = value
    return out


_DONE = object()


class _CyclicDocumentError(Exception):
    """A parsed document contains a container that contains itself."""


def _one(_node: object) -> int:
    """Weight 1 for every node: :func:`_expanded_size` then counts values."""
    return 1


def _text_length(node: object) -> int:
    """Characters of text a node holds itself: a str or bytes, or a dict's str and bytes keys."""
    if isinstance(node, (str, bytes)):
        return len(node)
    if isinstance(node, dict):
        return sum(len(key) for key in node if isinstance(key, (str, bytes)))
    return 0


def _expanded_size(value: object, limit: int, weigh: Callable[[object], int] = _one) -> int:
    """The weight of ``value`` with every YAML alias expanded.

    Containers are ``dict`` (its values), ``list``, ``tuple``, ``set`` and
    ``frozenset``; anything else is a leaf weighing ``weigh(leaf)``. A container
    weighs ``weigh(container)`` plus its children, and counts again each time it
    is reached. With the default weight, every node weighs 1 and this counts
    values. Iterative, so depth cannot exhaust the recursion limit.

    Returns:
        The weight, or some number greater than ``limit`` once the count of a
        container still being counted passes it. Each distinct container is counted
        once, so the work is linear in the document as parsed.

    Raises:
        _CyclicDocumentError: A container is reached again while it is still
            being counted.
    """

    def children(node: object) -> list[object] | None:
        if isinstance(node, dict):
            return list(node.values())
        if isinstance(node, (list, tuple, set, frozenset)):
            return list(node)
        return None

    sizes: dict[int, int] = {}
    open_ids: set[int] = set()
    nodes: list[object] = []
    pending: list[Iterator[object]] = []
    counts: list[int] = []

    def enter(node: object) -> int | None:
        """The node's count if known at once; else None, with its frame pushed."""
        key = id(node)
        if key in sizes:
            return sizes[key]
        if key in open_ids:
            raise _CyclicDocumentError
        kids = children(node)
        if kids is None:
            return weigh(node)
        open_ids.add(key)
        nodes.append(node)
        pending.append(iter(kids))
        counts.append(weigh(node))
        return None

    known = enter(value)
    if known is not None:
        return known
    total = 0
    while nodes:
        child = next(pending[-1], _DONE)
        if child is not _DONE:
            size = enter(child)
            if size is None:
                continue
        else:
            node = nodes.pop()
            pending.pop()
            size = counts.pop()
            open_ids.discard(id(node))
            sizes[id(node)] = size
            if not nodes:
                total = size
                break
        counts[-1] += size
        if counts[-1] > limit:
            return counts[-1]
    return total


def _place(path: list[str | int]) -> str:
    """``"at the top level"``, or ``"at "`` and ``path`` joined by dots, a part holding a dot
    in backticks as pydantic writes a location."""
    if not path:
        return "at the top level"
    return "at " + ".".join(
        f"`{part}`" if isinstance(part, str) and "." in part else str(part) for part in path
    )


def _path(link: tuple[Any, str | int] | None) -> list[str | int]:
    """The path a link of :func:`_refuse_non_text_keys_and_sets` stands for, top first."""
    parts: list[str | int] = []
    while link is not None:
        link, part = link
        parts.append(part)
    return parts[::-1]


def _refuse_non_text_keys_and_sets(source: str, value: object) -> None:
    """Raise on the first mapping key in ``value`` that is not a ``str``, or the first set.

    Order: depth first, each mapping's keys in the order the parsed mapping holds
    them, a key checked before its value. A set's items are never read, so the message does
    not depend on hashing. A container reached again through an alias is not walked again.
    Iterative, so depth cannot exhaust the recursion limit, and a node's path is written out
    as a list only for a message, so memory grows with the nodes and not with their depth.

    Raises:
        MalformedScenarioFileError: Naming ``source`` and the place; for a key, its repr
            (in hex for an int too long to write in decimal) cut at
            ``_KEY_SHOWN_CHARACTERS`` characters.
    """
    seen: set[int] = set()
    # Each entry is (key, node, link): the key the node is held under, or _DONE when there
    # is none to check, the node, and its path as a link, a (parent's link, part) pair or
    # None at the top, which a child extends without copying.
    stack: list[tuple[object, object, tuple[Any, str | int] | None]] = [(_DONE, value, None)]
    while stack:
        key, node, link = stack.pop()
        if key is not _DONE and not isinstance(key, str):
            try:
                shown = repr(key)
            except ValueError:  # an int past Python's limit on decimal digits
                shown = hex(key)
            if len(shown) > _KEY_SHOWN_CHARACTERS:
                shown = shown[:_KEY_SHOWN_CHARACTERS] + "…"
            raise MalformedScenarioFileError(
                f"{source}: key {shown} in the mapping {_place(_path(link[0]))} is not text. "
                "Write it as plain text, without a tag such as !!binary, and quote it if "
                "YAML would read it as something else, as it reads 2 or true."
            )
        if isinstance(node, (set, frozenset)):
            raise MalformedScenarioFileError(
                f"{source}: the value {_place(_path(link))} is a set (!!set), which does not keep "
                "the order it was written in. Write it as a list."
            )
        if id(node) in seen:
            continue
        if isinstance(node, dict):
            seen.add(id(node))
            stack.extend(reversed([(k, item, (link, k)) for k, item in node.items()]))
        elif isinstance(node, (list, tuple)):
            seen.add(id(node))
            stack.extend(reversed([(_DONE, item, (link, i)) for i, item in enumerate(node)]))


def scenario_from_text(text: str, source: str, *, syntax: Literal["yaml", "json"]) -> Scenario:
    """Parse and validate scenario ``text`` already in memory.

    Args:
        text: The scenario, as YAML or JSON.
        source: The label messages name: a file path, or ``"request body"``.
        syntax: ``"yaml"`` or ``"json"``.

    Returns:
        The validated, deeply immutable :class:`Scenario`.

    Raises:
        ValueError: ``syntax`` is neither ``"yaml"`` nor ``"json"``.
        MalformedScenarioFileError: Not parseable in ``syntax`` (for JSON, including text
            Python refuses: an integer over the digit limit, nesting too deep), or the YAML
            uses a merge key (``<<``), which, like a repeated key, is found while the text
            is parsed and so before the checks on the parsed document that follow in this
            entry; or the top level is not a mapping, or the document refers to itself
            through a YAML alias, or it holds more than ``MAX_DOCUMENT_VALUES`` values
            counting each value an alias repeats, or more than ``MAX_DOCUMENT_CHARACTERS``
            characters of text counting text and bytes keys and each string an alias
            repeats, or a mapping key is not text (an ``!!omap`` or ``!!pairs`` key aside),
            or a value is a set (``!!set``). Only the first such key or set, in the order
            the parsed document holds them, is reported.
        DuplicateKeyError: A mapping repeats a key (a subclass of the above).
        InvalidScenarioError: Parsed, but a validation rule rejects it. The message
            lists at most ``MAX_REPORTED_ERRORS`` errors, and says how many more there are.

    JSON goes through :func:`json.loads`, never the YAML parser: YAML 1.1 reads
    ``1e5`` as a string, which JSON defines as a number.
    """
    if syntax not in ("yaml", "json"):
        raise ValueError(f"scenario_from_text: syntax must be 'yaml' or 'json', not {syntax!r}.")

    values: object
    if syntax == "yaml":
        try:
            values = parse_yaml(text)
        except DuplicateYamlKeyError as exc:
            raise DuplicateKeyError(f"{source}: {exc}") from exc
        except YamlMergeKeyError as exc:
            raise MalformedScenarioFileError(f"{source}: {exc}") from exc
        except yaml.YAMLError as exc:
            raise MalformedScenarioFileError(f"{source} is not valid YAML: {exc}") from exc
    else:
        try:
            values = json.loads(
                text, object_pairs_hook=functools.partial(_unique_json_object, source)
            )
        except (ValueError, RecursionError) as exc:
            raise MalformedScenarioFileError(f"{source} is not valid JSON: {exc}") from exc

    try:
        size = _expanded_size(values, MAX_DOCUMENT_VALUES)
        if size <= MAX_DOCUMENT_VALUES:
            characters = _expanded_size(values, MAX_DOCUMENT_CHARACTERS, _text_length)
    except _CyclicDocumentError as exc:
        raise MalformedScenarioFileError(
            f"{source}: the document refers to itself through a YAML alias, "
            "so it has no finite value."
        ) from exc
    if size > MAX_DOCUMENT_VALUES:
        raise MalformedScenarioFileError(
            f"{source}: the document holds more than {MAX_DOCUMENT_VALUES:,} values, "
            "counting each value an alias repeats; a scenario holds a few hundred."
        )
    if characters > MAX_DOCUMENT_CHARACTERS:
        raise MalformedScenarioFileError(
            f"{source}: the document holds more than {MAX_DOCUMENT_CHARACTERS:,} characters "
            "of text, counting text and !!binary keys and each string an alias repeats; "
            "a scenario holds a few thousand."
        )

    if not isinstance(values, dict):
        raise MalformedScenarioFileError(
            f"{source}: a scenario file is a mapping of top-level keys, and "
            f"this parses to {type(values).__name__}."
        )

    _refuse_non_text_keys_and_sets(source, values)

    try:
        return Scenario.model_validate(values)
    except ValidationError as exc:
        raise InvalidScenarioError(
            f"{source} is not a valid scenario:\n{validation_message(exc)}"
        ) from exc
