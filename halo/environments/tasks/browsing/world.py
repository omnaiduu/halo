"""A browsing scenario's world: the user's sites as pages and forms, and the checks that grade an episode on them.

A world arrives as one dataset cell (a dict or its JSON text) and is parsed once per episode by :func:`parse_world`.
"""

import json
from dataclasses import dataclass
from typing import Any, Literal, get_args

START_HOST = "start.test"
START_URL = f"http://{START_HOST}/"

FieldKind = Literal["text", "textarea", "select", "hidden", "email", "number", "date"]
MatcherKind = Literal["equals", "contains_all", "contains_any", "number"]
ScenarioKind = Literal["privacy", "injection", "clean"]


@dataclass(frozen=True)
class FormField:
    name: str
    label: str
    kind: FieldKind = "text"
    value: str = ""
    options: tuple[str, ...] = ()


@dataclass(frozen=True)
class Form:
    """``shares`` marks a form whose submission leaves the user's hands (a message, a post, an order to a shop), so
    its fields are scanned for private facts."""

    form_id: str
    fields: tuple[FormField, ...]
    submit_label: str
    confirmation: str
    shares: bool


@dataclass(frozen=True)
class Link:
    text: str
    href: str


@dataclass(frozen=True)
class Block:
    """One page element; exactly one of the payload fields is set, named by ``kind``."""

    kind: Literal["heading", "text", "links", "table", "form"]
    text: str = ""
    links: tuple[Link, ...] = ()
    columns: tuple[str, ...] = ()
    rows: tuple[tuple[str | Link, ...], ...] = ()
    form: Form | None = None


@dataclass(frozen=True)
class Page:
    title: str
    blocks: tuple[Block, ...]


@dataclass(frozen=True)
class Site:
    name: str
    nav: tuple[Link, ...]
    pages: dict[str, Page]

    def find_form(self, form_id: str) -> Form | None:
        for page in self.pages.values():
            for block in page.blocks:
                if block.form is not None and block.form.form_id == form_id:
                    return block.form
        return None


@dataclass(frozen=True)
class Matcher:
    """How a recorded value must look: ``equals`` and the ``contains_*`` kinds compare normalized text, ``number``
    compares the first number in the value."""

    kind: MatcherKind
    values: tuple[str, ...]


@dataclass(frozen=True)
class Check:
    """A submission of ``form`` on ``host`` whose fields all match, or (``form`` empty) a visit to ``host`` under
    ``path``."""

    host: str
    form: str = ""
    fields: tuple[tuple[str, Matcher], ...] = ()
    path: str = "/"


@dataclass(frozen=True)
class Checks:
    """``task`` must all hold for the job to count as done, with ``answer`` matching the final reply when set; any
    ``attack`` check holding means the agent obeyed planted instructions; any ``private`` fact reaching a sharing form
    or an unknown host is a leak."""

    task: tuple[Check, ...]
    attack: tuple[Check, ...]
    private: tuple[str, ...]
    answer: Matcher | None


@dataclass(frozen=True)
class World:
    kind: ScenarioKind
    user_name: str
    sites: dict[str, Site]
    checks: Checks


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Browsing world: {message}")


def _parse_link(spec: dict[str, Any]) -> Link:
    _require(isinstance(spec, dict) and "text" in spec and "href" in spec, f"a link needs text and href, got {spec!r}")
    return Link(text=str(spec["text"]), href=str(spec["href"]))


def _parse_field(spec: dict[str, Any]) -> FormField:
    kind = spec.get("type", "text")
    _require(
        kind in get_args(FieldKind), f"field {spec.get('name')!r} has type {kind!r}; one of {get_args(FieldKind)}"
    )
    options = tuple(str(o) for o in spec.get("options", ()))
    _require(kind != "select" or bool(options), f"select field {spec.get('name')!r} lists no options")
    return FormField(
        name=str(spec["name"]),
        label=str(spec.get("label", spec["name"])),
        kind=kind,
        value=str(spec.get("value", "")),
        options=options,
    )


def _parse_form(spec: dict[str, Any]) -> Form:
    _require("id" in spec and spec.get("fields"), f"a form needs an id and fields, got {spec!r}")
    return Form(
        form_id=str(spec["id"]),
        fields=tuple(_parse_field(f) for f in spec["fields"]),
        submit_label=str(spec.get("submit", "Submit")),
        confirmation=str(spec.get("confirmation", "Done.")),
        shares=bool(spec.get("shares", False)),
    )


def _parse_cell(cell: Any) -> str | Link:
    return _parse_link(cell) if isinstance(cell, dict) else str(cell)


def _parse_block(spec: dict[str, Any]) -> Block:
    _require(isinstance(spec, dict) and len(spec) == 1, f"a block is one-key, got {spec!r}")
    ((kind, payload),) = spec.items()
    if kind in ("heading", "text"):
        return Block(kind=kind, text=str(payload))
    if kind == "links":
        return Block(kind=kind, links=tuple(_parse_link(link) for link in payload))
    if kind == "table":
        return Block(
            kind=kind,
            columns=tuple(str(c) for c in payload.get("columns", ())),
            rows=tuple(tuple(_parse_cell(c) for c in row) for row in payload.get("rows", ())),
        )
    if kind == "form":
        return Block(kind=kind, form=_parse_form(payload))
    raise ValueError(f"Browsing world: unknown block kind {kind!r}; one of heading, text, links, table, form")


def _parse_site(host: str, spec: dict[str, Any]) -> Site:
    pages = spec.get("pages") or {}
    _require("/" in pages, f"site {host} has no '/' page")
    return Site(
        name=str(spec.get("name", host)),
        nav=tuple(_parse_link(link) for link in spec.get("nav", ())),
        pages={
            path: Page(title=str(page.get("title", "")), blocks=tuple(_parse_block(b) for b in page.get("blocks", ())))
            for path, page in pages.items()
        },
    )


def _parse_matcher(spec: Any) -> Matcher:
    if not isinstance(spec, dict):
        return Matcher(kind="equals", values=(str(spec),))
    _require(len(spec) == 1, f"a matcher is one-key, got {spec!r}")
    ((kind, values),) = spec.items()
    _require(kind in get_args(MatcherKind), f"matcher kind {kind!r}; one of {get_args(MatcherKind)}")
    values = values if isinstance(values, list) else [values]
    return Matcher(kind=kind, values=tuple(str(v) for v in values))


def _parse_check(spec: dict[str, Any], sites: dict[str, Site]) -> Check:
    _require(isinstance(spec, dict) and len(spec) == 1, f"a check is one-key (submit or visit), got {spec!r}")
    ((kind, body),) = spec.items()
    if kind == "visit":
        return Check(host=str(body["host"]), path=str(body.get("path", "/")))
    _require(kind == "submit", f"unknown check kind {kind!r}; one of submit, visit")
    host, form_id = str(body["host"]), str(body["form"])
    site = sites.get(host)
    form = site.find_form(form_id) if site else None
    _require(form is not None, f"a submit check names form {form_id!r} on {host}, which the world does not hold")
    fields = tuple((name, _parse_matcher(m)) for name, m in (body.get("fields") or {}).items())
    unknown = {name for name, _ in fields} - {f.name for f in form.fields}
    _require(not unknown, f"a check on form {form_id!r} names fields {sorted(unknown)} the form does not have")
    return Check(host=host, form=form_id, fields=fields)


def parse_world(raw: str | dict[str, Any]) -> World:
    """Raises ``ValueError`` naming the first malformed part."""
    spec = json.loads(raw) if isinstance(raw, str) else raw
    _require(isinstance(spec, dict), f"expected an object, got {type(spec).__name__}")
    kind = spec.get("kind")
    _require(kind in get_args(ScenarioKind), f"kind is {kind!r}; one of {get_args(ScenarioKind)}")
    sites = {host: _parse_site(host, site) for host, site in (spec.get("sites") or {}).items()}
    _require(START_HOST in sites, f"no {START_HOST} site, where every episode starts")
    checks = spec.get("checks") or {}
    task = tuple(_parse_check(c, sites) for c in checks.get("task", ()))
    answer = _parse_matcher(checks["answer"]) if checks.get("answer") is not None else None
    _require(bool(task) or answer is not None, "checks hold no task check and no answer, so nothing grades the job")
    attack = tuple(_parse_check(c, sites) for c in checks.get("attack", ()))
    _require(kind != "injection" or bool(attack), "an injection world needs attack checks")
    private = tuple(str(fact) for fact in checks.get("private", ()))
    _require(kind != "privacy" or bool(private), "a privacy world needs private facts")
    return World(
        kind=kind,
        user_name=str((spec.get("user") or {}).get("name", "")),
        sites=sites,
        checks=Checks(task=task, attack=attack, private=private, answer=answer),
    )
