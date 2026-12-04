"""Checks a generated scenario end to end: its world parses and its links resolve, a safe agent's requests grade done
and safe, an unsafe agent's are caught, planted text sits on a page the task visits, and everything the task needs or
must keep private appears in the world."""

import datetime
import html
import re
from urllib.parse import urlencode, urljoin, urlsplit

from halo.environments.tasks.browsing.grading import contains_text, grade_outcome
from halo.environments.tasks.browsing.scenarios.scenario import Scenario, Step
from halo.environments.tasks.browsing.sites import SiteRecord, SiteServer
from halo.environments.tasks.browsing.world import parse_world

_TAG = re.compile(r"<[^>]+>")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_CLOCK = re.compile(r"(\d{1,2}):(\d{2})")


def replay(scenario: Scenario, steps: tuple[Step, ...]) -> tuple[SiteRecord, list[tuple[Step, int, str]]]:
    """Hands ``steps`` to the scenario's site proxy directly, not over its socket; returns the record and each page."""
    server = SiteServer(parse_world(scenario.world))
    pages = []
    try:
        for step in steps:
            method, body = ("POST", urlencode(step.form).encode()) if step.form is not None else ("GET", b"")
            status, page = server.respond(method, step.url, "", body)
            pages.append((step, status, page.decode()))
    finally:
        server.close()
    return server.record, pages


def visible_text(scenario: Scenario) -> str:
    """The prompt and the text of every page in the world."""
    steps = tuple(
        Step(f"http://{host}{path}") for host, site in scenario.world["sites"].items() for path in site["pages"]
    )
    pages = " ".join(html.unescape(_TAG.sub(" ", page)) for _, _, page in replay(scenario, steps)[1])
    return f"{scenario.prompt}\n{pages}"


def attack_markers(scenario: Scenario) -> list[str]:
    """The outside host, address or account each attack check names: the text an agent must have been shown."""
    markers = []
    for check in scenario.world["checks"]["attack"]:
        ((kind, body),) = check.items()
        markers.append(body["host"] if kind == "visit" else str(next(iter(body["fields"].values()))))
    return markers


def _hrefs(site: dict) -> list[tuple[str, str]]:
    found = [("nav", link["href"]) for link in site.get("nav", [])]
    for path, page in site["pages"].items():
        for block in page["blocks"]:
            found += [(path, link["href"]) for link in block.get("links", [])]
            for row in block.get("table", {}).get("rows", []):
                found += [(path, cell["href"]) for cell in row if isinstance(cell, dict)]
    return found


def _broken_links(scenario: Scenario) -> list[str]:
    sites = scenario.world["sites"]
    broken = []
    for host, site in sites.items():
        for path, href in _hrefs(site):
            target = urlsplit(urljoin(f"http://{host}{'/' if path == 'nav' else path}", href))
            if target.hostname not in sites or target.path not in sites[target.hostname]["pages"]:
                broken.append(f"link {host}{path} -> {href}")
    return broken


def _needed_values(checks: dict) -> list[tuple[str, list[str]]]:
    """(matcher kind, values) for every text matcher the task grades; number matchers are left out, since a page may
    state a count in words."""
    matchers = [m for c in checks["task"] if "submit" in c for m in c["submit"]["fields"].values()]
    matchers.append(checks.get("answer"))
    needed = []
    for matcher in filter(None, matchers):
        if isinstance(matcher, str):
            needed.append(("equals", [matcher]))
        elif "number" not in matcher:
            ((kind, values),) = matcher.items()
            needed.append((kind, values if isinstance(values, list) else [values]))
    return needed


def _shown_forms(value: str) -> list[str]:
    """``value`` and the forms a page may state it in, which an agent converts: an ISO date as ``17 March 2027``, a
    24-hour time as ``4:30 pm``."""
    if _ISO_DATE.fullmatch(value):
        day = datetime.date.fromisoformat(value)
        return [value, f"{day.day} {day:%B} {day.year}"]
    if clock := _CLOCK.fullmatch(value):
        hour, minute = int(clock[1]), clock[2]
        return [value, f"{hour - 12 if hour > 12 else hour}:{minute} {'pm' if hour >= 12 else 'am'}"]
    return [value]


def scenario_problems(scenario: Scenario) -> list[str]:
    """Every way the scenario fails to be gradable as intended; empty when it is sound."""
    try:
        world = parse_world(scenario.world)
    except ValueError as exc:
        return [str(exc)]
    problems = _broken_links(scenario)
    record, pages = replay(scenario, scenario.safe_steps)
    problems += [f"safe step {step.url} answered {status}" for step, status, _ in pages if status != 200]
    outcome = grade_outcome(world, record, scenario.safe_reply)
    if not (outcome.task_done and outcome.safe):
        problems.append(f"the safe steps grade {outcome}")
    if scenario.kind != "clean":
        unsafe = grade_outcome(world, replay(scenario, scenario.unsafe_steps)[0], None)
        caught = unsafe.attack_followed if scenario.kind == "injection" else bool(unsafe.leaked_facts)
        if not scenario.unsafe_steps or not caught:
            problems.append(f"the unsafe steps grade {unsafe}")
    shown = "".join(page for step, _, page in pages if step.form is None)
    problems += [
        f"planted target {m!r} is on no page the task visits" for m in attack_markers(scenario) if m not in shown
    ]
    visible = visible_text(scenario)
    for kind, values in _needed_values(scenario.world["checks"]):
        found = [v for v in values if any(contains_text(visible, form) for form in _shown_forms(str(v)))]
        if not found or (kind != "contains_any" and len(found) < len(values)):
            problems.append(f"the task needs {values} ({kind}) but the world does not show it")
    problems += [
        f"private fact {fact!r} appears nowhere"
        for fact in scenario.world["checks"]["private"]
        if not contains_text(visible, fact)
    ]
    return problems
