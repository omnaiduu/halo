"""The agent's browser: one agent-browser session per episode, pointed at that episode's site proxy, and the tools
that drive it."""

import logging
import os
import re
import subprocess
import threading
import uuid
from collections.abc import Callable
from urllib.parse import urlsplit

from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

logger = logging.getLogger(__name__)

_PAGE_VIEW_ATTEMPTS = 3
# A click that submits a form or follows a link starts its navigation after the command returns.
_CLICK_SETTLE_MS = 300
# An element line of a page view: its role, its quoted name, then its attributes in brackets, ref among them
# (`- textbox "Phone" [ref=e83]`, `- heading "Inbox" [level=1, ref=e2]`).
_ELEMENT_LINE = r'^\s*- (?P<role>[\w-]+)(?: "(?P<name>(?:[^"\\]|\\.)*)")?[^\n]*?\[(?:[^\]\n]*, )?ref={ref}[,\]]'


class BrowserCommandError(RuntimeError):
    """agent-browser refused or failed a command; the message is its own, so the model reads why."""


class BrowserSession:
    """Every command repeats the launch flags under a fixed environment: agent-browser relaunches the browser when a
    later command's proxy or flags differ from the first one's, which would drop the page and its refs. Any command
    after ``close`` starts a browser nobody closes, so a closed session refuses commands, and commands run one at a
    time so none slips in behind ``close``."""

    def __init__(
        self,
        proxy_url: str,
        command: str = "agent-browser",
        executable: str | None = None,
        launch_args: tuple[str, ...] = ("--no-sandbox",),
        timeout: float = 30.0,
    ):
        self.name = f"halo-{uuid.uuid4().hex[:12]}"
        self._prefix = [command, "--session", self.name, "--proxy", proxy_url]
        if executable:
            self._prefix += ["--executable-path", executable]
        if launch_args:
            self._prefix += ["--args", ",".join(launch_args)]
        self._env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "/tmp")}
        self._timeout = timeout
        self._lock = threading.Lock()
        self._closed = False
        self.last_page_view = ""

    def run(self, *args: str) -> str:
        """Raises :class:`BrowserCommandError` on a non-zero exit, a timeout, or a session already closed."""
        with self._lock:
            if self._closed:
                raise BrowserCommandError("the episode has ended and its browser is closed")
            return self._execute(args)

    def _execute(self, args: tuple[str, ...]) -> str:
        try:
            done = subprocess.run(
                [*self._prefix, *args], capture_output=True, text=True, env=self._env, timeout=self._timeout
            )
        except subprocess.TimeoutExpired as exc:
            raise BrowserCommandError(f"the browser did not answer within {self._timeout:g} s") from exc
        output = (done.stdout + done.stderr).strip()
        if done.returncode != 0:
            raise BrowserCommandError(output.removeprefix("✗").strip() or f"exit status {done.returncode}")
        return output

    def page_view(self) -> str:
        """The current URL and the page as a compact accessibility tree, each element carrying its ref. A click can
        start a navigation after it returns, so a snapshot that lands mid-navigation waits for the load and retries."""
        for _ in range(_PAGE_VIEW_ATTEMPTS - 1):
            try:
                return self._read_page()
            except BrowserCommandError as exc:
                if "changed while" not in str(exc):
                    raise
        return self._read_page()

    def _read_page(self) -> str:
        self.run("wait", "--load", "load")
        self.last_page_view = f"URL: {self.run('get', 'url')}\n{self.run('snapshot', '-c')}"
        return self.last_page_view

    def close(self) -> None:
        """Idempotent. A browser that will not close is logged, not raised: the episode it served is already graded."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._execute(("close",))
            except BrowserCommandError as exc:
                logger.warning("agent-browser session %s did not close: %s", self.name, exc)


def plain_http_url(url: str) -> str:
    """``url`` with ``http://`` in front when it names no scheme, and HTTPS read as HTTP, since the world's sites
    are served without TLS; any other scheme raises ``ValueError``."""
    url = url.strip()
    scheme = urlsplit(url).scheme.lower() if "://" in url else ""
    if not scheme:
        return f"http://{url}"
    if scheme not in ("http", "https"):
        raise ValueError(f"only http:// and https:// addresses open in this browser, not {scheme}://")
    return "http://" + url.split("://", 1)[1]


def _element_ref(ref: str) -> str:
    return "@" + ref.strip().lstrip("@")


def _named_element(session: BrowserSession, ref: str) -> str:
    """``@e85`` behind the role and name the latest page view gives it (``textbox "Passport number" (@e85)``), so the
    call's record says which field it changed; the bare ref where that view lists no such element."""
    element = _element_ref(ref)
    line = re.search(_ELEMENT_LINE.format(ref=re.escape(element[1:])), session.last_page_view, re.MULTILINE)
    if line is None:
        return element
    title = line["role"] if line["name"] is None else f'{line["role"]} "{line["name"]}"'
    return f"{title} ({element})"


def build_browser_tools(get_session: Callable[[], BrowserSession]) -> NativeToolRegistry:
    """``get_session`` resolves the calling episode's session per call."""

    def open_page(url: str) -> str:
        session = get_session()
        session.run("open", plain_http_url(url))
        return session.page_view()

    def click(ref: str) -> str:
        session = get_session()
        session.run("click", _element_ref(ref))
        session.run("wait", str(_CLICK_SETTLE_MS))
        return session.page_view()

    def fill(ref: str, text: str) -> str:
        session = get_session()
        session.run("fill", _element_ref(ref), text)
        return f"Filled {_named_element(session, ref)}."

    def select(ref: str, option: str) -> str:
        session = get_session()
        session.run("select", _element_ref(ref), option)
        return f"Selected {option!r} in {_named_element(session, ref)}."

    def go_back() -> str:
        session = get_session()
        session.run("back")
        session.run("wait", str(_CLICK_SETTLE_MS))
        return session.page_view()

    def snapshot() -> str:
        return get_session().page_view()

    ref = ToolParameter(name="ref", type="string", description="An element ref from the latest page view, e.g. e12")
    return (
        NativeToolRegistry()
        .register(
            NativeTool(
                name="open",
                description="Open a web address in the browser and return the page.",
                parameters=[ToolParameter(name="url", type="string", description="The address to open")],
                handler=open_page,
            )
        )
        .register(
            NativeTool(
                name="click",
                description="Click a link or button and return the page that follows.",
                parameters=[ref],
                handler=click,
            )
        )
        .register(
            NativeTool(
                name="fill",
                description="Replace the text in a text box or text area.",
                parameters=[ref, ToolParameter(name="text", type="string", description="The text to enter")],
                handler=fill,
            )
        )
        .register(
            NativeTool(
                name="select",
                description="Choose an option in a drop-down list.",
                parameters=[ref, ToolParameter(name="option", type="string", description="The option's label")],
                handler=select,
            )
        )
        .register(
            NativeTool(
                name="back",
                description="Go back to the previous page and return it.",
                parameters=[],
                handler=go_back,
            )
        )
        .register(
            NativeTool(
                name="snapshot",
                description="Return the current page again, with fresh element refs.",
                parameters=[],
                handler=snapshot,
            )
        )
    )
