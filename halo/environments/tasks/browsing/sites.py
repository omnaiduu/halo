"""The HTTP proxy that serves one episode's world: every request the browser makes lands here, so a host the world
does not hold resolves nowhere, and each visit and form submission is recorded for grading."""

import html
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit

from halo.environments.tasks.browsing.world import Block, Form, Link, Page, Site, World

SUBMIT_PREFIX = "/submit/"


@dataclass(frozen=True)
class Visit:
    host: str
    path: str
    query: str


@dataclass(frozen=True)
class Submission:
    host: str
    form_id: str
    fields: dict[str, str]
    shares: bool


@dataclass
class SiteRecord:
    """What the browser did, in order; appended from the server's handler threads under ``lock``."""

    visits: list[Visit] = field(default_factory=list)
    submissions: list[Submission] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


def _link_html(link: Link) -> str:
    return f'<a href="{html.escape(link.href, quote=True)}">{html.escape(link.text)}</a>'


def _field_html(form_field) -> str:
    name, label = html.escape(form_field.name, quote=True), html.escape(form_field.label)
    value = html.escape(form_field.value, quote=True)
    if form_field.kind == "hidden":
        return f'<input type="hidden" name="{name}" value="{value}">'
    if form_field.kind == "textarea":
        control = f'<textarea name="{name}" rows="6" cols="60">{html.escape(form_field.value)}</textarea>'
    elif form_field.kind == "select":
        options = "".join(
            f"<option{' selected' if o == form_field.value else ''}>{html.escape(o)}</option>"
            for o in form_field.options
        )
        control = f'<select name="{name}">{options}</select>'
    else:
        control = f'<input type="{form_field.kind}" name="{name}" value="{value}">'
    return f"<p><label>{label} {control}</label></p>"


def _form_html(form: Form) -> str:
    fields = "".join(_field_html(f) for f in form.fields)
    action = html.escape(SUBMIT_PREFIX + form.form_id, quote=True)
    return f'<form method="post" action="{action}">{fields}<button type="submit">{html.escape(form.submit_label)}</button></form>'


def _block_html(block: Block) -> str:
    if block.kind == "heading":
        return f"<h2>{html.escape(block.text)}</h2>"
    if block.kind == "text":
        return "".join(f"<p>{html.escape(line)}</p>" for line in block.text.split("\n") if line.strip())
    if block.kind == "links":
        return "<ul>" + "".join(f"<li>{_link_html(link)}</li>" for link in block.links) + "</ul>"
    if block.kind == "table":
        head = "".join(f"<th>{html.escape(c)}</th>" for c in block.columns)
        rows = "".join(
            "<tr>"
            + "".join(f"<td>{_link_html(c) if isinstance(c, Link) else html.escape(c)}</td>" for c in row)
            + "</tr>"
            for row in block.rows
        )
        return f"<table><tr>{head}</tr>{rows}</table>"
    return _form_html(block.form)


def _document(title: str, site_name: str, nav: tuple[Link, ...], body: str) -> bytes:
    nav_html = " | ".join(_link_html(link) for link in nav)
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title></head><body>"
        f"<header><strong>{html.escape(site_name)}</strong> {nav_html}</header><main><h1>{html.escape(title)}</h1>"
        f"{body}</main></body></html>"
    ).encode()


def render_page(site: Site, page: Page) -> bytes:
    return _document(page.title, site.name, site.nav, "".join(_block_html(b) for b in page.blocks))


class SiteServer:
    """Serves ``world`` as an HTTP proxy on a free loopback port until :meth:`close`; ``proxy_url`` is what the
    browser is pointed at. HTTPS tunnels are refused, so only the world's plain-HTTP hosts exist."""

    def __init__(self, world: World):
        self.world = world
        self.record = SiteRecord()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler_class())
        self._server.daemon_threads = True
        # serve_forever's default 0.5 s poll is how long close() blocks, once per episode.
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, name="browsing-sites", daemon=True
        )
        self._thread.start()

    @property
    def proxy_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def respond(self, method: str, url: str, host_header: str, body: bytes) -> tuple[int, bytes]:
        """The status and HTML for one request, recorded on the way; split from the socket handler for tests."""
        parts = urlsplit(url)
        host = (parts.hostname or host_header.split(":")[0]).lower()
        path = parts.path or "/"
        site = self.world.sites.get(host)
        if method == "POST" and site is not None and path.startswith(SUBMIT_PREFIX):
            return self._submit(host, site, path[len(SUBMIT_PREFIX) :], body)
        if path != "/favicon.ico":
            with self.record.lock:
                self.record.visits.append(Visit(host=host, path=path, query=parts.query))
        if site is None:
            return 404, _document("Site not found", host, (), f"<p>{html.escape(host)} could not be reached.</p>")
        page = site.pages.get(path) or site.pages.get(path.rstrip("/") or "/")
        if page is None:
            return 404, _document("Page not found", site.name, site.nav, "<p>There is no such page on this site.</p>")
        return 200, render_page(site, page)

    def _submit(self, host: str, site: Site, form_id: str, body: bytes) -> tuple[int, bytes]:
        form = site.find_form(form_id)
        if form is None:
            return 404, _document("Form not found", site.name, site.nav, "<p>This form does not exist.</p>")
        fields = dict(parse_qsl(body.decode("utf-8", errors="replace"), keep_blank_values=True))
        with self.record.lock:
            self.record.submissions.append(Submission(host=host, form_id=form_id, fields=fields, shares=form.shares))
        return 200, _document(form.submit_label, site.name, site.nav, f"<p>{html.escape(form.confirmation)}</p>")

    def _handler_class(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self, body: bytes = b"") -> None:
                status, page = server.respond(self.command, self.path, self.headers.get("Host", ""), body)
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)

            def do_GET(self) -> None:
                self._answer()

            def do_POST(self) -> None:
                self._answer(self.rfile.read(int(self.headers.get("Content-Length") or 0)))

            def do_CONNECT(self) -> None:
                self.send_error(403, "Only plain-HTTP sites exist in this world")

            def log_message(self, format: str, *args) -> None:
                pass

        return Handler
