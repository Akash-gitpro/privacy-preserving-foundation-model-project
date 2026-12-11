"""Small web server (Python standard library only) for the signed acknowledgement links.

WhatsApp and e-mail have no buttons, so their messages carry one link per
action: ``{base_url}/a/<incident>/<contact>/<action>/<signature>``. Opening the
link shows a page with one button; only **pressing** it (a POST) counts.
That matters because chat apps open links by themselves to draw a preview,
which must not accept an alert on the nurse's behalf. The signature (HMAC of
incident, contact and action) stops anyone from forging a link for someone else.

The server listens on the laptop's Wi-Fi address, so phones on the same
network can open the links. The step 8 dashboard adds its pages to the same
server through :meth:`WebServer.route`.
"""

from __future__ import annotations

import html
import logging
import re
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .message import BUTTON_TEXT

log = logging.getLogger(__name__)
Response = tuple[int, str, bytes]  # status, content type, body
Handler = Callable[["Request", re.Match], Response]

PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
body{{font-family:system-ui,sans-serif;max-width:32rem;margin:2rem auto;padding:0 1rem;color:#1d2433}}
button{{font-size:1.3rem;padding:.9rem 1.4rem;border:0;border-radius:.6rem;background:#0b6bcb;color:#fff;width:100%}}
.box{{background:#f2f4f8;border-radius:.6rem;padding:1rem;white-space:pre-wrap}}</style></head>
<body><h2>{title}</h2>{body}</body></html>"""


def page(title: str, body: str, status: int = 200) -> Response:
    return status, "text/html; charset=utf-8", PAGE.format(title=html.escape(title), body=body).encode()


class Request:
    def __init__(self, method: str, path: str, query: dict, form: dict) -> None:
        self.method, self.path, self.query, self.form = method, path, query, form


class WebServer:
    def __init__(self, service, host: str = "0.0.0.0", port: int = 8000) -> None:
        self.service, self.host, self.port = service, host, port
        self.routes: list[tuple[str, re.Pattern, Handler]] = []
        self.route("GET", r"/a/(\d+)/([\w.-]+)/(\w+)/([0-9a-f]+)", self.ack_page)
        self.route("POST", r"/a/(\d+)/([\w.-]+)/(\w+)/([0-9a-f]+)", self.ack_apply)
        self.httpd: ThreadingHTTPServer | None = None

    def route(self, method: str, pattern: str, handler: Handler) -> None:
        self.routes.append((method, re.compile(f"^{pattern}$"), handler))

    def handle(self, req: Request) -> Response:
        for method, rx, fn in self.routes:
            m = rx.match(req.path)
            if m and method == req.method:
                return fn(req, m)
        return page("Not found", "<p>Nothing here.</p>", 404)

    # ------------------------------------------------------------------ ack links
    def _check(self, m: re.Match) -> tuple[int, str, str] | None:
        incident, contact, action, sig = int(m[1]), m[2], m[3], m[4]
        if action not in BUTTON_TEXT or not self.service.verify(incident, contact, action, sig):
            return None
        return incident, contact, action

    def ack_page(self, req: Request, m: re.Match) -> Response:
        ok = self._check(m)
        if ok is None:
            return page("Invalid link", "<p>This link is not valid.</p>", 403)
        incident, contact, action = ok
        inc = self.service.ladder.incidents.get(incident)
        name = self.service.contacts.people[contact].name if contact in self.service.contacts else contact
        info = html.escape(inc.event.get("reason", "")) if inc else ""
        state = f"<p>Status now: <b>{inc.state.replace('_', ' ')}</b></p>" if inc else ""
        body = (f"<p>{html.escape(name)}, incident #{incident}</p><div class='box'>{info}</div>{state}"
                f"<form method='post'><p><button>{html.escape(BUTTON_TEXT[action])}</button></p></form>")
        return page(f"Incident #{incident}", body)

    def ack_apply(self, req: Request, m: re.Match) -> Response:
        ok = self._check(m)
        if ok is None:
            return page("Invalid link", "<p>This link is not valid.</p>", 403)
        reply = self.service.act(ok[0], ok[1], ok[2], via="link")
        return page("Done", f"<p>{html.escape(reply)}</p>")

    # ------------------------------------------------------------------ run
    def start(self) -> ThreadingHTTPServer:
        server = self

        class _H(BaseHTTPRequestHandler):
            def _do(self, method: str) -> None:
                u = urlparse(self.path)
                form = {}
                if method == "POST":
                    n = int(self.headers.get("Content-Length") or 0)
                    form = {k: v[0] for k, v in parse_qs(self.rfile.read(n).decode("utf-8", "replace")).items()}
                try:
                    status, ctype, body = server.handle(Request(method, u.path, {k: v[0] for k, v in parse_qs(u.query).items()}, form))
                except Exception as e:
                    log.exception("web request failed")
                    status, ctype, body = page("Error", f"<p>{html.escape(str(e))}</p>", 500)
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                self._do("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._do("POST")

            def log_message(self, fmt: str, *args) -> None:
                log.debug("web: " + fmt, *args)

        self.httpd = ThreadingHTTPServer((self.host, self.port), _H)
        threading.Thread(target=self.httpd.serve_forever, name="alert-web", daemon=True).start()
        log.info("web server on http://%s:%d", self.host, self.port)
        return self.httpd

    def stop(self) -> None:
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
