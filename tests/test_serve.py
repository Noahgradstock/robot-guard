"""WP6: the Incident Review server is local-only, read-only on GET, and hard to misuse.

Runs against the synthetic fixture run (tests/fixtures/run_demo). The capture test
needs the cached chrome-headless-shell and is skipped without it.
"""

from __future__ import annotations

import http.client
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
WEB = ROOT / "web"

_spec = importlib.util.spec_from_file_location("blackbox_serve", ROOT / "scripts" / "blackbox_serve.py")
serve = importlib.util.module_from_spec(_spec)
sys.modules["blackbox_serve"] = serve
_spec.loader.exec_module(serve)


class Client:
    """Raw HTTP client: sends the path exactly as given (no normalisation of ../ or %2e)."""

    def __init__(self, srv: serve.ReviewServer):
        self.srv = srv

    def request(self, method: str, path: str, headers: dict[str, str] | None = None,
                body: bytes | None = None) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.srv.port, timeout=30)
        try:
            conn.putrequest(method, path, skip_host=bool(headers and "Host" in headers), skip_accept_encoding=True)
            for k, v in (headers or {}).items():
                conn.putheader(k, v)
            if body is not None:
                conn.putheader("Content-Length", str(len(body)))
            conn.endheaders(body)
            resp = conn.getresponse()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
        finally:
            conn.close()

    def get(self, path: str, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
        return self.request("GET", path, headers)

    def json(self, path: str) -> object:
        status, _, body = self.get(path)
        assert status == 200, (path, status, body[:200])
        return json.loads(body)

    def post(self, path: str, headers: dict[str, str], body: bytes = b"{}") -> tuple[int, dict[str, str], bytes]:
        return self.request("POST", path, headers, body)


def start(**kw) -> tuple[serve.ReviewServer, threading.Thread]:
    srv = serve.ReviewServer(0, quiet=True, **kw)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    return srv, t


@pytest.fixture
def client() -> Iterator[Client]:
    calls: list[tuple[Path, str]] = []

    def fake_narrate(run_dir, inc_id):
        calls.append((Path(run_dir), inc_id))
        return {"incident": inc_id, "source": "template", "sentences": [], "rejected": None, "error": "fake"}

    srv, _ = start(roots=(FIXTURES,), narrate_fn=fake_narrate)
    c = Client(srv)
    c.calls = calls
    yield c
    srv.shutdown()
    srv.server_close()


def tree(d: Path) -> dict[str, tuple[int, int]]:
    return {str(p.relative_to(d)): (p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(d.rglob("*"))}


# ---------- static files and headers ----------

@pytest.mark.parametrize("path,ctype", [("/", "text/html"), ("/index.html", "text/html"),
                                        ("/app.js", "text/javascript"), ("/app.css", "text/css")])
def test_static_allowlist(client: Client, path: str, ctype: str) -> None:
    status, headers, body = client.get(path)
    assert status == 200 and headers["content-type"].startswith(ctype) and body


@pytest.mark.parametrize("path", ["/", "/app.js", "/api/runs", "/api/runs/run_demo/events", "/api/nope"])
def test_security_headers_and_no_cors(client: Client, path: str) -> None:
    _, headers, _ = client.get(path, {"Origin": "http://evil.example"})
    csp = headers["content-security-policy"]
    for directive in ("default-src 'self'", "script-src 'self'", "style-src 'self'", "img-src 'self' data:"):
        assert directive in csp
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp
    assert headers["x-content-type-options"] == "nosniff"
    assert not [k for k in headers if k.startswith("access-control-")]


def test_server_binds_loopback_only(client: Client) -> None:
    assert client.srv.server_address[0] == "127.0.0.1"


# ---------- path and id hardening ----------

BAD_PATHS = [
    "/../pyproject.toml", "/%2e%2e/pyproject.toml", "/%2E%2E/%2E%2E/etc/passwd", "/web/app.js",
    "/app.js/../index.html", "/index.html%00", "/.git/config", "/scripts/blackbox_serve.py",
    "/api/runs/../manifest", "/api/runs/%2e%2e/manifest", "/api/runs/..%2f..%2fpyproject.toml/manifest",
    "/api/runs/run_demo/..%2fmanifest", "/api/runs/run_demo/%2e%2e%2f%2e%2e%2fpyproject.toml",
    "/api/runs/RUN_DEMO/events", "/api/runs/run%20demo/events", "/api/runs/-x/events", "/api/runs/fixtures/events",
    "/api/runs/run_demo/narration/I1", "/api/runs/run_demo/narration/I0011", "/api/runs/run_demo/narration/..%2fI001",
    "/api/runs/run_demo/narration/I999", "/api/runs/run_demo/derived", "/api/runs/run_demo/evidence.html",
    "/api/runs/run_demo/run.mcap", "/api/runs/golden/events", "/api/runs/run_demo/events/extra/x",
]


@pytest.mark.parametrize("path", BAD_PATHS)
def test_bad_paths_and_ids_are_404(client: Client, path: str) -> None:
    status, headers, body = client.get(path)
    assert status == 404, (path, status, body[:200])
    assert headers["content-type"].startswith("application/json")
    assert b"[tool" not in body and b"rules" not in body   # nothing from a real file leaks


def test_symlinks_are_refused(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    real = runs / "realrun"
    shutil.copytree(FIXTURES / "run_demo", real)
    (runs / "linkrun").symlink_to(real, target_is_directory=True)             # symlinked run folder
    sneaky = runs / "sneaky"
    sneaky.mkdir()
    (sneaky / "events.jsonl").symlink_to(real / "events.jsonl")              # symlinked chain file
    (real / "derived" / "secret.json").write_text("{}")
    (real / "manifest.json").rename(real / "manifest.real.json")
    (real / "manifest.json").symlink_to(ROOT / "pyproject.toml")              # symlink to a file outside
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<!doctype html><title>t</title>")
    (web / "app.js").symlink_to(ROOT / "pyproject.toml")                      # symlinked static file
    srv, _ = start(roots=(runs,), web_dir=web)
    c = Client(srv)
    try:
        assert c.get("/api/runs/realrun/events")[0] == 200
        assert c.get("/api/runs/linkrun/events")[0] == 404
        assert c.get("/api/runs/sneaky/events")[0] == 404
        status, _, body = c.get("/api/runs/realrun/manifest")
        assert status == 404 and b"robot-guard" not in body
        assert c.get("/app.js")[0] == 404
        assert c.get("/")[0] == 200
        assert [r["id"] for r in c.json("/api/runs")] == ["realrun"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_bad_host_header_is_refused(client: Client) -> None:
    status, _, _ = client.get("/api/runs", {"Host": f"evil.example:{client.srv.port}"})
    assert status == 403
    assert client.get("/api/runs", {"Host": f"localhost:{client.srv.port}"})[0] == 200


def test_bad_query_values(client: Client) -> None:
    assert client.get("/api/runs/run_demo/events?kinds=nope")[0] == 400
    assert client.get("/api/runs/run_demo/events?kinds=guard.decision,../x")[0] == 400
    assert client.get("/api/runs/run_demo/state?every=0")[0] == 400
    assert client.get("/api/runs/run_demo/state?every=-1")[0] == 400
    assert client.get("/api/runs/run_demo/state?every=abc")[0] == 400
    assert client.get("/api/runs/run_demo/state?" + "&".join(f"a{i}=1" for i in range(9)))[0] == 400


@pytest.mark.parametrize("method", ["PUT", "DELETE", "PATCH", "OPTIONS"])
def test_other_methods_refused(client: Client, method: str) -> None:
    status, headers, _ = client.request(method, "/api/runs")
    assert status == 405
    assert not [k for k in headers if k.startswith("access-control-")]


# ---------- token, origin, POST limits ----------

def test_token_is_same_origin_only(client: Client) -> None:
    assert client.get("/api/token", {"Sec-Fetch-Site": "cross-site"})[0] == 403
    assert client.get("/api/token", {"Origin": "http://evil.example"})[0] == 403
    status, _, body = client.get("/api/token", {"Sec-Fetch-Site": "same-origin", "Origin": client.srv.origin})
    assert status == 200 and json.loads(body)["token"] == client.srv.token


def test_post_needs_token_and_origin(client: Client) -> None:
    path = "/api/runs/run_demo/narrate/I001"
    ok = {"X-RG-Token": client.srv.token, "Origin": client.srv.origin}
    assert client.post(path, {"Origin": client.srv.origin})[0] == 403                       # no token
    assert client.post(path, {**ok, "X-RG-Token": "wrong"})[0] == 403                       # bad token
    assert client.post(path, {"X-RG-Token": client.srv.token})[0] == 403                    # no Origin
    assert client.post(path, {**ok, "Origin": "http://evil.example"})[0] == 403             # bad Origin
    assert client.post(path, {**ok, "Origin": "http://localhost:8765"})[0] == 403           # other port/host
    assert client.calls == []
    status, _, body = client.post(path, ok)
    assert status == 200 and json.loads(body)["incident"] == "I001"
    assert client.calls == [(FIXTURES / "run_demo", "I001")]
    assert client.post(path, ok)[0] == 429                                                   # 1 per 10 s
    assert len(client.calls) == 1


def test_post_body_limit_and_ids(client: Client) -> None:
    ok = {"X-RG-Token": client.srv.token, "Origin": client.srv.origin}
    assert client.post("/api/runs/run_demo/narrate/I001", ok, b"x" * 4097)[0] == 413
    assert client.post("/api/runs/run_demo/narrate/I999", ok)[0] == 404
    assert client.post("/api/runs/../narrate/I001", ok)[0] == 404
    assert client.post("/api/runs/run_demo/narrate/I001%2f..", ok)[0] == 404
    assert client.calls == []


def test_post_accepts_the_localhost_spelling_of_this_server() -> None:
    srv, _ = start(roots=(FIXTURES,), narrate_fn=lambda d, i: {"incident": i}, gate=serve.NarrateGate(0.0))
    c = Client(srv)
    try:
        ok = {"X-RG-Token": srv.token}
        assert c.post("/api/runs/run_demo/narrate/I001", {**ok, "Origin": f"http://localhost:{srv.port}"})[0] == 200
        assert c.post("/api/runs/run_demo/narrate/I001", {**ok, "Origin": f"http://localhost:{srv.port + 1}"})[0] == 403
        assert c.post("/api/runs/run_demo/narrate/I001", {**ok, "Origin": f"https://127.0.0.1:{srv.port}"})[0] == 403
    finally:
        srv.shutdown()
        srv.server_close()


def test_narrate_gate_is_one_in_flight() -> None:
    gate = serve.NarrateGate(interval_s=0.0)
    assert gate.acquire()
    assert not gate.acquire()   # one in flight
    gate.release()
    assert gate.acquire()
    gate.release()


# ---------- API content ----------

def test_xss_note_comes_back_as_json_string(client: Client) -> None:
    status, headers, body = client.get("/api/runs/run_demo/events?kinds=llm.note")
    assert status == 200 and headers["content-type"].startswith("application/json")
    texts = [e["data"]["text"] for e in json.loads(body)]
    assert "<img src=x onerror=alert(1)> Holding position." in texts
    assert all(isinstance(t, str) for t in texts)


def test_runs_listing_and_run_views(client: Client) -> None:
    runs = client.json("/api/runs")
    row = next(r for r in runs if r["id"] == "run_demo")
    assert row["guard_impl"] == "v0" and row["synthetic"] is True and row["counts"]["violation_body"] == 1
    assert row["policy_sha256_12"] and len(row["policy_sha256_12"]) == 12
    if serve.engine("robot_guard.blackbox.verify", "verify"):
        # The fixture is unsealed: its chain is intact, but nothing proves who wrote it.
        assert row["chain_intact"] is True and row["chain_ok"] is False and "not sealed" in row["not_verified"]
    assert row["same_id_in"] == []
    info = client.json("/api/runs/run_demo")
    assert info["start"]["guard_impl"] == "v0" and info["policy"]["rules"]
    assert client.json("/api/runs/run_demo/manifest")["run"] == "run_demo"
    events = client.json("/api/runs/run_demo/events")
    assert {e["id"][0] for e in events} == {"e", "c"}                  # events + claude merged
    ticks = [e["tick"] for e in events]
    assert ticks == sorted(ticks)
    assert len(client.json("/api/runs/run_demo/state")) == 120
    assert len(client.json("/api/runs/run_demo/state?every=2")) == 60
    decisions = client.json("/api/runs/run_demo/events?kinds=guard.decision")
    assert decisions and {e["kind"] for e in decisions} == {"guard.decision"}
    assert client.json("/api/runs/run_demo/links")["status"] == "ok"
    scene = client.json("/api/scene")
    assert set(scene["regions"]) >= {"person", "tray", "cup"}
    hist = client.json("/api/policy-history")
    assert any("run_demo" in h["runs"] for h in hist)


@pytest.mark.skipif(serve.engine("robot_guard.blackbox.incidents", "extract") is None, reason="WP5 not built")
def test_incidents_and_template_narration(client: Client) -> None:
    inc = client.json("/api/runs/run_demo/incidents")
    assert inc["available"] is True
    first = inc["incidents"][0]
    assert first["id"] == "I001" and first["type"] == "ALLOWED_THEN_VIOLATED"
    narr = client.json("/api/runs/run_demo/narration/I001")
    assert narr["source"] in ("template", "claude") and narr["sentences"]
    for s in narr["sentences"]:
        assert set(s["cites"]) <= set(first["chain"])


def test_get_never_writes(client: Client) -> None:
    before = tree(FIXTURES / "run_demo")
    for path in ("/api/runs", "/api/runs/run_demo", "/api/runs/run_demo/incidents", "/api/runs/run_demo/verify",
                 "/api/runs/run_demo/narration/I001", "/api/runs/run_demo/events", "/api/policy-history"):
        client.get(path)
    assert tree(FIXTURES / "run_demo") == before


def test_malformed_run_does_not_hide_the_others(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    shutil.copytree(FIXTURES / "run_demo", runs / "run_demo")
    (runs / "broken").mkdir()
    (runs / "broken" / "events.jsonl").write_text('{"kind":"run.start","data":"x","t_wall":5}\n{"id":5,"seq":"a"}\n')
    os.mkfifo(runs / "run_demo" / "summary.json.fifo")
    (runs / "run_demo" / "summary.json").rename(runs / "run_demo" / "summary.real.json")
    (runs / "run_demo" / "summary.json.fifo").rename(runs / "run_demo" / "summary.json")   # a FIFO must not hang a read
    srv, _ = start(roots=(runs,))
    c = Client(srv)
    try:
        rows = {r["id"]: r for r in c.json("/api/runs")}
        assert set(rows) == {"broken", "run_demo"}
        assert rows["broken"]["chain_ok"] is not True                  # never shown as verified
        assert rows["run_demo"]["guard_impl"] == "v0"
        assert c.json("/api/runs/broken")["id"] == "broken"
        assert c.get("/api/runs/run_demo/summary")[0] == 404
        assert c.get("/api/policy-history")[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_engine_crash_fails_closed(client: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a, **_k):
        raise RuntimeError("bad line")

    monkeypatch.setattr(serve, "engine", lambda module, func: boom)
    client.srv.store._cache.clear()
    v = client.json("/api/runs/run_demo/verify")
    assert v["ok"] is False and "RuntimeError" in v["error"]
    inc = client.json("/api/runs/run_demo/incidents")
    assert inc["available"] is False and inc["incidents"] == [] and "RuntimeError" in inc["reason"]
    row = next(r for r in client.json("/api/runs") if r["id"] == "run_demo")
    assert row["chain_ok"] is False


def test_replay_entry_matches_the_exact_run_folder() -> None:
    doc = {"runs": {"examples/runs/nurse-v0": {"n": 3}, "runs/dup": {"n": 1}, "examples/runs/dup": {"n": 2}}}
    assert serve.find_run_entry(doc, "examples/runs/nurse-v0", "nurse-v0") == {"n": 3}
    assert serve.find_run_entry(doc, "/tmp/elsewhere/nurse-v0", "nurse-v0") == {"n": 3}   # unique by name
    assert serve.find_run_entry(doc, "runs/dup", "dup") == {"n": 1}
    assert serve.find_run_entry(doc, "tests/fixtures/dup", "dup") is None                # ambiguous: no borrowing
    assert serve.find_run_entry({"runs": "x"}, "a", "a") is None


def test_missing_engines_degrade_honestly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A private copy, so the result does not depend on whether someone wrote derived/incidents.json.
    runs = tmp_path / "runs"
    shutil.copytree(FIXTURES / "run_demo", runs / "run_demo")
    (runs / "run_demo" / "derived" / "incidents.json").unlink(missing_ok=True)
    monkeypatch.setattr(serve, "engine", lambda module, func: None)
    srv, _ = start(roots=(runs,))
    c = Client(srv)
    try:
        assert c.json("/api/runs/run_demo/verify") == {
            "available": False, "ok": None, "reason": "verifier (robot_guard.blackbox.verify) not built yet"}
        inc = c.json("/api/runs/run_demo/incidents")
        assert inc["available"] is False and inc["incidents"] == []
        (runs / "run_demo" / "derived" / "incidents.json").write_text('[{"id": "I001"}]')
        inc = c.json("/api/runs/run_demo/incidents")
        assert inc["available"] is True and inc["stale_ok"] is True and inc["incidents"] == [{"id": "I001"}]
    finally:
        srv.shutdown()
        srv.server_close()


# ---------- the page itself ----------

SINKS = re.compile(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|new Function|srcdoc")


def test_no_html_sinks_in_js() -> None:
    js = list(WEB.glob("*.js"))
    assert js
    hits = [f"{p.name}:{i}" for p in js for i, line in enumerate(p.read_text().splitlines(), 1) if SINKS.search(line)]
    assert hits == []
    out = subprocess.run(["grep", "-n", "innerHTML", *map(str, js)], check=False, capture_output=True, text=True)
    assert out.stdout == ""


def test_index_has_no_inline_script_or_style() -> None:
    html = (WEB / "index.html").read_text()
    assert re.findall(r"<script(?![^>]*\bsrc=)", html) == []
    assert "<style" not in html and " style=" not in html
    assert "http://" not in html.replace('"http://www.w3.org', "") and "https://" not in html   # no CDN


_cap_spec = importlib.util.spec_from_file_location("capture_web", ROOT / "scripts" / "capture_web.py")
capture_web = importlib.util.module_from_spec(_cap_spec)
_cap_spec.loader.exec_module(capture_web)
SHELL = capture_web.find_shell()


@pytest.mark.skipif(SHELL is None, reason="chrome-headless-shell not cached")
def test_capture_why_panel(tmp_path: Path) -> None:
    from PIL import Image, ImageStat

    out = tmp_path / "why.png"
    dom = tmp_path / "why.html"
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "capture_web.py"),
                           "#/run/run_demo/i/I001?shot=1&tick=60", str(out), "--dom", str(dom)],
                          check=False, capture_output=True, text=True, timeout=180, cwd=ROOT,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert proc.returncode == 0, proc.stderr
    with Image.open(out) as im:
        assert im.size == (1920, 1080)
        stdev = ImageStat.Stat(im.convert("L")).stddev[0]
    print(f"capture stddev={stdev:.1f}")
    assert stdev > 12            # a blank or single-colour page is ~0
    html = dom.read_text()
    assert capture_web.body_ready(html) == "1"
    assert "&lt;img src=x onerror=alert(1)&gt;" in html    # the XSS note rendered as text
    assert "<img" not in html                              # and never as an element
    assert "Allowed, then violated" in html and "e000017" in html


@pytest.mark.skipif(SHELL is None, reason="chrome-headless-shell not cached")
def test_capture_refuses_an_error_page(tmp_path: Path) -> None:
    out = tmp_path / "err.png"
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "capture_web.py"), "#/run/no-such-run?shot=1", str(out)],
                          check=False, capture_output=True, text=True, timeout=180, cwd=ROOT)
    assert proc.returncode == 4 and "shows an error" in proc.stderr
    assert not out.exists()


def test_body_ready_reads_only_the_body() -> None:
    assert capture_web.body_ready('<body class="shot" data-ready="1"><div>') == "1"
    assert capture_web.body_ready('<body data-ready="0"><div class="narration" data-ready="1">') == "0"
    assert capture_web.body_ready('<body data-ready="error">') == "error"
    assert capture_web.body_ready("<body>") is None


def test_capture_exits_3_without_shell(tmp_path: Path) -> None:
    env = {**os.environ, "RG_HEADLESS_SHELL": str(tmp_path / "missing")}
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "capture_web.py"), "#/", str(tmp_path / "x.png")],
                          check=False, capture_output=True, text=True, timeout=60, cwd=ROOT, env=env)
    assert proc.returncode == 3
    assert not (tmp_path / "x.png").exists()


def test_same_run_name_in_two_roots_is_flagged_and_does_not_verify(tmp_path: Path) -> None:
    """A copy of one run dropped into runs/ under another run's name shadows it in the list:
    the row says so, and the copy does not verify as that run (its run id says otherwise)."""
    live, canon = tmp_path / "runs", tmp_path / "examples"
    live.mkdir()
    canon.mkdir()
    shutil.copytree(FIXTURES / "run_demo", canon / "run_demo")
    shutil.copytree(FIXTURES / "run_demo", live / "other_run")
    shutil.copytree(FIXTURES / "run_demo", live / "run_demo")
    srv, _ = start(roots=(live, canon))
    c = Client(srv)
    try:
        rows = {r["id"]: r for r in c.json("/api/runs")}
        assert rows["run_demo"]["same_id_in"] and rows["other_run"]["same_id_in"] == []
        assert rows["other_run"]["chain_intact"] is False and "holds run" in rows["other_run"]["not_verified"]
    finally:
        srv.shutdown()
        srv.server_close()
