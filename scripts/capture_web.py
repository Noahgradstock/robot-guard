"""Screenshot an Incident Review page with the cached chrome-headless-shell.

    uv run python scripts/capture_web.py "#/run/run_demo/i/I001?shot=1&tick=60" out.png
    uv run python scripts/capture_web.py "#/" runs.png --size 1920x1080 --dom runs.html

Starts its own review server on a free 127.0.0.1 port (or uses ``--base`` for a
running one), loads the page once with ``--dump-dom`` to check it finished
rendering (``<body data-ready="1">``), then takes the screenshot with
``--virtual-time-budget`` so the result does not depend on wall-clock timing.

Exit codes: 0 ok, 2 bad arguments, 3 headless shell not found (the video then
uses its PIL fallback), 4 the page did not finish rendering or the capture failed.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

SHELL_GLOB = str(Path.home() / "Library/Caches/ms-playwright/chromium_headless_shell-*"
                 / "chrome-headless-shell-mac-arm64/chrome-headless-shell")
SIZE_RE = re.compile(r"^([1-9][0-9]{2,4})x([1-9][0-9]{2,4})$")
ROUTE_RE = re.compile(r"^#/[A-Za-z0-9_./?=&%-]*$")
# The page marks <body data-ready="1"> when done, "error" when the route failed to load.
BODY_READY_RE = re.compile(r'<body\b[^>]*\bdata-ready="([^"]*)"')
TIMEOUT_S = 90


def find_shell() -> Path | None:
    """The newest cached chrome-headless-shell binary, or None."""
    env = os.environ.get("RG_HEADLESS_SHELL")
    if env:
        return Path(env) if Path(env).is_file() else None
    hits = sorted(glob.glob(SHELL_GLOB))
    return Path(hits[-1]) if hits else None


@contextmanager
def review_server(base: str | None, roots: tuple[Path, ...] | None = None) -> Iterator[str]:
    """Yield a base URL: the given one, or a private in-process server on a free port."""
    if base:
        yield base.rstrip("/")
        return
    from blackbox_serve import DEFAULT_ROOTS, ReviewServer

    srv = ReviewServer(0, quiet=True, roots=roots or DEFAULT_ROOTS)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield srv.origin
    finally:
        srv.shutdown()
        srv.server_close()


def body_ready(html: str) -> str | None:
    """The ``data-ready`` value on <body> in a dumped DOM, or None."""
    m = BODY_READY_RE.search(html)
    return m[1] if m else None


def chrome(shell: Path, url: str, size: tuple[int, int], extra: list[str], budget_ms: int) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory(prefix="rg-chrome-") as profile:
        cmd = [str(shell), "--headless", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
               "--disable-extensions", "--disable-background-networking", "--force-device-scale-factor=1",
               f"--user-data-dir={profile}", f"--window-size={size[0]},{size[1]}",
               f"--virtual-time-budget={budget_ms}", *extra, url]
        if hasattr(os, "geteuid") and os.geteuid() == 0:   # a cloud container runs as root; Chrome needs this
            cmd.insert(1, "--no-sandbox")
        return subprocess.run(cmd, capture_output=True, timeout=TIMEOUT_S, check=False)


def capture(route: str, out: Path, size: tuple[int, int], *, base: str | None = None,
            dom_out: Path | None = None, budget_ms: int = 4000, roots: tuple[Path, ...] | None = None) -> int:
    """Check the page renders, then screenshot it. Returns an exit code."""
    shell = find_shell()
    if shell is None:
        print(f"capture_web: chrome-headless-shell not found ({SHELL_GLOB})", file=sys.stderr)
        return 3
    with review_server(base, roots) as origin:
        url = f"{origin}/{route}"
        dom = chrome(shell, url, size, ["--dump-dom"], budget_ms)
        html = dom.stdout.decode("utf-8", "replace")
        if dom_out:
            dom_out.parent.mkdir(parents=True, exist_ok=True)
            dom_out.write_text(html, encoding="utf-8")
        ready = body_ready(html)
        if ready != "1":
            what = "shows an error" if ready == "error" else "did not finish rendering"
            print(f"capture_web: page {what}: {url}", file=sys.stderr)
            print(dom.stderr.decode("utf-8", "replace")[-800:], file=sys.stderr)
            return 4
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="rg-shot-") as tmp:
            png = Path(tmp) / "shot.png"   # fresh path, so a stale image can never pass
            shot = chrome(shell, url, size, [f"--screenshot={png}"], budget_ms)
            if shot.returncode != 0 or not png.is_file():
                print(f"capture_web: screenshot failed (exit {shot.returncode})", file=sys.stderr)
                print(shot.stderr.decode("utf-8", "replace")[-800:], file=sys.stderr)
                return 4
            os.replace(png, out)
    print(f"{out}  {size[0]}x{size[1]}  {url}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Screenshot an Incident Review route.")
    ap.add_argument("route", help='hash route, e.g. "#/run/run_demo/i/I001?shot=1&tick=60"')
    ap.add_argument("out", type=Path, help="PNG path to write")
    ap.add_argument("--size", default="1920x1080", help="WIDTHxHEIGHT (default 1920x1080)")
    ap.add_argument("--base", help="use a running server, e.g. http://127.0.0.1:8765")
    ap.add_argument("--dom", type=Path, help="also save the rendered DOM here")
    ap.add_argument("--budget-ms", type=int, default=4000, help="virtual time budget (default 4000)")
    ap.add_argument("--runs-dir", action="append", type=Path,
                    help="run roots for the private server (repeatable; default: runs, examples/runs, tests/fixtures)")
    args = ap.parse_args(argv)
    m = SIZE_RE.fullmatch(args.size)
    if not m or not ROUTE_RE.fullmatch(args.route):
        print("capture_web: bad --size or route (must start with #/)", file=sys.stderr)
        return 2
    if args.base and not re.fullmatch(r"http://(127\.0\.0\.1|localhost):[0-9]{1,5}/?", args.base):
        print("capture_web: --base must be a local http://127.0.0.1:<port> URL", file=sys.stderr)
        return 2
    return capture(args.route, args.out, (int(m[1]), int(m[2])), base=args.base, dom_out=args.dom,
                   budget_ms=args.budget_ms, roots=tuple(p.resolve() for p in args.runs_dir) if args.runs_dir else None)


if __name__ == "__main__":
    raise SystemExit(main())
