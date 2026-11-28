"""Export the finalist deck to PDF: one 16:9 page per slide, videos replaced by their poster frame.

    uv run python docs/pitch/export_pdf.py              # fill, print, check, copy
    uv run python docs/pitch/export_pdf.py --png /tmp/pages   # also render every page to PNG (pdftoppm)

1. Fills the template like ``fill.py --map docs/pitch/numbers.map.json --write`` (numbers from results/).
2. Writes ``build/slides.print.html``: the filled deck with every ``<video>`` swapped for an
   ``<img>`` of its ``poster`` (a PDF cannot play video; a deck without a poster is refused).
3. Prints it with the cached chrome-headless-shell (the one scripts/capture_web.py uses, or
   ``RG_HEADLESS_SHELL``) using the deck's own ``@media print`` rules: page 1600x900 px, no margins,
   no header or footer. Only ``file://`` URLs; nothing is fetched from the network.
4. Checks the page count equals the number of slides and the size is under 10 MB, then copies
   ``build/slides.pdf`` to ``docs/pitch/robot-guard-slides.pdf`` (the committed copy).

Exit codes: 0 ok, 1 a check failed, 3 headless shell not found.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PITCH_DIR = Path(__file__).resolve().parent
ROOT = PITCH_DIR.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(PITCH_DIR))

import fill  # noqa: E402
from capture_web import find_shell  # noqa: E402

BUILD = PITCH_DIR / "build"
OUT = PITCH_DIR / "robot-guard-slides.pdf"
MAX_BYTES = 10 * 1024 * 1024
VIDEO_RE = re.compile(r"<video\b([^>]*)>.*?</video>", re.S | re.I)
ATTR_RE = re.compile(r'\b([a-z-]+)="([^"]*)"', re.I)
# The poster stands where the video stood: same box as `.wow video` in slides.html.
POSTER_CSS = ("<style>img.poster { width: 1248px; height: 702px; align-self: center; object-fit: contain; }"
              "</style>\n</head>")


class ExportError(RuntimeError):
    pass


def print_copy(html: str) -> str:
    """The deck with every <video> replaced by an <img> of its poster frame."""
    def swap(m: re.Match[str]) -> str:
        attrs = dict(ATTR_RE.findall(m[1]))
        poster = attrs.get("poster")
        if not poster:
            raise ExportError(f"a <video> has no poster frame: {m[0][:120]}")
        cls = " ".join(filter(None, (attrs.get("class"), "poster")))
        alt = attrs.get("aria-label") or "video still"
        return f'<img class="{cls}" src="{poster}" alt="{alt}">'
    out = VIDEO_RE.sub(swap, html)
    if "</head>" not in out:
        raise ExportError("no </head> in the deck")
    return out.replace("</head>", POSTER_CSS, 1)


def page_count(pdf: bytes) -> int:
    return len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", pdf))


def slide_count(html: str) -> int:
    return len(re.findall(r'<section class="slide\b', html))


def local_refs(html: str) -> list[str]:
    """Every src/href in the deck; all must be relative (offline)."""
    return re.findall(r'\b(?:src|href|poster)="([^"]*)"', html)


def fill_deck() -> Path:
    """Run fill.py --write quietly; returns build/slides.html."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fill.main(["--map", str(PITCH_DIR / "numbers.map.json"), "--write"])
    if rc not in (0, None) or not (BUILD / "slides.html").is_file():
        raise ExportError("fill.py failed:\n" + buf.getvalue()[-2000:])
    return BUILD / "slides.html"


def to_pdf(shell: Path, html_path: Path, pdf_path: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="rg-pdf-") as profile:
        cmd = [str(shell), "--headless", "--disable-gpu", "--no-first-run", "--disable-extensions",
               "--disable-background-networking", "--allow-file-access-from-files",
               f"--user-data-dir={profile}", "--no-pdf-header-footer", "--virtual-time-budget=5000",
               f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()]
        r = subprocess.run(cmd, capture_output=True, timeout=120, check=False)
    if r.returncode != 0 or not pdf_path.is_file():
        raise ExportError(f"chrome exit {r.returncode}: {r.stderr.decode(errors='replace')[-800:]}")


def export(png_dir: Path | None = None) -> Path:
    src = fill_deck()
    html = src.read_text(encoding="utf-8")
    external = [u for u in local_refs(html) if re.match(r"^(https?:)?//", u)]
    if external:
        raise ExportError(f"the deck loads from the network: {external}")
    missing = [u for u in local_refs(html) if u and not u.startswith("#") and not (BUILD / u).exists()]
    if missing:
        raise ExportError(f"the deck points at missing files: {missing}")
    printable = BUILD / "slides.print.html"
    printable.write_text(print_copy(html), encoding="utf-8")
    shell = find_shell()
    if shell is None:
        raise FileNotFoundError("chrome-headless-shell not found (npx playwright install chromium-headless-shell)")
    pdf = BUILD / "slides.pdf"
    to_pdf(shell, printable, pdf)
    data = pdf.read_bytes()
    want, got = slide_count(html), page_count(data)
    if got != want:
        raise ExportError(f"{got} PDF pages for {want} slides (a slide overflowed onto a second page?)")
    if len(data) >= MAX_BYTES:
        raise ExportError(f"PDF is {len(data) / 1e6:.1f} MB, over 10 MB")
    shutil.copyfile(pdf, OUT)
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["pdftoppm", "-png", "-r", "48", str(pdf), str(png_dir / "page")], check=True)
    print(f"{pdf.relative_to(ROOT)}: {got} pages, {len(data) / 1e6:.2f} MB -> copied to {OUT.relative_to(ROOT)}")
    return OUT


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--png", type=Path, help="also render each page to PNG in this folder (needs pdftoppm)")
    a = ap.parse_args(argv)
    try:
        export(a.png)
    except FileNotFoundError as e:
        print(f"export_pdf: {e}", file=sys.stderr)
        return 3
    except ExportError as e:
        print(f"export_pdf: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
