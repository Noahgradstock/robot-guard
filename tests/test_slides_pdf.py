"""docs/pitch/export_pdf.py and the offline deck: posters replace videos, one page per slide, no network."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "docs" / "pitch"))

import export_pdf as ep  # noqa: E402

DECK = ROOT / "docs" / "pitch" / "slides.html"


def test_print_copy_swaps_every_video_for_its_poster():
    html = DECK.read_text(encoding="utf-8")
    assert "<video" in html
    out = ep.print_copy(html)
    assert "<video" not in out and "</video>" not in out
    assert '<img class="media poster" src="../../media/hero.png"' in out
    assert "img.poster" in out and out.count("<section") == html.count("<section")


def test_print_copy_refuses_a_video_without_a_poster():
    with pytest.raises(ep.ExportError, match="no poster"):
        ep.print_copy('<html><head></head><body><video src="a.mp4"></video></body></html>')


def test_page_count_counts_pages_not_the_pages_tree():
    pdf = b"<< /Type /Pages /Kids [3 0 R 4 0 R] >> << /Type /Page >> << /Type/Page /Parent 2 0 R >>"
    assert ep.page_count(pdf) == 2


def test_deck_is_offline_and_every_file_it_points_at_exists():
    """The filled copy lives in docs/pitch/build/, so paths resolve from there."""
    html = DECK.read_text(encoding="utf-8")
    assert "http" not in html and "url(" not in html and "@import" not in html
    refs = ep.local_refs(html)
    assert refs, "no media found"
    build = ROOT / "docs" / "pitch" / "build"
    for ref in refs:
        assert not re.match(r"^(https?:)?//", ref), ref
        assert (build / ref).resolve().is_file(), ref
    for asset in (ROOT / "docs" / "pitch" / "assets").iterdir():
        assert b"http" not in asset.read_bytes(), asset


def test_committed_pdf_has_one_page_per_slide_and_is_small():
    pdf = ROOT / "docs" / "pitch" / "robot-guard-slides.pdf"
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF")
    assert len(data) < ep.MAX_BYTES
    assert ep.page_count(data) == ep.slide_count(DECK.read_text(encoding="utf-8")) == 8
    size = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", data)
    assert size and abs(float(size[1]) / float(size[2]) - 16 / 9) < 0.01
