"""Checks for the WP8 pitch package.

Run from the repo root: ``uv run pytest -q docs/pitch/test_pitch.py``.
(pytest.ini's ``testpaths = tests`` means a bare ``pytest -q`` does not collect this file.)
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

PITCH = Path(__file__).resolve().parent
DOCS = ("PITCH.md", "FINALIST_TALK.md", "QA.md", "VIDEO_SCRIPT.md", "ONE_PAGER.md", "slides.html")
HYPE = ("revolutionary", "game-changing", "game changer", "game-changer", "groundbreaking", "cutting-edge",
        "cutting edge", "seamless", "unprecedented", "disrupt", "world-class", "best-in-class", "magic",
        "guarantee", "always safe", "100% safe", "100 % safe", "bulletproof", "unbreakable")
FORBIDDEN_CLAIMS = ("726", "one year", "1 year", "approved by noa")


def _load_fill():
    spec = importlib.util.spec_from_file_location("pitch_fill", PITCH / "fill.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["pitch_fill"] = module
    spec.loader.exec_module(module)
    return module


fill = _load_fill()


def _text(name: str) -> str:
    return (PITCH / name).read_text(encoding="utf-8")


def _words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9{}_'’.%-]+", text))


# ---------------------------------------------------------------- deliverables and tone

@pytest.mark.parametrize("name", DOCS + ("PLACEHOLDERS.md",))
def test_deliverable_exists_and_is_not_empty(name: str) -> None:
    assert len(_text(name)) > 500, name


@pytest.mark.parametrize("name", DOCS)
def test_no_hype_words(name: str) -> None:
    low = _text(name).lower()
    found = [w for w in HYPE if re.search(rf"\b{re.escape(w)}\b", low)]
    assert not found, f"{name}: hype or overclaim words {found}"


@pytest.mark.parametrize("name", DOCS)
def test_no_forbidden_claims(name: str) -> None:
    low = _text(name).lower()
    assert not [c for c in FORBIDDEN_CLAIMS if c in low], name


@pytest.mark.parametrize("name", DOCS)
def test_certified_and_safe_only_in_negated_form(name: str) -> None:
    """'certified' may appear only as 'not certified' / 'not a certified'; 'is safe' never."""
    for line in _text(name).splitlines():
        low = line.lower()
        for m in re.finditer(r"\bcertif(?:ied|y)\b", low):
            before = low[max(0, m.start() - 40):m.start()]
            assert re.search(r"\bnot\b|\bnever\b|\bno\b|n't", before), \
                f"{name}: un-negated 'certified': {line.strip()}"
        assert not re.search(r"\b(is|are|now) safe\b", low), f"{name}: safety claim: {line.strip()}"


def test_simulation_is_disclosed_everywhere_it_matters() -> None:
    for name in ("PITCH.md", "ONE_PAGER.md", "VIDEO_SCRIPT.md", "FINALIST_TALK.md", "slides.html"):
        assert "simulation" in _text(name).lower(), name
    for name in ("PITCH.md", "ONE_PAGER.md", "VIDEO_SCRIPT.md", "slides.html", "FINALIST_TALK.md", "QA.md"):
        assert "{{AGENT_SOURCE}}" in _text(name), f"{name} must disclose who made the tool calls"


def test_agent_reaction_is_not_overclaimed() -> None:
    """With a scripted fixture the agent does not 'read' the reason; say what actually happens."""
    for name in DOCS:
        low = _text(name).lower()
        assert "reads the reason" not in low and "agent re-plans" not in low, name


def test_external_facts_are_stated_as_sourced() -> None:
    """armguard-mcp's 84/201 are plans its checker *accepted*, not human-approved; Qualia reads LeRobot data."""
    for name in DOCS:
        text = _text(name)
        assert not re.search(r"84 of 201[^.]{0,40}\bapproved\b", text), name
        assert not re.search(r"(Qualia[^.]{0,40}MCAP|MCAP[^.]{0,40}Qualia)", text), name
        assert "never slowed" not in text, name


def test_regulation_facts_match_research() -> None:
    pitch = _text("PITCH.md")
    assert "20 January 2027" in pitch
    assert "2023/1230" in pitch
    assert "1.1.9" in pitch and "1.2.1 (f)" in pitch
    assert "five years" in pitch
    assert "not legal advice" in pitch


# ---------------------------------------------------------------- placeholders

def test_every_placeholder_is_declared() -> None:
    usage = fill.used_keys([PITCH / n for n in DOCS])
    declared = fill.declared_keys()
    assert usage, "expected placeholders in the templates"
    assert set(usage) <= declared, sorted(set(usage) - declared)


def test_text_keys_are_declared() -> None:
    assert fill.TEXT_KEYS <= fill.declared_keys()


def test_bare_measured_numbers_are_placeholders() -> None:
    """Result-like numbers (cm, ms, k/N) in the talk, video and slides must be placeholders."""
    for name in DOCS:
        text = re.sub(r"https?://\S+", " ", _text(name))  # dates and ids inside source links are not results
        # "20 cm/s" is the commanded speed (scenario input), so cm/s is not matched here.
        literal = re.findall(r"\b\d+(?:\.\d+)?\s?(?:cm|mm|ms|µs)\b(?!/)", text)
        assert not literal, f"{name}: literal measurements {literal}; use {{{{KEY}}}} placeholders"
        for m in re.finditer(r"\b(\d+)\s?/\s?(\d+)\b", text):
            if m.group(0) in {"2 / 8", "3 / 8", "4 / 8", "5 / 8", "6 / 8", "7 / 8", "8 / 8", "2023/1230", "2026/1744"}:
                continue
            raise AssertionError(f"{name}: literal ratio {m.group(0)!r}; use a placeholder")


# ---------------------------------------------------------------- video script

SEG_RE = re.compile(r"^### (\d+)–(\d+) s", re.MULTILINE)


def test_video_segments_cover_0_to_120_contiguously() -> None:
    segs = [(int(a), int(b)) for a, b in SEG_RE.findall(_text("VIDEO_SCRIPT.md"))]
    assert segs[0][0] == 0 and segs[-1][1] == 120
    for (a0, b0), (a1, _) in zip(segs, segs[1:]):
        assert b0 == a1, f"gap or overlap at {b0}–{a1}"
    # matches the shot boundaries of the video
    assert [b for _, b in segs] == [6, 16, 24, 44, 56, 78, 92, 104, 114, 120]


def _vo_lines(text: str) -> list[str]:
    return [ln[3:].strip() for ln in text.splitlines() if ln.startswith("VO:")]


def test_video_voiceover_word_budget() -> None:
    vo = _vo_lines(_text("VIDEO_SCRIPT.md"))
    words = sum(_words(v) for v in vo)
    print(f"video voiceover: {words} words in {len(vo)} lines")
    assert 150 <= words <= 280


# Spoken length of a filled placeholder, in words ("37 out of 500" = "thirty-seven out of five hundred").
SPOKEN = {"k/N": 6, "N": 2, "num": 3}
VO_SPARE_S = 1.5  # each scene is max(video, voice + 1.5 s)


def _spoken_words(line: str) -> int:
    """Words as said aloud: each placeholder counts at its spoken length, not as one token."""
    total = 0
    for key in fill.PLACEHOLDER_RE.findall(line):
        if key.endswith(("_FA", "_FB", "_TIPBLIND")):
            total += SPOKEN["k/N"]
        elif key in {"N1_N", "N1_RISKY", "N4_CLASSES", "N5_RUNS"}:
            total += SPOKEN["N"]
        else:
            total += SPOKEN["num"]
    rest = fill.PLACEHOLDER_RE.sub(" ", line)
    years = len(re.findall(r"\b\d{3,}\b", rest))  # "2027" is said as three words
    return total + _words(rest) + 2 * years


def test_video_voice_fits_each_segment() -> None:
    """At 175 words/min (say -r 175) each segment's voice plus 1.5 s must fit its slot."""
    text = _text("VIDEO_SCRIPT.md")
    starts = [m.start() for m in SEG_RE.finditer(text)] + [len(text)]
    for (a, b), s0, s1 in zip(SEG_RE.findall(text), starts, starts[1:]):
        words = sum(_spoken_words(v) for v in _vo_lines(text[s0:s1]))
        seconds = words / 175 * 60 + VO_SPARE_S
        print(f"video {a}–{b} s: {words} spoken words, {seconds:.1f} s with spare")
        assert seconds <= int(b) - int(a), f"{a}–{b} s: {words} words need {seconds:.1f} s"


# ---------------------------------------------------------------- finalist talk

def test_talk_speakers_and_length() -> None:
    text = _text("FINALIST_TALK.md")
    spoken: list[str] = []
    current: str | None = None
    for line in text.splitlines():
        m = re.match(r"^\*\*(\w+):\*\*\s*(.*)", line)
        if m:
            current = m.group(1)
            assert current in {"Noa", "Isak"}, current
            spoken.append(m.group(2))
        elif current and line and not line.startswith(("#", "|", "```", "-", "uv ")):
            spoken.append(line)
        elif not line or line.startswith("#"):
            current = None
    words = _words(re.sub(r"\*\[[^\]]*\]\*", "", " ".join(spoken)))
    print(f"finalist talk: {words} spoken words")
    assert 300 <= words <= 450, words
    assert "fallback" in text.lower()
    for stamp in ("0:00", "0:20", "0:50", "1:50", "2:30"):
        assert stamp in text


# ---------------------------------------------------------------- QA

JUDGES = ("Dorffer", "Rasmussen", "Rydahl", "Fällström", "Flohr", "Therén-Rönn")


def test_qa_has_twelve_questions_two_per_judge() -> None:
    text = _text("QA.md")
    questions = re.findall(r"^\*\*(\d+)\. .+\?\*\*$", text, flags=re.MULTILINE)
    assert [int(q) for q in questions] == list(range(1, 13))
    sections = re.split(r"^## ", text, flags=re.MULTILINE)[1:]
    assert len(sections) == len(JUDGES)
    for judge, section in zip(JUDGES, sections):
        assert judge in section.splitlines()[0]
        assert len(re.findall(r"^\*\*\d+\. ", section, flags=re.MULTILINE)) == 2, judge


# ---------------------------------------------------------------- slides

class _Scan(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.slides = 0
        self.external: list[str] = []
        self.has_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "section" and "slide" in (a.get("class") or "").split():
            self.slides += 1
        if tag == "title":
            self.has_title = True
        for key in ("src", "href"):
            url = a.get(key) or ""
            if re.match(r"^(https?:)?//", url) and not url.startswith("https://fonts.googleapis.com"):
                self.external.append(url)


def test_slides_self_contained_6_to_8() -> None:
    html = _text("slides.html")
    scan = _Scan()
    scan.feed(html)
    assert 6 <= scan.slides <= 8, scan.slides
    assert not scan.external, scan.external
    assert scan.has_title
    assert "@import" not in html
    assert "innerHTML" not in html
    assert "keydown" in html and "ArrowRight" in html and "ArrowLeft" in html
    assert "1600px" in html and "900px" in html  # 16:9 stage


# ---------------------------------------------------------------- fill.py

def _results(tmp_path: Path) -> Path:
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "paired.json").write_text(json.dumps(
        {"n": 7, "systems": {"v0": {"fa": {"k": 3, "ci": [0.1, 0.25]}}}, "bad": float("nan"),
         "flag": True}))
    return tmp_path


def test_fill_reads_values_from_file(tmp_path: Path) -> None:
    root = _results(tmp_path)
    got = fill.resolve("N1_V0_FA", {"file": "results/paired.json",
                                    "paths": {"k": "systems.v0.fa.k", "n": "n"}, "fmt": "{k}/{n}"}, root)
    assert got.value == "3/7"
    ci = fill.resolve("N1_V0_FA_CI", {"file": "results/paired.json",
                                      "paths": {"lo": "systems.v0.fa.ci.0", "hi": "systems.v0.fa.ci.1"},
                                      "scale": {"lo": 100, "hi": 100}, "fmt": "{lo:.1f}–{hi:.1f} %"}, root)
    assert ci.value == "10.0–25.0 %"


@pytest.mark.parametrize("entry, msg", [
    ({"text": "5/500"}, "only"),                                                     # numbers can't be typed
    ({"file": "results/paired.json", "paths": {"n": "n"}, "fmt": "0/500"}, "digits"),  # ... nor via fmt
    ({"file": "results/paired.json", "paths": {"n": "n"}, "fmt": "{n}00"}, "digits"),
    ({"file": "results/paired.json", "paths": {"n": "n"}, "fmt": "{n.real}"}, "does not match"),
    ({"file": "results/paired.json", "paths": {"n": "n"}, "fmt": "{n[0]}"}, "does not match"),
    ({"file": "results/paired.json", "paths": {"n": "n"}, "fmt": "{n!r}"}, "does not match"),
    ({"file": "results/paired.json", "paths": {"n": "n", "k": "systems.v0.fa.k"}, "fmt": "{n}"}, "unused"),
    ({"file": "results/paired.json", "paths": {"n": "n"}, "fmt": "{n}", "scale": {"n": 6}}, "power of ten"),
    ({"file": "results/paired.json", "paths": {"n": "n"}, "fmt": "{n}", "scale": {"n": True}}, "power of ten"),
    ({"file": "results/paired.json", "paths": {"n": "n"}, "fmt": "{n}", "require": {"flag": False}}, "require"),
    ({"file": "results/paired.json", "paths": {"n": "n"}, "fmt": "{n}", "value": 5}, "unknown fields"),
    ({"file": "results/missing.json", "paths": {"n": "n"}, "fmt": "{n}"}, "does not exist"),
    ({"file": "results/paired.json", "paths": {"n": "nope"}, "fmt": "{n}"}, "missing"),
    ({"file": "results/paired.json", "paths": {"n": "flag"}, "fmt": "{n}"}, "expected a number"),
    ({"file": "results/paired.json", "paths": {"n": "bad"}, "fmt": "{n}"}, "not finite"),
    ({"file": "../outside.json", "paths": {"n": "n"}, "fmt": "{n}"}, "outside"),
    ({"file": "results/paired.json", "paths": {"n": "n"}, "fmt": "{k}"}, "does not match"),
    ({"file": "results/paired.json", "paths": {"n": "systems.v0.fa.ci.9"}, "fmt": "{n}"}, "out of range"),
])
def test_fill_refuses_unmeasured_values(tmp_path: Path, entry: dict, msg: str) -> None:
    root = _results(tmp_path)
    with pytest.raises(fill.FillError, match=msg):
        fill.resolve("N1_N", entry, root)


def test_fill_require_pins_the_element(tmp_path: Path) -> None:
    root = _results(tmp_path)
    got = fill.resolve("N1_N", {"file": "results/paired.json", "require": {"flag": True, "systems.v0.fa.k": 3},
                                "paths": {"n": "n"}, "fmt": "{n}"}, root)
    assert got.value == "7"


def test_fill_text_keys_and_render() -> None:
    res = fill.resolve("VIDEO_URL", {"text": "https://example.org/v"})
    out = fill.render("see {{VIDEO_URL}} and {{N1_N}}", {"VIDEO_URL": res})
    assert out == "see https://example.org/v and {{N1_N}}"


def test_fill_agent_source_is_an_exact_disclosure() -> None:
    for ok in sorted(fill.AGENT_SOURCES):
        assert fill.resolve("AGENT_SOURCE", {"text": ok}).value == ok
    with pytest.raises(fill.FillError, match="one of"):
        fill.resolve("AGENT_SOURCE", {"text": "live Claude"})


def test_fill_escapes_values_in_html() -> None:
    res = fill.resolve("REAL_ARM_STATUS", {"text": "<img src=x onerror=alert(1)>"})
    out = fill.render("<p>{{REAL_ARM_STATUS}}</p>", {"REAL_ARM_STATUS": res}, as_html=True)
    assert "<img" not in out and "&lt;img" in out


def test_fill_resolve_all_collects_errors(tmp_path: Path) -> None:
    root = _results(tmp_path)
    done, errors = fill.resolve_all({"_note": "x", "N1_N": {"file": "results/paired.json", "paths": {"n": "n"},
                                                            "fmt": "{n}"}, "N4_CLASSES": "oops",
                                     "N1_TYPO": {"text": "x"}}, root)
    assert set(done) == {"N1_N"} and len(errors) == 2
    assert any("not declared" in e for e in errors)


def test_fill_check_cli_lists_keys(capsys: pytest.CaptureFixture[str]) -> None:
    assert fill.main(["--check"]) == 0
    assert "N1_V0_FA" in capsys.readouterr().out


def test_example_map_is_valid_json_with_known_keys() -> None:
    data = json.loads(_text("numbers.map.example.json"))
    keys = {k for k in data if not k.startswith("_")}
    assert keys <= fill.declared_keys()
    for key in keys:  # every entry passes the static checks, so only the files can be missing
        if "text" in data[key]:
            fill.resolve(key, data[key])
        else:
            fill.check_entry(key, data[key])


def test_fill_reads_jsonl_as_list_of_lines(tmp_path: Path) -> None:
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "events.jsonl").write_text(
        '{"id": "e1", "data": {"n": 4}}\n\n{"id": "e2", "data": {"hits": [{"index": 3}], "n": 9}}\n')
    got = fill.resolve("S1_WAYPOINT", {"file": "run/events.jsonl", "require": {"1.id": "e2"},
                                       "paths": {"i": "1.data.hits.0.index", "n": "1.data.n"},
                                       "fmt": "{i}/{n}"}, tmp_path)
    assert got.value == "3/9"
    with pytest.raises(fill.FillError, match="require"):
        fill.resolve("S1_WAYPOINT", {"file": "run/events.jsonl", "require": {"1.id": "e1"},
                                     "paths": {"n": "1.data.n"}, "fmt": "{n}"}, tmp_path)


def test_live_map_resolves_against_the_canonical_files() -> None:
    """numbers.map.json must resolve with no errors, so every number on a slide comes from a file."""
    mapping = json.loads(_text("numbers.map.json"))
    done, errors = fill.resolve_all(mapping)
    assert not errors, errors
    used = fill.used_keys([PITCH / n for n in DOCS])
    assert set(used) - set(done) <= {"VIDEO_URL", "REPO_URL"}, sorted(set(used) - set(done))
    slides = set(fill.used_keys([PITCH / "slides.html"]))
    assert slides <= set(done), sorted(slides - set(done))
