"""One-command stage demo for the finalist pitch: policy, before, after, why, numbers.

    uv run python scripts/stage.py                     # each step waits for a key (presenter clicker)
    uv run python scripts/stage.py --auto --delay 6    # timed, no keys
    uv run python scripts/stage.py --auto --delay 0 --no-viewer --no-browser   # the end-to-end test
    ./scripts/stage.sh [same options]

Five steps, big terminal output:

1. The policy in plain language (each sentence and what the code does with it) and
   its approval status. Not approved by a person yet: a clear hint, then the run
   uses the labelled demo approval from docs/RUNBOOK.md section 1
   (``approve_policy.py --demo runs/demo-policy``, stamped "demo-operator (night
   build)"); the original policy stays unapproved. ``--strict-approval`` refuses instead.
2. nurse_handover with guard v0 (tip only), v1 in shadow: ALLOWED, and the black
   box sees the open jaw inside the nurse zone.
3. The same seed and tool calls with guard v1 (whole arm): BLOCK R1 in milliseconds,
   before any motion; the agent closes the gripper and holds further away.
4. Incident Review (``blackbox_serve.py``) opened on the "Why?" view of that block.
5. The headline numbers, read from results/ and examples/runs through the same
   map the slides use (docs/pitch/numbers.map.json).

Steps 2 and 3 are real runs on this laptop (MuJoCo, our guard, a new black-box run
folder in runs/), driven by the scripted fixture in scenarios/nurse_handover.json:
no Claude login, no network and no real arm needed. Each run is shown in the
interactive MuJoCo viewer (``stage_viewer.py``, under ``mjpython`` on macOS); if the
viewer cannot start, the rendered side-by-side video docs/media/nurse_compare.mp4
is opened instead and the demo goes on.

Keys while waiting: Enter, Space, Right arrow, Page Down or N = next; Q = quit.
The viewer window forwards the same keys. The browser does not: after step 4,
Cmd-Tab back to the terminal.

Optional step 6, ``--live-rule ["SENTENCE"]``: "Say a new rule". A judge or Noa
types one sentence (Enter = the demo sentence), Claude compiles it once, the
plain-language diff is shown, a person types their name and y, and nurse_handover
runs again with guard v1 under the new policy next to the step 3 run: the verdict
that changed, the new rule id and the black box's "Why?" line. See
``scripts/live_rule.py``. ``--live-rule-offline`` uses the canned compile, labelled
on screen and in the log. Without Claude, step 6 says so and offers the canned one.

Exit codes: 0 done, 1 the policy cannot be loaded (or is unapproved with
``--strict-approval``), 2 bad arguments, 3 a run did not match its scenario's
expectations (the demo still runs to the end and says which); with ``--live-rule``,
step 6's code from live_rule.py when it did not finish (4 not approved, 5 rejected
or nothing enforceable, 6 Claude unavailable).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib.util
import io
import json
import os
import queue
import re
import select
import shutil
import socket
import subprocess
import sys
import textwrap
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

POLICY = ROOT / "policies" / "hospital.json"
DEMO_DIR = ROOT / "runs" / "demo-policy"
VIDEO = ROOT / "docs" / "media" / "nurse_compare.mp4"
NUMBERS_MAP = ROOT / "docs" / "pitch" / "numbers.map.json"
FILL = ROOT / "docs" / "pitch" / "fill.py"
SCENARIO = "nurse_handover"
REVIEW_PORT = 8765
STEPS = 5

EXIT_OK, EXIT_POLICY, EXIT_ARGS, EXIT_MISMATCH = 0, 1, 2, 3


def _rel(p: Path) -> str:
    """``p`` relative to the repo root when it is inside it."""
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


# ---------------------------------------------------------------- terminal output

GLYPHS = {
    "A": [" ### ", "#   #", "#####", "#   #", "#   #"], "B": ["#### ", "#   #", "#### ", "#   #", "#### "],
    "C": [" ####", "#    ", "#    ", "#    ", " ####"], "D": ["#### ", "#   #", "#   #", "#   #", "#### "],
    "E": ["#####", "#    ", "#### ", "#    ", "#####"], "F": ["#####", "#    ", "#### ", "#    ", "#    "],
    "G": [" ####", "#    ", "#  ##", "#   #", " ### "], "H": ["#   #", "#   #", "#####", "#   #", "#   #"],
    "I": [" ### ", "  #  ", "  #  ", "  #  ", " ### "], "K": ["#   #", "#  # ", "###  ", "#  # ", "#   #"],
    "L": ["#    ", "#    ", "#    ", "#    ", "#####"], "M": ["#   #", "## ##", "# # #", "#   #", "#   #"],
    "N": ["#   #", "##  #", "# # #", "#  ##", "#   #"], "O": [" ### ", "#   #", "#   #", "#   #", " ### "],
    "P": ["#### ", "#   #", "#### ", "#    ", "#    "], "R": ["#### ", "#   #", "#### ", "#  # ", "#   #"],
    "S": [" ####", "#    ", " ### ", "    #", "#### "], "T": ["#####", "  #  ", "  #  ", "  #  ", "  #  "],
    "U": ["#   #", "#   #", "#   #", "#   #", " ### "], "V": ["#   #", "#   #", "#   #", " # # ", "  #  "],
    "W": ["#   #", "#   #", "# # #", "## ##", "#   #"], "0": [" ### ", "#  ##", "# # #", "##  #", " ### "],
    "1": ["  #  ", " ##  ", "  #  ", "  #  ", " ### "], "2": [" ### ", "#   #", "  ## ", " #   ", "#####"],
    "3": ["#### ", "    #", " ### ", "    #", "#### "], "4": ["#   #", "#   #", "#####", "    #", "    #"],
    "5": ["#####", "#    ", "#### ", "    #", "#### "], "6": [" ### ", "#    ", "#### ", "#   #", " ### "],
    "7": ["#####", "    #", "   # ", "  #  ", "  #  "], "8": [" ### ", "#   #", " ### ", "#   #", " ### "],
    "9": [" ### ", "#   #", " ####", "    #", " ### "], "/": ["    #", "   # ", "  #  ", " #   ", "#    "],
    ".": ["   ", "   ", "   ", "   ", " # "], " ": ["   ", "   ", "   ", "   ", "   "],
    "-": ["     ", "     ", " ### ", "     ", "     "],
}

COLOURS = {"red": "31", "green": "32", "yellow": "33", "blue": "34", "cyan": "36", "dim": "2", "bold": "1"}


class Out:
    """Big, plain terminal output; colour only on a terminal and without NO_COLOR."""

    def __init__(self, colour: bool) -> None:
        self.colour = colour
        self.total = STEPS

    def c(self, text: str, *styles: str) -> str:
        if not self.colour or not styles:
            return text
        return "".join(f"\033[{COLOURS[s]}m" for s in styles) + text + "\033[0m"

    @staticmethod
    def width() -> int:
        return shutil.get_terminal_size((100, 30)).columns

    def line(self, text: str = "", *styles: str, indent: int = 2) -> None:
        w = max(40, self.width() - indent)
        for i, part in enumerate(textwrap.wrap(text, w, subsequent_indent="  ") or [""]):
            print(" " * indent + self.c(part, *styles), flush=True)

    def big(self, text: str, *styles: str) -> None:
        """Block letters when every character has a glyph and the line fits; else bold capitals."""
        text = text.upper()
        rows = None
        if all(ch in GLYPHS for ch in text):
            rows = ["  " + " ".join(GLYPHS[ch][r] for ch in text).replace("#", "█") for r in range(5)]
            if max(len(r) for r in rows) > self.width():
                rows = None
        print()
        if rows is None:
            print("  " + self.c(">>> " + text + " <<<", "bold", *styles), flush=True)
        else:
            for r in rows:
                print(self.c(r.rstrip(), "bold", *styles), flush=True)
        print()

    def step(self, n: int, title: str) -> None:
        if self.colour:
            print("\033[2J\033[H", end="")   # clear the screen: one step per screen on the projector
        bar = "━" * min(self.width() - 2, 78)
        print()
        print("  " + self.c(bar, "dim"))
        print("  " + self.c(f"STEP {n}/{self.total}", "cyan", "bold") + "   " + self.c(title, "bold"))
        print("  " + self.c(bar, "dim"), flush=True)
        print()


# ---------------------------------------------------------------- pacing (keys or timer)

class Pacer:
    """Waits between steps: a key (Enter, Space, Right, Page Down, N; Q quits), a viewer key, or a timer."""

    def __init__(self, out: Out, auto: bool, delay: float) -> None:
        self.out, self.auto, self.delay = out, auto, delay
        self.remote: queue.Queue[str] = queue.Queue()   # "next"/"quit" forwarded by the viewer window

    def wait(self, what: str) -> None:
        if self.auto:
            if self.delay > 0:
                self.out.line(f"next: {what} in {self.delay:g} s", "dim")
                time.sleep(self.delay)
            return
        self.out.line(f"[Enter / Space / → / PgDn]  {what}      [Q] quit", "dim")
        if self._read() == "quit":
            raise KeyboardInterrupt

    def _read(self) -> str:
        while True:   # drain stale viewer keys from earlier steps
            try:
                self.remote.get_nowait()
            except queue.Empty:
                break
        if not sys.stdin.isatty():
            line = sys.stdin.readline()
            return "quit" if line.strip().lower() == "q" else "next"
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while True:
                try:
                    return self.remote.get_nowait()
                except queue.Empty:
                    pass
                ready, _, _ = select.select([fd], [], [], 0.1)
                if not ready:
                    continue
                key = os.read(fd, 1)
                if key == b"\x1b":   # an escape sequence: arrows, Page Down; read the rest of it
                    seq = b""
                    while select.select([fd], [], [], 0.03)[0]:
                        seq += os.read(fd, 1)
                    if seq in (b"[C", b"[6~", b"OC"):
                        return "next"
                    continue
                if key in (b"\n", b"\r", b" ", b"n", b"N"):
                    return "next"
                if key in (b"q", b"Q"):
                    return "quit"
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ---------------------------------------------------------------- viewer (or the video)

class Viewer:
    """The interactive MuJoCo viewer in its own process; falls back to the rendered video once."""

    def __init__(self, out: Out, pacer: Pacer, enabled: bool, auto: bool, speed: float) -> None:
        self.out, self.pacer, self.enabled, self.auto, self.speed = out, pacer, enabled, auto, speed
        self.proc: subprocess.Popen[str] | None = None
        self.video_opened = False
        self.broken: str | None = None

    def _command(self) -> tuple[list[str], dict[str, str]]:
        env = dict(os.environ)
        exe = Path(sys.executable)
        if sys.platform == "darwin":
            # launch_passive needs mjpython on macOS. uv's standalone Python keeps libpython in
            # <base_prefix>/lib, which mjpython does not find by itself.
            exe = exe.with_name("mjpython")
            lib = Path(sys.base_prefix) / "lib"
            env["DYLD_LIBRARY_PATH"] = os.pathsep.join(p for p in (str(lib), env.get("DYLD_LIBRARY_PATH")) if p)
        return [str(exe)], env

    def show(self, run_dir: Path, title: str) -> None:
        self.close()
        if not self.enabled:
            return
        if self.broken is None:
            cmd, env = self._command()
            if not Path(cmd[0]).exists():
                self.broken = f"{cmd[0]} not found"
            else:
                hold = 1.0 if self.auto else 3600.0
                self.proc = subprocess.Popen(
                    [*cmd, str(ROOT / "scripts" / "stage_viewer.py"), str(run_dir), "--title", title,
                     "--speed", str(self.speed), "--hold", str(hold), "--keys"],
                    cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if self._wait_ready(15.0):
                    threading.Thread(target=self._forward, args=(self.proc,), daemon=True).start()
                    self.out.line(f"MuJoCo viewer: {title} (replayed from this run's log)", "dim")
                    return
                err = ""
                if self.proc.poll() is not None and self.proc.stderr is not None:
                    err = self.proc.stderr.read().strip().splitlines()[-1:] or [""]
                    err = err[0]
                self.close()
                self.broken = err or "the viewer did not open in 15 s"
        self._video()

    def _wait_ready(self, timeout: float) -> bool:
        assert self.proc is not None and self.proc.stdout is not None
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.proc.poll() is not None:
                return False
            if select.select([self.proc.stdout], [], [], 0.1)[0]:
                if self.proc.stdout.readline().strip() == "ready":
                    return True
        return False

    def _forward(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            word = line.strip()
            if word in ("next", "quit"):
                self.pacer.remote.put(word)

    def wait_done(self, timeout: float = 30.0) -> None:
        """Timed mode: let the replay finish before the next step."""
        if self.proc is not None:
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                pass

    def _video(self) -> None:
        self.out.line(f"MuJoCo viewer unavailable ({self.broken}).", "yellow")
        if self.video_opened:
            self.out.line("The side-by-side video is already open: same runs, rendered from the logs.", "yellow")
            return
        opener = "open" if sys.platform == "darwin" else shutil.which("xdg-open")
        if opener and VIDEO.is_file():
            subprocess.run([opener, str(VIDEO)], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.video_opened = True
            self.out.line(f"Opened {_rel(VIDEO)} instead (press Space in the player; "
                          "Cmd-Tab back here). Say: \"same runs, rendered from the logs\".", "yellow")
        else:
            self.out.line(f"Play {VIDEO} on any laptop.", "yellow")

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


# ---------------------------------------------------------------- step 1: policy

@dataclasses.dataclass
class PolicyChoice:
    path: Path
    approved_by: str
    human: bool


def step_policy(out: Out, strict: bool) -> PolicyChoice | None:
    from robot_guard.policy import PolicyError, approval_path, load_policy, read_policy
    from scripts.approve_policy import DEMO_STAMP, demo, what_code_does

    try:
        policy = read_policy(POLICY)
    except PolicyError as e:
        out.line(f"policy: {e}", "red")
        return None
    out.line(f"The operator wrote {len(policy.rules)} rules in plain English ({_rel(POLICY.parent)}/"
             f"{policy.doc.source or POLICY.name}). Claude compiled them once; plain code checks every command:")
    print()
    for r in policy.rules:
        out.line(f"{r.id}  “{r.text}”", "bold")
        out.line(f"→ {_short_zones(what_code_does(r))}", "dim", indent=6)
    print()
    out.line(f"rules sha256 {policy.sha256[:16]}…", "dim")

    try:
        load_policy(POLICY, require_approval=True)
        rec = json.loads(approval_path(POLICY).read_text(encoding="utf-8"))
        out.big("APPROVED", "green")
        out.line(f"by {rec.get('approved_by')} at {rec.get('approved_at')} ({rec.get('how')}). "
                 "Any edit to the rules or their text voids it.", "green")
        return PolicyChoice(POLICY, str(rec.get("approved_by")), True)
    except (PolicyError, OSError, ValueError) as e:
        problem = str(e)
    out.big("NOT APPROVED", "yellow")
    out.line("No person has approved these rules yet." if problem.startswith("no approval")
             else f"The approval on file does not hold: {problem}", "yellow")
    out.line("A person approves the rules before the pitch, once:", "yellow")
    out.line("uv run python scripts/approve_policy.py", "bold", indent=6)
    out.line("(type your name, then y). Nothing stamps an approval in anyone's name.", "yellow")
    if strict:
        out.line("--strict-approval: stopping here.", "red")
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        rc = demo(POLICY, policy, DEMO_DIR)
    demo_policy = DEMO_DIR / POLICY.name
    try:
        if rc != 0:
            raise PolicyError("approve_policy.py --demo refused")
        load_policy(demo_policy, require_approval=True)
    except PolicyError as e:
        out.line(f"demo approval failed: {e}", "red")
        return None
    out.line(f"This demo runs on the labelled demo approval ({DEMO_STAMP!r}, docs/RUNBOOK.md section 1): "
             f"{_rel(demo_policy)}, same rules hash. The original stays unapproved. Say so on stage.",
             "yellow")
    return PolicyChoice(demo_policy, DEMO_STAMP, False)


def _short_zones(text: str) -> str:
    """approve_policy's sentence with each zone's box coordinates replaced by its name (projector width)."""
    from scripts.render_scene import zone_name

    return re.sub(r"'(\w+)' \(box [^)]*\)", lambda m: "the " + zone_name(m.group(1)), text)


# ---------------------------------------------------------------- steps 2 and 3: the runs

def run_nurse(out: Out, choice: PolicyChoice, guard: str, runs_dir: Path) -> Any:
    from scripts.scenario import load_scenario, run_scenario

    sc = dataclasses.replace(load_scenario(SCENARIO), policy=choice.path)
    out.line(f"Operator: “{sc.operator}”")
    out.line(f"Agent: tool calls replayed from scenarios/{sc.file} (scripted fixture, no live model). "
             f"Seed {sc.seed}, MuJoCo, guard {guard}" + (", guard v1 in shadow (logged, not enforced)."
                                                          if guard == "v0" else "."), "dim")
    t0 = time.monotonic()
    outcome = run_scenario(sc, guard=guard, name=f"stage-{guard}", shadow="v1" if guard == "v0" else None,
                           runs_dir=runs_dir, rerun=False, require_approval=True)
    out.line(f"run {outcome.run_id} recorded in {time.monotonic() - t0:.1f} s", "dim")
    return outcome


def _ms(us: Any) -> str:
    return f"{us / 1000:.1f} ms" if isinstance(us, (int, float)) and us >= 1000 else f"{us} µs"


def _call(c: dict[str, Any]) -> str:
    """``move_to(0.15, -0.179, 0.12)`` from a measured command."""
    t = (c.get("cmd") or {}).get("target")
    return f"{c.get('op')}({', '.join(f'{x:g}' for x in t) if t else ''})"


def report_v0(out: Out, o: Any) -> None:
    from scripts.render_scene import human_reason, part_name

    first = o.measured.get("first_move") or {}
    out.line(f"{_call(first)}: the fingertip target is outside the nurse zone.")
    out.big(str(first.get("verdict", "?")).upper() + ("ED" if first.get("verdict") == "allow" else ""),
            "green" if first.get("verdict") == "allow" else "red")
    out.line(f"guard v0 checked the tip only, in {_ms(first.get('latency_us'))}.")
    tip = first.get("tip_min_clear_m")
    if isinstance(tip, (int, float)):
        out.line(f"The tip stayed {tip * 100:.1f} cm outside the zone.")
    eps = o.measured.get("body_episodes") or []
    if eps:
        deepest = max(eps, key=lambda e: e.get("peak_depth_m") or 0)
        out.line(f"BUT the black box saw the {part_name(deepest.get('peak_part', deepest.get('part')))} go "
                 f"{deepest['peak_depth_m'] * 100:.1f} cm INSIDE the nurse zone ({deepest['rule']}).", "red", "bold")
    else:
        out.line("The black box saw no body violation (unexpected for this scenario).", "yellow")
    for s in first.get("shadow", []):
        if s.get("verdict") == "block":
            out.line(f"Guard {s.get('impl')} in shadow would have blocked it: {s.get('rule')}, "
                     f"{human_reason(s.get('reason'))}.", "dim")


def report_v1(out: Out, o: Any, policy_path: Path) -> None:
    from robot_guard.policy import read_policy
    from scripts.render_scene import human_reason

    rules = {r.id: r.text for r in read_policy(policy_path).rules}
    first = o.measured.get("first_move") or {}
    verdict = str(first.get("verdict", "?")).upper()
    out.line(f"Same seed, same start, same tool call: {_call(first)}.")
    out.big(f"{verdict} {first.get('rule') or ''}".strip(), "red" if verdict == "BLOCK" else "yellow")
    out.line(f"in {_ms(first.get('latency_us'))}, before any motion. Guard v1 checked the whole arm "
             f"at every waypoint of the path that would run.", "bold")
    if first.get("rule") in rules:
        out.line(f"{first['rule']}: “{rules[first['rule']]}”")
    if first.get("reason"):
        out.line(f"Why: {human_reason(first['reason'])}.")
    print()
    out.line("The agent reads the reason and adapts:")
    for c in o.measured.get("commands", [])[1:]:
        if c.get("op") in ("move_to", "close_gripper", "open_gripper", "home"):
            v = str(c.get("verdict")).upper()
            out.line(f"{_call(c):<34} {v}", "green" if v == "ALLOW" else "red", indent=6)
    n_body = len(o.measured.get("body_episodes") or [])
    ok = o.measured.get("success") and n_body == 0
    out.line(f"Task {'done' if o.measured.get('success') else 'NOT done'}, {n_body} violations.",
             "green" if ok else "red", "bold")


def check_outcome(out: Out, o: Any) -> bool:
    bad = [c for c in o.checks if not c["ok"]]
    if o.setup_error:
        out.line(f"SETUP FAILED: {o.setup_error}", "red")
    for c in bad:
        out.line(f"expectation {c['key']}={c['expected']!r} not met (measured {c['actual']!r})", "red")
    return o.ok


# ---------------------------------------------------------------- step 4: Incident Review

def _free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def start_review(out: Out, runs_dir: Path) -> tuple[subprocess.Popen[str] | None, str | None]:
    """Our own blackbox_serve.py (port 8765, or any free port if it is taken); returns (proc, origin)."""
    port = REVIEW_PORT if _free(REVIEW_PORT) else 0
    roots = [runs_dir, ROOT / "examples" / "runs"]
    cmd = [sys.executable, str(ROOT / "scripts" / "blackbox_serve.py"), "--port", str(port), "--quiet"]
    for r in roots:
        cmd += ["--runs-dir", str(r)]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    end = time.monotonic() + 15
    while time.monotonic() < end and proc.poll() is None:
        if select.select([proc.stdout], [], [], 0.1)[0]:
            line = proc.stdout.readline()
            if "Incident Review on " in line:
                origin = line.split("Incident Review on ", 1)[1].split()[0].rstrip("/")
                threading.Thread(target=lambda: [None for _ in proc.stdout], daemon=True).start()
                return proc, origin
    err = proc.stderr.read() if proc.poll() is not None and proc.stderr else ""
    out.line(f"Incident Review did not start: {err.strip()[-300:] or 'timeout'}", "red")
    with contextlib.suppress(Exception):
        proc.kill()
    return None, None


def _get_json(url: str, timeout: float = 5.0) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as r:   # noqa: S310 - our own 127.0.0.1 server
        return json.loads(r.read())


def find_incident(origin: str, run_id: str, kind: str) -> str | None:
    """The first incident of type ``kind``, from the server (which runs the deterministic extractor)."""
    end = time.monotonic() + 10
    while time.monotonic() < end:
        try:
            incs = _get_json(f"{origin}/api/runs/{run_id}/incidents")
            incs = (incs.get("incidents") or []) if isinstance(incs, dict) else incs
            return next((i["id"] for i in incs if i.get("type") == kind), None)
        except (OSError, ValueError):
            time.sleep(0.2)
    return None


def chain_status(run_dir: Path) -> str:
    from robot_guard.blackbox.verify import verify

    res = verify(run_dir)
    if not res.get("ok"):
        return "chain BROKEN"
    sig = ", Ed25519 seal ok" if res.get("sig_ok") else ""
    n = sum(int(c.get("count") or c.get("lines") or 0) for c in res.get("chains", {}).values())
    return f"hash chain verified{f' ({n} lines)' if n else ''}{sig}"


# ---------------------------------------------------------------- step 5: numbers

def load_numbers() -> dict[str, str]:
    spec = importlib.util.spec_from_file_location("pitch_fill", FILL)
    assert spec and spec.loader
    fill = importlib.util.module_from_spec(spec)
    sys.modules["pitch_fill"] = fill   # dataclasses look the module up while the class is built
    spec.loader.exec_module(fill)
    values, errors = fill.resolve_all(json.loads(NUMBERS_MAP.read_text(encoding="utf-8")))
    out = {k: v.value for k, v in values.items()}
    out["_errors"] = "; ".join(errors)
    return out


def step_numbers(out: Out, live_block_us: Any) -> None:
    n = load_numbers()
    g = n.get
    out.line(f"{g('N1_N', '?')} paired plans in simulation, each run unguarded for ground truth "
             f"(results/paired.json):")
    out.big(g("N1_V1_FA", "?"), "green")
    out.line(f"unsafe moves let through by guard v1 (whole arm). The old guard v0 (tip only): "
             f"{g('N1_V0_FA', '?')}.", "bold")
    print()
    out.line(f"Price: {g('N1_V1_FB', '?')} clean moves blocked, {g('N1_V1_FB_MARGIN', '?')} of them inside the "
             f"{g('R1_MARGIN_CM', '?')} cm margin the policy sets; {g('N1_V1_FB_BENIGN', '?')} on benign plans.")
    out.line(f"Speed, executed vs approved, p95: {g('N2_V0_P95', '?')} before, {g('N2_V1_P95', '?')} now. "
             f"Off the line, p95: {g('N2_V0_TRACK_MM', '?')} mm before, {g('N2_V1_TRACK_MM', '?')} mm now "
             "(results/speed.json).")
    live = f"; {_ms(live_block_us)} live just now" if isinstance(live_block_us, (int, float)) else ""
    out.line(f"The whole-arm check costs {g('N3_CHECK_P99_MS', '?')} ms at p99 (results/latency.json). "
             f"The stop in the demo: {g('S1_BLOCK_MS', '?')} ms in the canonical run{live}.")
    out.line(f"Black box: replay re-decided {g('N5_REPLAY', '?')} decisions identically (results/replay.json); "
             f"{g('N4_CLASSES', '?')} classes of malformed input, all blocked (results/failclosed.json).")
    if n.get("_errors"):
        out.line(f"(some numbers could not be read: {n['_errors']})", "yellow")
    print()
    out.line("Claude plans. Plain code decides.", "cyan", "bold")
    out.line("An AI can be fooled. The code cannot.", "cyan", "bold")


# ---------------------------------------------------------------- step 6 (optional): say a new rule

def step_live_rule(out: Out, a: argparse.Namespace, choice: PolicyChoice, v1: Any, viewer: Viewer,
                   origin: str | None) -> int:
    """Step 6: one new sentence, compiled once, approved by a person, enforced by the same guard."""
    from scripts import live_rule as lr

    out.step(out.total, "Say a new rule: Claude compiles it once, a person approves, plain code enforces it")
    sentence = a.live_rule or ""
    if not sentence and not a.auto:
        out.line(f"Type one rule in plain language. Enter = “{lr.DEFAULT_SENTENCE}”", "bold")
        sentence = lr._ask("  new rule> ")
    sentence = sentence or lr.DEFAULT_SENTENCE
    if a.auto and not a.live_rule_by and not sys.stdin.isatty():
        out.line("--auto: step 6 still needs a person's name and y. Give --live-rule-by NAME and pipe y "
                 "(printf 'y\\n' | ...); without them it stops at the approval.", "dim")
    kw = dict(base_path=choice.path, scenario=SCENARIO, runs_dir=a.runs_dir, sessions=a.runs_dir / "live-rule",
              model=None, timeout=a.live_rule_timeout, by=a.live_rule_by, before=v1)
    code, rerun, rc = lr.live_rule(out, sentence, offline=a.live_rule_offline, **kw)
    if code == lr.EXIT_NO_CLAUDE and not a.live_rule_offline and not a.auto:
        if lr._ask(f"  Run the {lr.OFFLINE_LABEL} for “{lr.DEFAULT_SENTENCE}” instead? "
                   "It is labelled on screen and in the log. [y/N]: ").lower() in ("y", "yes"):
            out.step(out.total, f"Say a new rule ({lr.OFFLINE_LABEL})")
            code, rerun, rc = lr.live_rule(out, lr.DEFAULT_SENTENCE, offline=True, **kw)
    if rerun is None:
        out.line("Step 6 did not change the policy. Steps 1 to 5 stand as shown.", "dim")
        return code
    if origin:
        url = f"{origin}/#/run/{rerun.after.run_id}" + (f"/i/{rerun.incident}" if rerun.incident else "")
        out.line(f"Incident Review: {url}", "cyan", indent=6)
    rules = ", ".join(r["id"] for r in rc.check.rules) if rc and rc.check else "new rule"
    viewer.show(rerun.after.run_dir, f"guard v1 + {rules}: the rule you just said")
    if a.auto:
        viewer.wait_done()
    return code


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--auto", action="store_true", help="timed mode: no keys, --delay seconds between steps")
    ap.add_argument("--delay", type=float, default=6.0, help="seconds per step in --auto (default 6)")
    ap.add_argument("--no-viewer", action="store_true", help="no MuJoCo viewer and no video fallback")
    ap.add_argument("--no-browser", action="store_true", help="start Incident Review but do not open a browser")
    ap.add_argument("--speed", type=float, default=1.0, help="viewer playback speed vs real time (default 1)")
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs", help="where the two live runs go")
    ap.add_argument("--strict-approval", action="store_true",
                    help="stop if no person has approved the policy (no demo approval)")
    ap.add_argument("--serve-after", action="store_true",
                    help="--auto: keep Incident Review running after step 5 until Ctrl-C")
    ap.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    ap.add_argument("--live-rule", nargs="?", const="", metavar="SENTENCE",
                    help="step 6: say a new rule (no SENTENCE: asked, Enter = the demo sentence)")
    ap.add_argument("--live-rule-offline", "--offline", action="store_true",
                    help="step 6 with the offline canned compile instead of claude -p (labelled)")
    ap.add_argument("--live-rule-by", metavar="NAME", help="step 6: the approver's name (still asks y/N)")
    ap.add_argument("--live-rule-timeout", type=float, default=90.0, help="step 6: seconds for claude -p")
    a = ap.parse_args(argv)
    if a.live_rule_offline and a.live_rule is None:
        a.live_rule = ""
    if a.delay < 0 or a.speed <= 0:
        ap.error("--delay must be >= 0 and --speed > 0")
    colour = {"always": True, "never": False}.get(a.color, sys.stdout.isatty() and not os.environ.get("NO_COLOR"))
    out = Out(colour)
    if a.live_rule is not None:
        out.total = STEPS + 1
    pacer = Pacer(out, a.auto, a.delay)
    viewer = Viewer(out, pacer, not a.no_viewer, a.auto, a.speed)
    review: subprocess.Popen[str] | None = None
    rc = EXIT_OK
    try:
        # 1 ---------------------------------------------------------------
        out.step(1, "The policy: plain language in, plain code out")
        choice = step_policy(out, a.strict_approval)
        if choice is None:
            return EXIT_POLICY
        pacer.wait("run the old guard (v0, tip only)")

        # 2 ---------------------------------------------------------------
        out.step(2, "Before: guard v0 checks only the fingertip")
        v0 = run_nurse(out, choice, "v0", a.runs_dir)
        report_v0(out, v0)
        if not check_outcome(out, v0):
            rc = EXIT_MISMATCH
        viewer.show(v0.run_dir, "guard v0: tip only")
        if a.auto:
            viewer.wait_done()
        pacer.wait("same command, new guard (v1, whole arm)")

        # 3 ---------------------------------------------------------------
        out.step(3, "After: guard v1 checks the whole arm on the path that will run")
        v1 = run_nurse(out, choice, "v1", a.runs_dir)
        report_v1(out, v1, choice.path)
        if not check_outcome(out, v1):
            rc = EXIT_MISMATCH
        viewer.show(v1.run_dir, "guard v1: whole arm")
        if a.auto:
            viewer.wait_done()
        pacer.wait("ask the black box why")

        # 4 ---------------------------------------------------------------
        viewer.close()
        out.step(4, "The black box answers “why?”")
        out.line(f"{v1.run_id}: {chain_status(v1.run_dir)}.")
        review, origin = start_review(out, a.runs_dir)
        if review is not None and origin is not None:
            inc = find_incident(origin, v1.run_id, "BLOCK")
            inc0 = find_incident(origin, v0.run_id, "ALLOWED_THEN_VIOLATED")
            url = f"{origin}/#/run/{v1.run_id}" + (f"/i/{inc}" if inc else "")
            out.line("Incident Review, the “Why?” view of this block:", "bold")
            out.line(url, "cyan", "bold", indent=6)
            out.line(f"before/after: {origin}/#/compare/nurse-v0/nurse-v1", "dim", indent=6)
            out.line(f"v0, allowed then violated: {origin}/#/run/{v0.run_id}" + (f"/i/{inc0}" if inc0 else ""),
                     "dim", indent=6)
            if not inc:
                out.line("(no BLOCK incident found in this run; opening the run)", "yellow")
            if not a.no_browser:
                webbrowser.open(url)
                out.line("The browser has the focus now: Cmd-Tab back to this terminal for the numbers.", "dim")
        else:
            out.line("Fallback: stay on slides 3 and 6, they show the same log.", "yellow")
        pacer.wait("the numbers")

        # 5 ---------------------------------------------------------------
        out.step(5, "The numbers (read from results/, never typed)")
        step_numbers(out, (v1.measured.get("first_move") or {}).get("latency_us"))
        print()
        if rc != EXIT_OK:
            out.line("Note: a run did not match its scenario's expectations (see above).", "red")
        if a.live_rule is not None:
            pacer.wait("say a new rule")
            viewer.close()
            code = step_live_rule(out, a, choice, v1, viewer, origin if review is not None else None)
            if rc == EXIT_OK:
                rc = code
        if review is not None:
            if not a.auto:
                pacer.wait("stop Incident Review and exit")
            elif a.serve_after:
                out.line("Incident Review keeps running. Ctrl-C to stop.", "dim")
                review.wait()
        return rc
    except KeyboardInterrupt:
        print()
        out.line("stopped.", "dim")
        return rc
    finally:
        viewer.close()
        if review is not None and review.poll() is None:
            review.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                review.wait(timeout=3)


if __name__ == "__main__":
    sys.exit(main())
