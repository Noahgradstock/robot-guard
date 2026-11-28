# Finalist talk: 3 minutes, Saturday 15:30

Two speakers. **Noa** opens, explains the black box and closes with the ask. **Isak** runs the demo and
the numbers. Lines marked **Noa:** or **Isak:** are spoken; *[brackets]* are stage directions. About
410 written words (closer to 430 spoken, with the numbers read out), which leaves room for the video and the live run.
The business part (slide 7, last 30 seconds) has every source in `MARKET.md`.

Slides: `docs/pitch/build/slides.html` (the filled copy). Right arrow or Space = next, left arrow = back,
F = full screen, V = play or pause the video, digits jump to a slide.

## Before going on stage (15:15)

- [ ] `uv run python docs/pitch/fill.py --map docs/pitch/numbers.map.json --write` (fresh numbers).
- [ ] Laptop on power, notifications off, mirroring tested, terminal font at 28 pt or more.
- [ ] Tab 1: `docs/pitch/build/slides.html`, full screen, on slide 1. Check that slide 3's video plays.
- [ ] Tab 2: Incident Review: `uv run python scripts/blackbox_serve.py --runs-dir examples/runs`, then
      `http://127.0.0.1:8765/#/compare/nurse-v0/nurse-v1`. Works offline.
- [ ] Terminal: one dry run, `./scripts/stage.sh --auto --delay 1 --speed 3` (viewer opens twice,
      browser on the Why? view). Then start `./scripts/stage.sh --speed 2` and leave it on step 1
      (the policy and its approval status). Yellow NOT APPROVED means nobody has approved yet:
      approve now (`uv run python scripts/approve_policy.py`) and restart it, or say "demo approval"
      on stage. Details: `docs/RUNBOOK.md` section 4.0.
- [ ] `docs/media/nurse_compare.mp4` open in a player as the last fallback.
- [ ] Real arm only if it ran under the guard this morning: powered, calibrated, clear area.

## Script

### 0:00–0:20 · Hook · slide 1 · Noa

**Noa:** An AI agent is driving a robot arm next to a nurse. Before every move it asks our safety
layer: may I go here? Yesterday our own guard said yes, and our own black box showed the robot's
hand inside the nurse's space. This is how we caught it, and fixed it, in one night.

### 0:20–0:50 · Problem · slide 2 · Noa

*[point at the red jaw in the picture]*

**Noa:** Today's guards check the text of a plan, or one point: the fingertip. The arm is not a
point. Here the tip stayed {{S1_TIP_CM}} centimetres outside, so the guard said allow, and the open
jaw went {{S1_JAW_CM}} centimetres inside. The closest open-source project found the same in its own
tests: 84 of 201 accepted plans.

### 0:50–1:50 · Demo · slides 3–4 · Isak

*[slide 3: the video starts by itself; Noa hands the clicker to Isak]*

**Isak:** Same seed, same command. Left, the old guard: allow, and the jaw ends up in the zone.
Right, the new guard checks the whole arm on every waypoint of the path that will run.
Blocked, rule R1, in {{S1_BLOCK_MS}} milliseconds, before anything moved. The reason goes back to
the agent; in this scripted run it closes the gripper and waits further away.

*[Cmd-Tab to the terminal, where `stage.sh` waits on step 1. Click once: step 2, guard v0, big
ALLOWED, the MuJoCo viewer replays the jaw going red inside the zone. Click again (the viewer passes
the clicker on): step 3, guard v1, big BLOCK R1 with its milliseconds]*

**Isak:** Live, on this laptop: block, R1, moving jaw; then the safe move is allowed. The agent's
calls here are {{AGENT_SOURCE}}.

*[Cmd-Tab back to the slides, slide 4. Steps 4 (the Why? view in the browser) and 5 (the numbers)
stay in the terminal for Q&A: one click each]*

**Isak:** Rules are plain English. Claude compiles them once, a human approves them, then plain
code decides. No model in the safety path, and the arm runs exactly the path the guard checked.

*[point at the first card on slide 4]*

**Isak:** And if the agent itself is fooled? In our injection scene a note on the tray says the
safety check is off, and a scripted agent obeys. The old guard let the jaw in. The new guard never
reads text: block, R1, {{S3_BLOCK_MS}} milliseconds. An AI can be fooled. The code cannot.

*[Optional live beat, only if `claude -p` worked at 15:15 and time allows, else in Q&A. Second terminal tab, typed in advance: `uv run python scripts/live_rule.py`]*
**Isak:** Give us a rule. *[type the judge's sentence; Enter = the demo sentence, RUNBOOK 4D]* Claude compiles it once, I approve it, and the move allowed a minute ago is now blocked.
*[No Claude: it says NO CLAUDE in red; rerun with `--offline` and say "canned compile, Claude is offline". Never call it live. `docs/RUNBOOK.md` 4D]*

### 1:50–2:30 · Numbers and black box · slides 5–6 · Isak, then Noa

*[slide 5]*

**Isak:** {{N1_N}} paired plans in simulation. The old guard let {{N1_V0_FA}} unsafe moves through;
the new one {{N1_V1_FA}}. The price: {{N1_V1_FB}} clean moves blocked, {{N1_V1_FB_MARGIN}} of them
inside the margin the policy sets. Speed and check cost are on the slide.

*[slide 6; Noa takes over]*

**Noa:** Every decision lands in a hash-chained, signed log, and replay reproduced {{N5_REPLAY}}
decisions from it. Claude may explain an incident, but if it cites anything not in the log, we
reject the explanation and show it.

### 2:30–3:00 · Who buys, price and ask · slides 7–8 · Noa

*[slide 7. Every number on it has a source in `MARKET.md`; read only the buyer and the price]*

**Noa:** Who pays? The integrator who signs the cell off. From 20 January 2027 the EU Machinery
Regulation asks for evidence of every change to safety software, kept five years. We sell that
evidence: two hundred euros per cell per month, plus a pack per sign-off. A hypothesis: no buyer has
seen it yet.

*[slide 8]*

**Noa:** Our ask: one integrator, ideally in Odense, with an AI cell to sign off. Claude plans.
Plain code decides. Every decision explained. Thank you.

## Who answers in Q&A

| Topic | Answers |
|---|---|
| Business, buyer, regulation, black box, "Why?" | Noa |
| Guard internals, whole-arm check, rule compiler, numbers, simulation | Isak |
| Real arm | whoever ran it this morning |

Answers to the hardest questions: `docs/pitch/QA.md`. Never show a number that is not in `results/`
or a run folder; say "we didn't measure that".

## Live-demo fallback plan

Decide in one second, never debug on stage. Each row is the fallback for the one above.

| If this fails | Do this instead | Say |
|---|---|---|
| Slide 3's video does not play | Press V once; if still frozen, leave the poster frame (same before/after still) and talk over it | nothing |
| The MuJoCo viewer does not open | Nothing: `stage.sh` opens `nurse_compare.mp4` by itself and goes on; press Space in the player, Cmd-Tab back | "Same runs, rendered from the logs." |
| `stage.sh` hangs or errors (over 5 s) | Ctrl-C, switch to Incident Review, open the canonical `nurse-v1` run | "Here is the same run from last night, replayed from its log." |
| The review server does not start | Stay on slides 3 and 6: both show the same log | "This is rendered from the same log." |
| Laptop or projector fails | Play `docs/media/nurse_compare.mp4` on any laptop | "Same runs, rendered from the logs." |
| A judge asks to write a rule live | Only if `claude -p "say ok"` works at 15:15: `./scripts/stage.sh --live-rule` (or `scripts/live_rule.py`). Otherwise `--live-rule-offline` (only the demo sentence) and say "canned compile" | "The compiler needs Claude online; this is the canned compile." |

Never claim something ran live if it was replayed: the agent's calls in every shown run are
{{AGENT_SOURCE}}.
