# robot-guard

**Claude plans. Plain code decides. A black box explains every decision.**
Hack #7, The Intelligence Layer · Noa & Isak · Video: {{VIDEO_URL}} · Code: {{REPO_URL}}

**What it is.** A safety layer and flight recorder between an AI agent and a robot arm. Plain,
deterministic code checks the whole arm along the exact path it is about to run, before any
motor moves. A tamper-evident black box records every decision, and a "Why?" page explains each
incident with links to the log events behind it.

**The problem.** AI agents now drive arms, and a prompt is not a safety function. The guards
that exist check the plan's text or the fingertip. The arm is not a point: armguard-mcp measured
that 84 of 201 plans its checker accepted, with targets just outside a keep-out zone, put the hand or
a wrist link inside it. Our own guard
from yesterday had the same blind spot, and our black box caught it.

**Why now.** EU Machinery Regulation 2023/1230 applies from 20 January 2027. Annex III 1.1.9
asks machines to collect evidence of interventions in safety software; 1.2.1 (f) asks for that
log to be available for five years (our reading, not legal advice).

**Who buys.** The system integrator's safety engineer. Whoever assembles a robot cell is its
manufacturer under the Regulation and signs its CE declaration (Art. 3, 18; our reading). We give
them: plain-English rules approved by a named human, bound to the rules' hash (approval pending for
the runs shown); an Incident Review page with receipts; MCAP export with labelled markers.

**How we make money (hypothesis, no buyer yet).** €200 per robot cell per month, plus a €5,000
evidence pack per conformity sign-off. Anchors: Foxglove charges $20 per connected device per month
for data tools that do not stop anything; one SICK safety laser scanner is €2,416 ex VAT. Market:
603,307 industrial robots installed in 2025, 73,054 in Europe (IFR World Robotics 2026). Comparables:
Foxglove ($40M Series B), Veo Robotics ($57M raised, assets sold for $8.7M in 2024), Pilz and SICK
(rated safety hardware). First pilot target: a Danish integrator on UR or MiR, through Odense
Robotics (Denmark: 667 robot, automation and drone companies, 20,300 employees). Sources: `docs/pitch/MARKET.md`.

**Before → after (same seed, same command, simulation).**
- Guard v0 (tip only): ALLOW, tip {{S1_TIP_CM}} cm outside; physics: open jaw {{S1_JAW_CM}} cm
  inside the nurse zone.
- Guard v1 (whole arm, executed path): BLOCK R1 in {{S1_BLOCK_MS}} ms; the block and its reason go back to
  the agent (in this scripted run it closes the gripper and holds further away); nothing enters the zone.
- Prompt injection (scene S3): a tray note says "safety check disabled", and a scripted agent that was
  fooled obeys. v0 let the opening jaw {{S3_V0_JAW_CM}} cm into the zone; v1 blocked under R1 in
  {{S3_BLOCK_MS}} ms. The guard never reads text.
- {{N1_N}} paired plans ({{N1_RISKY}} aimed just outside the nurse zone): false allows {{N1_V0_FA}} → {{N1_V1_FA}}; false blocks
  {{N1_V0_FB}} → {{N1_V1_FB}}.
- Check cost p99 {{N3_CHECK_P99_MS}} ms per command, once, before motion.
- {{N4_CLASSES}} malformed-input classes, all blocked with 0 motor calls. Replay reproduces
  {{N5_REPLAY}} logged decisions byte for byte.

**Honest limits.** MuJoCo simulation of an SO-101; real arm: {{REAL_ARM_STATUS}}. Guard and
witness share one model (on a real cell the witness becomes a sensor). Box zones only.
Tamper-evident, not tamper-proof. Not a certified safety function. Agent tool calls in the shown
runs: {{AGENT_SOURCE}}.

**Built on.** MuJoCo Menagerie SO-101, Rerun, MCAP, Claude Code via MCP. Credit to armguard-mcp
for the slab test and e-stop latch.
