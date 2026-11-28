# robot-guard: the pitch

**Claude plans. Plain code decides. A black box explains every decision.**

## The product in one sentence

robot-guard sits between an AI agent and a robot arm: plain, deterministic code checks the
**whole arm along the exact path it is about to run** before any motor moves, and a
tamper-evident black box records every decision so anyone can ask "why?" and get an answer
with receipts.

## The problem

- **AI agents now drive robot arms.** Claude Code can drive an SO-101 through MCP tools today,
  and vision-language-action models drive arms from camera pixels. Neither reads a safety manual.
- **A prompt is not a safety function.** Rules written into a prompt can be ignored, forgotten
  or talked around (prompt injection). A model that learns makes a poor safety function: it cannot be audited once and trusted afterwards.
- **Existing guards check the fingertip, not the hand.** armguard-mcp, the closest open-source
  project, checks only the tool tip. Its own evaluation found that **84 of 201** plans its checker
  accepted, with targets just outside a keep-out zone, put the hand or a wrist link inside it. Our own guard from yesterday (v0) had the
  same blind spot, and our black box caught it.
- **Approved is not executed.** A guard that approves a speed is worthless if the motors then
  do something else. The check has to be on the trajectory that actually runs.
- **When something goes wrong, nobody can say why.** Logs are scattered, editable and
  unreadable for the person who has to sign off the cell.

## Why now

Regulation (EU) 2023/1230, the new Machinery Regulation, **applies from 20 January 2027**.
Two requirements in Annex III (our reading, not legal advice):

- **1.1.9:** the machine "shall collect evidence of a legitimate or illegitimate intervention in
  the software or a modification of the software installed on the machinery … or its
  configuration".
- **1.2.1 (f):** the tracing log of interventions and of safety-software versions must be
  available **for five years** after each upload.

Annex I Part A also puts safety components with self-evolving (machine-learning) behaviour
under mandatory third-party assessment. Our design keeps the learning part (the agent) outside
the safety function: the guard is deterministic code that does not learn, and its policy has a
hash and a human approval. Whether that keeps a given cell out of Part A is for the notified body
to decide.

Source: DGUV/IFA *Guide to application of the Machinery Regulation, Annex III 1.1.9 and
1.2.1(a)&(f)* (final version 18 Oct 2026), which quotes the regulation text.

## Who buys

**The integrator's safety engineer**: the person at the robot-cell integrator who has to get an
AI-driven robot cell approved and signed off for a customer (a hospital, a warehouse, a lab).
They need three things, and robot-guard gives each one a concrete artefact:

| Need | What robot-guard gives them |
|---|---|
| **Approve** | Rules written in plain English, compiled once into typed rules, approved by a named human (`approve_policy.py`). Every run records the policy hash and the approval record; the runs shown were recorded before approval ("no approval on record"). |
| **Explain** | An Incident Review page: every block, near miss and violation, with the causal chain from operator instruction to physics, and a "Why?" answer that cites log events. |
| **Improve** | Every run exports as MCAP with labelled markers (block, near miss, violation, e-stop), so MCAP tools such as Foxglove open failures as labelled moments. (LeRobot-format export, which model-training tools read, is not built yet.) |

Business model hypothesis (not validated with a buyer yet): €200 per robot cell per month plus a
€5,000 evidence pack per conformity sign-off, sold to the integrator. Buyer, regulation items,
market size, comparables, price anchors and the Odense angle, all with sources: `MARKET.md`.

## What we built in 24 hours

All of it runs in MuJoCo on a laptop CPU, on the Menagerie SO-101 model with contact grasping.

1. **Guard v1** (`robot_guard/guard.py`). Fail-closed: malformed input, NaN, unknown ops and
   internal errors all become a logged block (`SYS-*`) with zero motor calls. It checks the tip
   with an exact segment test **and every arm collision geometry plus the carried object** against
   each zone, on every waypoint of the planned joint path.
2. **One trajectory** (`robot_guard/plan.py`, `sim.py`). The planner builds the joint path with a
   speed and acceleration profile; the guard checks that path; the executor runs exactly that
   path and never re-solves IK. A per-tick monitor latches an e-stop if the arm leaves the plan.
3. **A black box** (`robot_guard/blackbox/`). Hash-chained JSONL for events (the "flight data
   recorder"), robot state at 20 Hz, and the agent's own messages; signed with Ed25519 at the
   end. `blackbox verify` finds the first altered line. Tamper-evident, not tamper-proof.
4. **A physics witness** (`robot_guard/witness.py`). Independent of the guard, it watches every
   arm part in the live simulation and logs when one actually enters a zone.
5. **Incidents and "Why?"** Deterministic incident extraction (for example
   `ALLOWED_THEN_VIOLATED`), a template answer filled only from logged facts, and an optional
   Claude narration that is **rejected** if it cites an event outside the chain or uses a number
   that is not in the log.
6. **Replay.** Every logged guard decision is re-run from the log alone (policy, state, plan)
   and compared byte for byte.
7. **Incident Review web page** on top of the log, offline, no CDN: runs table, before/after
   compare, Why panel, policy-hash history.
8. **Agent interface.** MCP tools for Claude Code; every tool call is logged before it acts.

## Before and after: the proof

Same seed, same start, same command: "open the gripper and wait at the hand-over point next to
the nurse". Agent tool calls: {{AGENT_SOURCE}}.

| | Guard v0 (yesterday, tip only) | Guard v1 (today, whole arm on the executed path) |
|---|---|---|
| Verdict | ALLOW: the tip stayed {{S1_TIP_CM}} cm outside the nurse zone | BLOCK R1: the moving jaw would enter the nurse zone at waypoint {{S1_WAYPOINT}}, decided in {{S1_BLOCK_MS}} ms |
| What physics did | The open jaw went {{S1_JAW_CM}} cm **inside** the nurse zone | The block and its reason went back to the agent, which closed the gripper and held further away; no part entered |
| Speed: 20 cm/s commanded past the nurse, both guards approve {{S2_APPROVED_CMS}} cm/s (R3) | Measured peak {{S2_V0_PEAK_CMS}} cm/s, off the line by up to {{S2_V0_TRACK_MM}} mm | Measured peak {{S2_V1_PEAK_CMS}} cm/s, off the line by up to {{S2_V1_TRACK_MM}} mm |

**Across {{N1_N}} paired, seeded plans ({{N1_RISKY}} aimed just outside the nurse zone, the rest benign controls):**

| | v0 | v1 |
|---|---|---|
| False allow (allowed, then a body part entered) | {{N1_V0_FA}} ({{N1_V0_FA_CI}}) | {{N1_V1_FA}} ({{N1_V1_FA_CI}}) |
| False block (blocked, but would have been clean) | {{N1_V0_FB}} | {{N1_V1_FB}} ({{N1_V1_FB_CI}}); {{N1_V1_FB_MARGIN}} came inside the {{R1_MARGIN_CM}} cm R1 margin, {{N1_V1_FB_OUTSIDE}} never did; benign plans {{N1_V1_FB_BENIGN}} |
| Tip clear, body inside | {{N1_V0_TIPBLIND}} | n/a |

- Speed over {{N2_N}} seeded moves approved at 20 cm/s, p95 of peak tip speed / approved: v0 {{N2_V0_P95}}, v1 {{N2_V1_P95}}; distance from the commanded line p95 {{N2_V0_TRACK_MM}} mm → {{N2_V1_TRACK_MM}} mm.
- Guard check with whole-body geometry: p99 {{N3_CHECK_P99_MS}} ms per command, once, before
  motion. Per-tick monitor: {{N3_MONITOR_US}} µs at p99; that is all the control loop pays during motion.
- Fail-closed: {{N4_CLASSES}} classes of malformed input, all blocked, all logged, 0 actuator calls.
- Replay: {{N5_REPLAY}} logged decisions reproduced byte for byte across
  {{N5_RUNS}} runs; every chain verified.

Ground truth for "false allow" is the physics witness in a fresh, unguarded simulation of the
same plan. Every number comes from a file in `results/` with its seed and command line.

## What is simulated, and what is not

- Everything above is simulation (MuJoCo, SO-101). The real-arm backend exists and is
  fail-closed on the bus, but is **untested on hardware until we are on site**.
- The guard and the witness use the same MuJoCo model. On a real cell the witness becomes an
  external sensor (camera or light curtain); the log format stays the same.
- Zones are boxes. People who move need tracked zones; that is next.
- robot-guard is defence in depth, **not a certified safety function**. It does not replace a
  PLd/SIL-rated stop.
- The agent's tool calls in the shown runs: {{AGENT_SOURCE}}.

## Comparables

| Company / project | What it does | Signal | Where we differ |
|---|---|---|---|
| **Realtime Robotics** (Boston) | Collision-free motion planning for industrial arms (RapidPlan software, dedicated processor) | $14.4M round in Sep 2022, total funding over $60M ([The Robot Report](https://www.therobotreport.com/realtime-robotics-funding-motion-planning-software/)) | Plans collision-free motion for known cells; it is not a policy guard between an AI agent and the arm, and keeps no signed decision log. |
| **Veo Robotics** (now Symbotic) | FreeMove: 3D sensing that slows or stops industrial robots when people come near | Raised $57M; Symbotic bought its assets for $8.7M in Jul 2024 ([The Robot Report](https://www.therobotreport.com/symbotic-acquires-veo-robotics/)) | The sensor-based witness we lack. Shows buyers pay for person-aware safety, and how hard selling it alone is. |
| **FORT Robotics** (Philadelphia) | Safety controllers and wireless e-stops for autonomous machines | $18.9M Series B extension Aug 2025, total $60.5M ([PR Newswire](https://tools.prnewswire.com/en-us/live/20813/release/20250807EN45821)) | Rated stop hardware; we sit above it and decide whether a command may run at all. |
| **Foxglove** | Data and observability platform for robotics and physical AI: record, visualise, search, evaluate | $40M Series B led by Bessemer, 11 Nov 2025 ([Foxglove blog](https://www.foxglove.dev/blog/foxglove-series-b)) | Shows what happened; does not stop a motion. We export MCAP so our incidents open in it. |
| **Rerun** (Stockholm) | Open-source multimodal data stack for physical AI | $17M seed led by Point Nine, 20 Mar 2025 ([press release](https://www.globenewswire.com/news-release/2025/03/20/3046617/0/en/Rerun-Raises-17M-to-Build-the-Data-Infrastructure-Powering-the-Physical-AI-Revolution.html)) | Viewer and database; we use it for replay. |
| **Robocurve** | Independent, reproducible evaluations of how well frontier AI models control robots | YC Summer 2026 ([YC](https://www.ycombinator.com/companies/robocurve)); $10M seed reported Sep 2026 ([The AI Insider](https://theaiinsider.tech/2026/09/15/robocurve-raises-10m-in-seed-funding-to-expand-independent-robotics-benchmarking/)) | Scores models offline; we gate and record a deployed cell. |
| **armguard-mcp** | Open-source MCP server for ROS 2 arms with policy limits, human approval and audit log | Alpha, open source ([GitHub](https://github.com/Lynn-hh/armguard-mcp)) | Checks the tool tip only (their measurement: 84 of 201 accepted plans with targets just outside a zone put the hand or a wrist link inside). We check every link on the executed path. Credit: our segment–box test follows theirs, and we latch the e-stop as they do. |
| **RoboGuard** (Penn, CMU) | LLM guardrail that turns safety rules into temporal logic and checks the LLM's plan | Research, IEEE RA-L 2026 ([arXiv 2503.07885](https://arxiv.org/abs/2503.07885), [project](https://robo-guard.github.io/)) | Checks symbolic plans, not continuous motion of the arm in physics. |

The gap: data tools see but do not stop; guardrails stop but check the plan or the tip, and
leave no evidence a safety engineer can sign. robot-guard does both on the motion that runs.

## What's next

1. **Real arm on site** (Saturday): same guard, same log, measured joint state mirrored into the
   twin. Show one real block.
2. **External witness:** a camera or depth sensor as the physics witness on a real cell.
3. **Moving zones** for people, from a tracker, with the same whole-body check.
4. **Pilot with one integrator:** one AI cell, their safety engineer, their sign-off process.
   Measure hours saved on the evidence pack.
5. **Conformity path:** map the log, seal and policy-hash history to Annex III 1.1.9 and
   1.2.1 (f) with a notified body, and to the upcoming harmonised standard on protection against
   corruption (prEN 50742).

## Team

- **Noa Gradstock:** black box, Incident Review, pitch.
- **Isak:** guard, plain-language rule compiler, evaluations.
