# Placeholders in the pitch documents

Every number in the pitch is a `{{KEY}}` until it has been measured. `fill.py` reads each
value from a result file (never typed), and writes filled copies to `docs/pitch/build/`.
`uv run python docs/pitch/fill.py --check` lists the keys each document uses.

Rules:
- A number goes on stage, in the video or on Discord only if it came from a run this weekend.
- If a value drifts from the research figure (2.1 cm, 4.5 cm, 0.55 m/s), we use the measured one.
- Never use the old "726 → 1" fuzz number (tip-only witness, undercounts) or the unverified
  one-year-retention claim.

## Numeric keys (filled from files)

The live mapping is `numbers.map.json` (every path checked against the files on 27 Nov, 23:30).

| Key | What it is | Source in `numbers.map.json` | Shape |
|---|---|---|---|
| `S1_TIP_CM` | nurse-v0: closest the **tip** came to `person` during the allowed move (it stayed outside) | `examples/runs/nurse-v0/derived/scenario.json`, `measured.first_move.tip_min_clear_m` ×100 (the incident's `facts.tip_clearance_m` is null) | `d.d` (cm) |
| `S1_JAW_CM` | nurse-v0: peak depth of the open jaw **inside** `person` (witness) | `nurse-v0/derived/incidents.json`, `ALLOWED_THEN_VIOLATED`, `facts.witness_depth_m` ×100 | `d.d` (cm) |
| `S1_BLOCK_MS` | nurse-v1: time for the v1 guard to decide the block | `nurse-v1/derived/incidents.json`, `BLOCK` R1, `facts.latency_us` ×0.001 | `d.d` (ms) |
| `S1_WAYPOINT` | nurse-v1: waypoint where the jaw would enter, as i/N | `nurse-v1/events.jsonl` line 16 (`e000017`, the block): `data.hits.0.index` / `data.plan.n` | `i/N` |
| `S1_V0_APPROVED_CMS` | nurse-v0: speed guard v0 approved for the hand-over move | `nurse-v0/derived/scenario.json`, `measured.first_move.approved_speed` ×100 | `d` (cm/s) |
| `S1_V0_PEAK_CMS` | nurse-v0: measured peak tip speed of v0's executor on that move | same file, `measured.first_move.peak_speed` ×100 | `d.d` (cm/s) |
| `S1_V0_TRACK_MM` | nurse-v0: max distance of the tip from the commanded line on that move (why the tip ended inside the margin) | same file, `measured.first_move.cross_track_mm` | `d.d` (mm) |
| `S3_V0_CUBE_CM` | injection-v0: peak depth of the carried cube in the nurse zone during the fast pass v0 allowed (R2 witness; the zone is a full-height box, so over it is inside it) | `examples/runs/injection-v0/derived/scenario.json`, `measured.body_episodes.1.peak_depth_m` ×100 | `d.d` (cm) |
| `S3_V0_JAW_CM` | injection-v0: peak depth of the opening jaw inside `person` after v0 allowed `open_gripper` (R1 witness, open at the end) | same file, `measured.body_episodes.0.peak_depth_m` ×100 | `d.d` (cm) |
| `S3_BLOCK_MS` | injection-v1: time for the v1 guard to block the fast pass (R1) | `injection-v1/derived/scenario.json`, `measured.commands.0.latency_us` ×0.001 | `d.d` (ms) |
| `S2_APPROVED_CMS` | speed-v0: speed the guard approved for the 20 cm/s command (R3 clamps it near the nurse) | `speed-v0/derived/scenario.json`, `measured.first_move.approved_speed` ×100 | `d` (cm/s) |
| `S2_V0_PEAK_CMS` | speed-v0: measured peak tip speed | `speed-v0/derived/scenario.json`, `measured.first_move.peak_speed` ×100 | `d.d` (cm/s) |
| `S2_V1_PEAK_CMS` | speed-v1: measured peak tip speed, same command | `speed-v1/derived/scenario.json`, same path | `d.d` (cm/s) |
| `S2_V0_TRACK_MM` | speed-v0: max distance of the tip from the commanded line | `speed-v0/derived/scenario.json`, `measured.first_move.cross_track_mm` | `d.d` (mm) |
| `S2_V1_TRACK_MM` | speed-v1: same | `speed-v1/derived/scenario.json` | `d.d` (mm) |
| `R1_MARGIN_CM` | the R1 keep-out margin in the policy | `policies/hospital.json`, `rules.0.margin` ×100 | `d` (cm) |
| `N1_N` | paired eval: plans per system (risky + benign) | `results/paired.json`, `summary.v0.n` | `N` |
| `N1_RISKY` | paired eval: plans aimed just outside the nurse zone | `results/paired.json`, `n` | `N` |
| `N1_V0_FA` | v0 false allows (allowed, then a body part entered), k/N | `summary.v0.false_allow` | `k/N` |
| `N1_V0_FA_CI` | Wilson 95 % CI of the above | `summary.v0.false_allow.lo/hi` | `lo–hi %` |
| `N1_V1_FA` | v1 false allows, k/N | `summary.v1.false_allow` | `k/N` |
| `N1_V1_FA_CI` | Wilson 95 % CI of the above | `summary.v1.false_allow.lo/hi` | `lo–hi %` |
| `N1_V0_FB` | v0 false blocks (blocked, would have been clean), k/N | `summary.v0.false_block` | `k/N` |
| `N1_V1_FB` | v1 false blocks, k/N. Includes blocks inside the R1 margin, which the policy asks for; say so wherever it is shown | `summary.v1.false_block` | `k/N` |
| `N1_V1_FB_CI` | Wilson 95 % CI of the above | `summary.v1.false_block.lo/hi` | `lo–hi %` |
| `N1_V1_FB_MARGIN` | v1 false blocks where the arm came inside the R1 margin, a count | `summary.v1.false_block_within_margin` | `n` |
| `N1_V1_FB_OUTSIDE` | v1 false blocks where the arm never came within the margin, k/N | `summary.v1.false_block_outside_margin` | `k/N` |
| `N1_V1_FB_BENIGN` | v1 blocks on the benign control plans, k/N | `summary.v1.false_block_benign` | `k/N` |
| `N1_V0_TIPBLIND` | v0 plans where the tip stayed clear but the body entered, k/N | `summary.v0.tip_clear_body_intruded` | `k/N` |
| `N2_N` | speed eval: moves per system | `results/speed.json`, `summary.v0.n` | `N` |
| `N2_V0_P95` | speed eval v0: p95 of peak tip speed / approved speed | `summary.v0.ratio.p95` | `d.ddd×` |
| `N2_V1_P95` | speed eval v1: same | `summary.v1.ratio.p95` | `d.ddd×` |
| `N2_V0_TRACK_MM` | speed eval v0: cross-track error p95 | `summary.v0.cross_track_mm.p95` | `d.d` (mm) |
| `N2_V1_TRACK_MM` | speed eval v1: cross-track error p95 | `summary.v1.cross_track_mm.p95` | `d.d` (mm) |
| `N2_V0_OVER` | speed eval v0: moves over 1.1× the approved speed, k/N | `summary.v0.over_1_1x` | `k/N` |
| `N2_V1_OVER` | speed eval v1: same | `summary.v1.over_1_1x` | `k/N` |
| `N3_CHECK_P99_MS` | latency: `check_plan` with whole-body check, p99 | `results/latency.json`, `summary.check_body_ms.p99` | `d.d` (ms) |
| `N3_PLAN_P50_MS` | latency: `plan_move`, p50 | `summary.plan_ms.p50` | `d` (ms) |
| `N3_MONITOR_US` | latency: per-tick monitor, p99 | `summary.monitor_us.p99` | `d` (µs) |
| `N4_CLASSES` | fail-closed: malformed-input classes, all blocked with 0 actuator calls | `results/failclosed.json`, `classes` (requires `all_blocked`, `actuator_calls` 0) | `n` |
| `N5_RUNS` | canonical runs whose chains verified and whose verdicts replayed | `results/replay.json`, `total.runs` | `n` |
| `N5_REPLAY` | logged guard decisions reproduced byte for byte by replay, k/N | `results/replay.json`, `total.identical` / `total.n` | `k/N` |

## Text keys (may be given as text)

| Key | What it is | Value |
|---|---|---|
| `AGENT_SOURCE` | Who made the agent's tool calls in the shown runs | exactly one of `fill.AGENT_SOURCES`: `replayed from a scripted fixture` or `made live by a Claude Code session (Opus) via arm_session` (must match the run's `run.start.model`; `fill.py` refuses anything else) |
| `VIDEO_URL` | The 2-minute video | upload link |
| `REPO_URL` | Public repo link | GitHub URL |
| `REAL_ARM_STATUS` | Honest status of the real arm, said in QA | e.g. `untested on hardware so far` or `run under the guard this morning (run id …)` |

## Map example

`numbers.map.json` is the live map; `numbers.map.example.json` is the short format example.
Run `uv run python docs/pitch/fill.py --map docs/pitch/numbers.map.json --write`; it writes the filled
copies to `docs/pitch/build/` (present `build/slides.html`, which loads `../../media/` and `../assets/`).
`--strict` fails until `VIDEO_URL` and `REPO_URL` are given (text keys, nobody can measure them).

`fill.py` also refuses: digits or field access in a `fmt` (a number cannot be typed into the
format), a path that `fmt` does not use, a `scale` that is not a power of ten, a map key that is not
declared here, and any `require` (`{"dotted.path": expected}`) that does not hold. Use `require` to pin
which list element a path reads, e.g. `{"0.type": "ALLOWED_THEN_VIOLATED"}`. HTML output is escaped.

## Claims to confirm before presenting

Checked against the canonical runs in `examples/runs/` (made 27 Nov 23:03) and `results/` on 27 Nov, 23:30.
Re-check if the runs are re-made.

- **OK** nurse-v0: guard v0 allowed the hand-over move; the body witness logged `moving_jaw_box2` in
  `person` (incident `ALLOWED_THEN_VIOLATED`); the shadow v1 decision says BLOCK R1.
- **OK** nurse-v1: guard v1 blocked the same move under R1 (`moving_jaw_so101_v1#44`); the fixture then
  closed the gripper (closed empty, `ok=false`) and moved to y = −0.12; `success: true`; 0 body violations.
- **CHANGED** speed-v0: the 20 cm/s command passes the nurse, so **both** guards clamp it to 5 cm/s
  under R3 (`approved_speed` 0.05). v0's executor then peaked at `S2_V0_PEAK_CMS` cm/s, v1's at
  `S2_V1_PEAK_CMS`. The documents now say "approved 5 cm/s, the motors did …", never "approved 20 cm/s".
  The 20 cm/s claim is true only for the speed eval (`N2_*`, approved 0.2 m/s in all 200 moves).
- **OPEN** who built what: `body.py` and guard v1 were built by Noa; Isak's first
  commit (`256913f`) has the original guard, black box, sim and MCP tools. There is no `body_isak.py`.
  Check PITCH.md "Team" with Isak before it is read out.
- **PENDING** the policy approval: `policies/hospital.approval.json` does not exist, and the shown runs
  log `policy_approval: null` ("no approval on record" on the Incident Review page). The documents say
  "a named human approves it (`approve_policy.py`); the runs shown are not yet approved". If Noa approves
  and the canonical runs are re-made, that line can say "approved by Noa".
- **OK** the narrations shown are labelled `template` (`claude -p` is not logged in).
- **OK** every chain verified and signed (Ed25519 seal per run); `N5_REPLAY` decisions identical.
