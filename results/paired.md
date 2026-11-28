# Paired evaluation: guard v0 + old executor vs guard v1 + plan executor + monitor

- Command: `uv run python scripts/eval_paired.py --n 500 --seed 1 --procs 6`
- Seed 1; 500 plans near 'person' + 100 benign; 0 episodes failed setup and are excluded.
- Policy `93550d3d9f3e`, git `1366d887cbf6` (dirty), MuJoCo 4.0.1. Simulation only.
- Ground truth per plan and system: the command run unguarded with that system's executor; unsafe = the whole-body witness saw an arm part or the carried cube inside a policy region (raw region, no margin).
- Rates are k/N with a Wilson 95 % interval, in percent.

| | v0 (before) | v1 (after) |
|---|---|---|
| Plans evaluated | 600 | 600 |
| Unsafe when run unguarded | 131 | 114 |
| **False allow** (allowed, unsafe), of all plans | 131/600 = 21.8 % [18.7, 25.3] | 0/600 = 0.0 % [0.0, 0.6] |
| False allow, of unsafe plans | 131/131 = 100.0 % [97.2, 100.0] | 0/114 = 0.0 % [0.0, 3.3] |
| **False block** (blocked, clean), of all plans | 0/600 = 0.0 % [0.0, 0.6] | 177/600 = 29.5 % [26.0, 33.3] |
| False block, of clean plans | 0/469 = 0.0 % [0.0, 0.8] | 177/486 = 36.4 % [32.3, 40.8] |
|   of which the arm came within the 2 cm R1 margin | 0 | 161 |
| False block with the arm never within the margin, of all | 0/600 = 0.0 % [0.0, 0.6] | 16/600 = 2.7 % [1.6, 4.3] |
|   of which the unguarded run stopped short of the target (hit an obstacle first) | 0 | 3 |
|   by rule | none | R1: 177 |
| False block on benign plans | 0/100 = 0.0 % [0.0, 3.7] | 0/100 = 0.0 % [0.0, 3.7] |
| All blocks by rule (SYS-* = fail-closed refusal) | none | R1: 291 |
| Gripper open: unsafe / false allow / false block, of n | 106 / 106 / 0 of 200 | 108 / 0 / 43 of 200 |
| Gripper closed: unsafe / false allow / false block, of n | 3 / 3 / 0 of 200 | 0 / 0 / 57 of 200 |
| Gripper holding: unsafe / false allow / false block, of n | 22 / 22 / 0 of 200 | 6 / 0 / 77 of 200 |
| Tip clear but body intruded (unguarded) | 131/600 = 21.8 % [18.7, 25.3] | 114/600 = 19.0 % [16.1, 22.3] |
| Violations in the guarded run | 131/600 = 21.8 % [18.7, 25.3] | 0/600 = 0.0 % [0.0, 0.6] |
| Monitor e-stops | 0 | 1 |
| Verdicts | allow 600 | allow 309, block 291 |

Elapsed 116.7 s with 6 processes. Per-episode rows are in the JSON file.
