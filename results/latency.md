# Latency: guard per command, monitor per tick

- Command: `uv run python scripts/eval_latency.py --n 1000 --seed 3`
- Seed 3; 1000 commands timed (0 could not be planned), one warm-up excluded.
- Verdicts of the whole-body check: allow 526, block R1 361, block SYS-REACH 13, modify R3 100. SYS-* blocks (early exits, not real checks): tip-only 13, whole body 13.
- Machine: macOS-26.2-arm64-arm-64bit-Mach-O, Python 3.13.5, MuJoCo 4.0.1. Git `a342a526cdff` (dirty).
- The guard runs once per command on the whole planned path, before motion. Only the monitor runs per tick (a tick is 50 ms).

| Stage | unit | p50 | p99 | max |
|---|---|---|---|---|
| validate (guard v1 input check) | µs | 7.1 | 14.5 | 23.3 |
| plan_move (5 mm waypoints, IK) | ms | 47.32 | 110.32 | 124.06 |
| check_plan, tip only | ms | 0.544 | 0.720 | 1.102 |
| check_plan, tip + whole body | ms | 1.728 | 2.943 | 4.144 |
| guard v0 check (old, tip only) | ms | 0.149 | 0.314 | 0.334 |
| monitor, per 20 Hz tick | µs | 64.2 | 82.5 | 104.5 |
| waypoints per plan |  | 33 | 64 | 70 |

Elapsed 62.3 s.
