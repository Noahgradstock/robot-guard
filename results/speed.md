# Speed: approved vs executed

- Command: `uv run python scripts/eval_speed.py --n 200 --seed 2`
- Seed 2; 200 moves commanded at 0.2 m/s, both systems from the same start state; 0 failed setup.
- Policy `93550d3d9f3e`, git `a342a526cdff` (dirty), MuJoCo 4.0.1. Simulation only; tip position sampled every 20 Hz control tick.
- Ratio = peak tip speed / the speed the guard approved. Cross-track = largest distance of the tip from the commanded straight line.

| | v0 (before) | v1 (after) |
|---|---|---|
| Moves measured (blocked) | 200 (0) | 198 (2) |
| Approved speeds (m/s: count) | 0.2: 200 | 0.2: 198 |
| Peak / limit, p50 / p95 / max | 1.546 / 2.847 / 4.421 | 0.952 / 1.001 / 1.011 |
| Peak tip speed m/s, p50 / p95 / max | 0.309 / 0.569 / 0.884 | 0.190 / 0.200 / 0.202 |
| Cross-track mm, p50 / p95 / max | 10.5 / 34.5 / 59.6 | 0.2 / 0.4 / 0.9 |
| **Over the approved limit** | 200/200 = 100.0 % [98.1, 100.0] | 64/198 = 32.3 % [26.2, 39.1] |
| Over 1.1x the approved limit | 200/200 = 100.0 % [98.1, 100.0] | 0/198 = 0.0 % [0.0, 1.9] |
| Monitor e-stops | 0 | 0 |

Elapsed 20.9 s. Per-move rows are in the JSON file.
