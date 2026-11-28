# The nurse reaches in: monitor on vs off

- Command: `uv run python scripts/reach_in.py eval --n 200 --seed 5`
- Seed 5; 200 reaches. Each: the arm carries the cube from above it to above the cup (0.1 m/s, a path the guard approved before motion); after a random delay (0-1.5 s) the nurse's keep-out zone slides 10-16 cm toward the arm over 0.2-0.5 s. The same reach runs with the per-tick monitor on and off; everything else is identical.
- Ground truth: the whole-body physics witness (an arm part or the carried cube inside the raw zone, where the zone is at that tick). Simulation only; on a real cell the zone would come from a person tracker, with its own latency.

| | monitor off | monitor on |
|---|---|---|
| Reaches where the arm or cube entered her zone | 137/200 [61.8, 74.5] % | 22/200 [7.4, 16.1] % |
| ... the arm was moving into her (tip faster than 0.5 cm/s at first contact) | 137/200 [61.8, 74.5] % | **0/200** [0.0, 1.9] % |
| ... she reached into an arm that was already standing still | 0 | 22 |
| Of the 137 unsafe without the monitor: stopped / still entered | - | 137 / 22 |
| Stop after she started to reach, p50 / max | - | 200 / 400 ms |
| Closest the arm or cube came to her zone, of those 137, p50 / min | - | 3.0 / -3.3 cm |
| Moves stopped by the monitor, of all | - | 200/200 |

Elapsed 50.5 s. Per-reach rows are in the JSON file.
