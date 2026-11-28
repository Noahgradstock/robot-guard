# For the pitch video: "The guard is one line of math"

Approved by Noa, 28 Nov 14:00. Please put it in the video.

- **Clip:** `docs/media/math/guard_math.mp4`. 1920×1080, white background, 14 s (the last 2 s are a still). No audio.
- **Still:** `docs/media/math/guard_math.png`, the final frame.
- **Where:** right after "the arm is not a point" (the jaw-in-the-zone shot), before the 600-move numbers. If you need it shorter, start at 1.5 s or cut the end still.
- **Voice line, about 8 s:** "Before anything moves, plain code walks the whole path, five millimetres at a time, and measures every part of the arm to her. One thousand six hundred and eighty distances, two and a half milliseconds. The fingertip says fine. The jaw says no."

All numbers come from the logged run `examples/runs/nurse-v1`. The plan was rebuilt from the logged guard input, with the same plan sha256 `8775f2263cb2` as the logged decision.

| Number | Value |
|---|---|
| Waypoints | 56 |
| Arm collision parts | 30 |
| Exact distances to the nurse zone (56 × 30) | 1,680 |
| Fingertip, closest | +2.1 cm, which is ≥ the 2 cm margin, so allow |
| Whole arm, closest (moving jaw, last waypoint) | −4.3 cm, which is < 2 cm, so BLOCK |
| Logged decision time | 2.6 ms |

Rebuild: `uv run --with matplotlib python scripts/math_clip.py`
