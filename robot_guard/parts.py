"""Human names for arm parts.

The MuJoCo model names collision geoms (``moving_jaw_box2``) or leaves them unnamed
(``moving_jaw_so101_v1#44``, the body name plus the geom id). Several geoms make up one
physical part, so logs keep the geom label and people read the part name.
"""

from __future__ import annotations

# Geom label prefix -> part name; the first match wins (longer prefixes first).
PART_NAMES: tuple[tuple[str, str], ...] = (
    ("moving_jaw", "moving jaw"),
    ("fixed_jaw", "fixed jaw"),
    ("gripper", "gripper"),
    ("camera", "wrist camera"),
    ("wrist", "wrist"),
    ("lower_arm", "forearm"),
    ("upper_arm", "upper arm"),
    ("shoulder", "shoulder"),
    ("base", "base"),
    ("cube", "carried cube"),
)


def part_name(label: object) -> str:
    """``moving_jaw_box2`` and ``moving_jaw_so101_v1#44`` -> ``moving jaw``; unknown labels unchanged."""
    text = str(label)
    for prefix, name in PART_NAMES:
        if text.startswith(prefix):
            return name
    return text
