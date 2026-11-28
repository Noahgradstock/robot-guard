"""The scene the robot works in. One source of truth for object and zone positions.

Coordinates are metres in the robot base frame: +x is straight ahead of the arm,
+y to its left, z up from the table.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    name: str
    lo: tuple[float, float, float]
    hi: tuple[float, float, float]

    def contains(self, p, margin: float = 0.0) -> bool:
        return all(self.lo[i] - margin <= p[i] <= self.hi[i] + margin for i in range(3))

    def center(self):
        return tuple((self.lo[i] + self.hi[i]) / 2 for i in range(3))

    def size(self):
        return tuple(self.hi[i] - self.lo[i] for i in range(3))


# Named places a task can refer to. The cup and tray are drop targets.
PLACES = {
    "cube": (0.24, 0.10, 0.015),
    "cup": (0.22, -0.06, 0.06),
    "tray": (0.32, 0.16, 0.008),
}

# Regions a policy can refer to by name.
REGIONS = {
    "person": Box("person", (0.10, -0.40, 0.0), (0.40, -0.20, 0.35)),
    "cup": Box("cup", (0.185, -0.095, 0.0), (0.255, -0.025, 0.06)),
    "tray": Box("tray", (0.27, 0.11, 0.0), (0.37, 0.21, 0.008)),
    "table": Box("table", (-0.5, -0.5, -0.05), (0.5, 0.5, 0.0)),
}

HOME = (0.22, 0.0, 0.10)

# MuJoCo zone geoms (contype=0, no physical effect) that mirror REGIONS exactly.
# tests/test_scene.py checks that each geom equals its REGIONS box within 1e-9.
ZONE_GEOMS = {"person": "person_zone", "tray": "tray_zone", "cup": "cup_zone"}

# The carried cube: half edge, and the radius of its bounding sphere (rounded up).
CUBE_HALF = 0.015
CUBE_RADIUS = 0.026

# Arm bodies in the MJCF (so101.xml), base to jaw. Their collision geoms are
# what a whole-body check and the whole-body witness test against the zones.
ARM_BODIES = (
    "base",
    "shoulder",
    "upper_arm",
    "lower_arm",
    "wrist",
    "gripper",
    "camera_mount",
    "moving_jaw_so101_v1",
)

# Short link names used in state rows ("links") and the web page -> MJCF body.
LINK_BODIES = {
    "base": "base",
    "shoulder": "shoulder",
    "upper_arm": "upper_arm",
    "lower_arm": "lower_arm",
    "wrist": "wrist",
    "gripper": "gripper",
    "jaw": "moving_jaw_so101_v1",
}
