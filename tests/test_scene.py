"""The MuJoCo zone geoms must mirror scene.REGIONS exactly (guard and witness agree)."""

import mujoco
import numpy as np
import pytest

from robot_guard.scene import ARM_BODIES, LINK_BODIES, REGIONS, ZONE_GEOMS
from robot_guard.sim import SCENE


@pytest.fixture(scope="module")
def model_data():
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    return m, d


@pytest.mark.parametrize("region", sorted(ZONE_GEOMS))
def test_zone_geom_equals_region_box(model_data, region):
    m, d = model_data
    g = m.geom(ZONE_GEOMS[region])
    assert g.type[0] == mujoco.mjtGeom.mjGEOM_BOX
    assert g.contype[0] == 0 and g.conaffinity[0] == 0, "zones must not collide"
    np.testing.assert_allclose(d.geom_xmat[g.id].reshape(3, 3), np.eye(3), atol=1e-12)
    box = REGIONS[region]
    np.testing.assert_allclose(d.geom_xpos[g.id], box.center(), rtol=0, atol=1e-9)
    np.testing.assert_allclose(2 * m.geom_size[g.id], box.size(), rtol=0, atol=1e-9)


def test_arm_bodies_exist(model_data):
    m, _ = model_data
    for name in ARM_BODIES + tuple(LINK_BODIES.values()):
        assert m.body(name).id >= 0


def test_offscreen_is_full_hd(model_data):
    m, _ = model_data
    assert (m.vis.global_.offwidth, m.vis.global_.offheight) == (1920, 1080)
