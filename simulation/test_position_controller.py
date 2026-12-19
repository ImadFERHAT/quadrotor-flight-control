
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from controllers.position_controller import PositionPD


params = {
    "m": 1.0,
    "g": 9.81,
    "J": np.diag([0.01, 0.01, 0.02])
}

controller = PositionPD(
    Kp=[1.0, 1.0, 1.0],
    Kd=[2.0, 2.0, 2.0]
)

position_ref = np.array([0.0, 0.0, 10.0])
velocity_ref = np.zeros(3)


def test_case(name, position, velocity=None):
    x = np.zeros(12)
    x[0:3] = position

    if velocity is not None:
        x[3:6] = velocity

    attitude_ref, thrust = controller.compute(
        x, position_ref, velocity_ref, params
    )

    print(f"\n{name}")
    print("Attitude reference [deg]:",
          np.rad2deg(attitude_ref))
    print("Thrust [N]:", thrust)

    return attitude_ref, thrust


# Test 1: At the desired hover position
att, thrust = test_case(
    "Hover equilibrium",
    np.array([0.0, 0.0, 10.0])
)

assert np.allclose(att, 0.0)
assert np.isclose(thrust, 9.81)


# Test 2: Drone displaced in +X
att, _ = test_case(
    "Positive X displacement",
    np.array([1.0, 0.0, 10.0])
)

assert att[1] < 0


# Test 3: Drone displaced in +Y
att, _ = test_case(
    "Positive Y displacement",
    np.array([0.0, 1.0, 10.0])
)

assert att[0] > 0


# Test 4: Drone below desired altitude
_, thrust = test_case(
    "Below altitude reference",
    np.array([0.0, 0.0, 9.0])
)

assert thrust > 9.81

print("\nAll position controller tests passed!")