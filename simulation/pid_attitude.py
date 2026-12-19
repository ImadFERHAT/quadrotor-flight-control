
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.quadrotor import quadrotor_dynamics
from controllers.attitude_controller import AttitudePID


params = {
    "m": 1.0,
    "g": 9.81,
    "J": np.diag([0.01, 0.01, 0.02])
}

controller = AttitudePID(
    Kp=[0.16, 0.16, 0.32],
    Ki=[0.0, 0.0, 0.0],
    Kd=[0.072, 0.072, 0.144]
)

reference = np.zeros(3)

# 12 physical states + 3 integral states
x0 = np.zeros(15)
x0[2] = 10.0
x0[6] = np.deg2rad(5)

T_hover = params["m"] * params["g"]


def closed_loop(t, state):
    x = state[:12]
    integral_error = state[12:15]

    angles = x[6:9]
    rates = x[9:12]

    error = reference - angles

    torque = controller.compute(
        angles, rates, integral_error, reference
    )

    u = np.concatenate(([T_hover], torque))

    x_dot = quadrotor_dynamics(t, x, u, params)
    integral_dot = error

    return np.concatenate((x_dot, integral_dot))


t_eval = np.linspace(0, 10, 1001)

sol = solve_ivp(
    closed_loop,
    (0, 10),
    x0,
    t_eval=t_eval,
    rtol=1e-8,
    atol=1e-10
)

if not sol.success:
    raise RuntimeError(sol.message)

fig, axes = plt.subplots(3, 1, figsize=(9, 9))

axes[0].plot(sol.t, np.rad2deg(sol.y[6]))
axes[0].set_ylabel("Roll [deg]")
axes[0].grid(True)

axes[1].plot(sol.t, sol.y[1])
axes[1].set_ylabel("Y position [m]")
axes[1].grid(True)

axes[2].plot(sol.t, sol.y[2])
axes[2].axhline(10, color="black", linestyle="--")
axes[2].set_ylabel("Altitude [m]")
axes[2].set_xlabel("Time [s]")
axes[2].grid(True)

fig.suptitle("Quadrotor Attitude Stabilization with PD")
fig.tight_layout()

results = ROOT / "results"
results.mkdir(exist_ok=True)

fig.savefig(results / "pid_attitude.png", dpi=160)
plt.show()