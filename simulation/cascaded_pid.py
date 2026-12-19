
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from controllers.attitude_controller import AttitudePID
from controllers.position_controller import PositionPD
from models.quadrotor import quadrotor_dynamics

params = {
    "m": 1.0,
    "g": 9.81,
    "J": np.diag([0.01, 0.01, 0.02])
}

pos_controller = PositionPD(
    Kp=[1.0, 1.0, 1.0],
    Kd=[2.0, 2.0, 2.0]
)

att_controller = AttitudePID(
    Kp=[0.16, 0.16, 0.32],
    Ki=[0.0, 0.0, 0.0],
    Kd=[0.072, 0.072, 0.144]
)

reference = np.zeros(3)

position_ref = np.array([0.0, 0.0, 10.0])
velocity_ref = np.zeros(3)

x0 = np.zeros(15)
x0[2] = 10.0 
x0[6] = np.deg2rad(5)


def closed_loop(t, state):
    x = state[0:12]
    integral_error = state[12:15]

    angles = x[6:9]
    rates = x[9:12]

    attitude_ref, thrust = pos_controller.compute(
        x, position_ref, velocity_ref, params
    )

    error = attitude_ref - angles
    
    torque = att_controller.compute(
        angles, rates, integral_error, attitude_ref
    )

    u = np.concatenate(([thrust], torque))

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

N = len(sol.t)

attitude_ref = np.zeros((N, 3))
thrust_history = np.zeros(N)

for i in range(N):
    x = sol.y[:12, i]

    attitude_ref[i], thrust_history[i] = pos_controller.compute(
        x, position_ref, velocity_ref, params
    )

phi_ref = attitude_ref[:, 0]
theta_ref = attitude_ref[:, 1]
psi_ref = attitude_ref[:, 2]

fig, axes= plt.subplots(3, 2, figsize=(9, 9))

# Resulting position

axes[0, 0].plot(sol.t, sol.y[0])
axes[0, 0].set_ylabel("X position [m]")
axes[0, 0].grid(True)

axes[1, 0].plot(sol.t, sol.y[1])
axes[1, 0].set_ylabel("Y position [m]")
axes[1, 0].grid(True)

axes[2, 0].plot(sol.t, sol.y[2])
axes[2, 0].axhline(10, color="black", linestyle="--")
axes[2, 0].set_ylabel("Altitude [m]")
axes[2, 0].set_xlabel("Time [s]")
axes[2, 0].grid(True)

# Resulting Attitude 

axes[0, 1].plot(sol.t, np.rad2deg(sol.y[6]), label='Actual Roll')
axes[0, 1].plot(sol.t, np.rad2deg(phi_ref), '--', label='Reference Roll')
axes[0, 1].set_ylabel("Roll [deg]")
axes[0, 1].grid(True)

axes[1, 1].plot(sol.t, np.rad2deg(sol.y[7]), label='Actual Pitch')
axes[1, 1].plot(sol.t, np.rad2deg(theta_ref), '--', label='Reference Pitch')
axes[1, 1].set_ylabel("pitch [deg]")
axes[1, 1].grid(True)

axes[2, 1].plot(sol.t, np.rad2deg(sol.y[8]), label='Actual Yaw')
axes[2, 1].plot(sol.t, np.rad2deg(psi_ref), '--', label='Reference Yaw')
axes[2, 1].set_ylabel("yaw [deg]")
axes[2, 1].set_xlabel("Time [s]")
axes[2, 1].grid(True)

for ax in axes[:, 1]:
    ax.legend()

fig.suptitle("Quadrotor position control with attitude stabilization - Hover Recovery")
fig.tight_layout()

results = ROOT / "results"
results.mkdir(exist_ok=True)

fig.savefig(results / "Hover_recovery.png", dpi=160)
plt.show()