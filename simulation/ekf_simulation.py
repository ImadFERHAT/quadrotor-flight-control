
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from estimators.ekf import QuadrotorEKF


# --------------------------------------------------
# 1. Parameters
# --------------------------------------------------

params = {
    "m": 1.0,
    "g": 9.81,
    "J": np.diag([0.01, 0.01, 0.02])
}

dt = 0.01
T_final = 10.0

time = np.arange(0, T_final + dt / 2, dt)
N = len(time)

rng = np.random.default_rng(42)


# --------------------------------------------------
# 2. Initial states
# --------------------------------------------------

x_true = np.zeros(12)
x_true[2] = 10.0

# Initial roll perturbation
x_true[6] = np.deg2rad(5.0)

# Deliberately imperfect initial estimate
x_est = np.zeros(12)
x_est[0:3] = [0.5, -0.5, 9.5]
x_est[6] = np.deg2rad(3.0)


# --------------------------------------------------
# 3. Noise covariance matrices
# --------------------------------------------------

gps_std = 0.3             # meters
gyro_std = np.deg2rad(0.5)  # rad/s

R = np.diag(
    [gps_std**2] * 3 +
    [gyro_std**2] * 3
)

# Discrete process covariance per prediction step
Q = np.diag(
    [1e-7] * 3 +    # Position
    [1e-5] * 3 +    # Velocity
    [1e-7] * 3 +    # Euler angles
    [1e-5] * 3      # Angular rates
)

P0 = np.diag(
    [1.0] * 3 +
    [1.0] * 3 +
    [np.deg2rad(10)**2] * 3 +
    [np.deg2rad(5)**2] * 3
)

ekf = QuadrotorEKF(
    x0=x_est,
    P0=P0,
    Q=Q,
    R=R,
    params=params
)


# --------------------------------------------------
# 4. Storage
# --------------------------------------------------

true_history = np.zeros((N, 12))
estimated_history = np.zeros((N, 12))
measurement_history = np.zeros((N, 6))

true_history[0] = x_true
estimated_history[0] = ekf.x


# --------------------------------------------------
# 5. Simulation loop
# --------------------------------------------------

for k in range(1, N):

    t = time[k - 1]

    # Hover thrust + small oscillating roll torque
    u = np.array([
        params["m"] * params["g"],
        0.001 * np.sin(2 * np.pi * 0.5 * t),
        0.0,
        0.0
    ])

    # Propagate true nonlinear dynamics
    x_true = ekf.transition(x_true, u, dt)

    # GPS + gyroscope measurements
    z_true = ekf.H @ x_true

    noise = rng.multivariate_normal(
        np.zeros(6), R
    )

    z = z_true + noise

    # EKF prediction
    ekf.predict(u, dt)

    # EKF correction
    ekf.update(z)

    true_history[k] = x_true
    estimated_history[k] = ekf.x
    measurement_history[k] = z


# --------------------------------------------------
# 6. Plots
# --------------------------------------------------

fig, axes = plt.subplots(3, 1, figsize=(10, 9))

labels = ["X", "Y", "Z"]

for i in range(3):
    axes[i].plot(
        time, true_history[:, i],
        label="True"
    )

    axes[i].plot(
        time, estimated_history[:, i],
        "--", label="EKF"
    )

    axes[i].scatter(
        time[1::10],
        measurement_history[1::10, i],
        s=5, alpha=0.25,
        label="GPS"
    )

    axes[i].set_ylabel(f"{labels[i]} [m]")
    axes[i].grid(True)
    axes[i].legend()

axes[-1].set_xlabel("Time [s]")

plt.tight_layout()

results_dir = ROOT / "results"
results_dir.mkdir(exist_ok=True)

plt.savefig(
    results_dir / "ekf_position.png",
    dpi=150
)

plt.show()


# --------------------------------------------------
# 7. Position RMSE
# --------------------------------------------------

position_error = (
    estimated_history[:, 0:3] -
    true_history[:, 0:3]
)

rmse = np.sqrt(
    np.mean(position_error**2, axis=0)
)

print("Position RMSE [m]:", rmse)
