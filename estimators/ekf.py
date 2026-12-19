
import numpy as np

from models.quadrotor import quadrotor_dynamics
from estimators.jacobian import numerical_jacobian


class QuadrotorEKF:

    def __init__(self, x0, P0, Q, R, params):
        self.x = np.asarray(x0, dtype=float).copy()
        self.P = np.asarray(P0, dtype=float).copy()

        self.Q = np.asarray(Q, dtype=float)
        self.R = np.asarray(R, dtype=float)

        self.params = params

        # GPS position + gyroscope body rates
        self.H = np.zeros((6, 12))

        self.H[0:3, 0:3] = np.eye(3)
        self.H[3:6, 9:12] = np.eye(3)

    def transition(self, x, u, dt):
        """Discrete nonlinear model using RK4."""

        def f(state):
            return quadrotor_dynamics(
                0.0, state, u, self.params
            )

        k1 = f(x)
        k2 = f(x + dt * k1 / 2)
        k3 = f(x + dt * k2 / 2)
        k4 = f(x + dt * k3)

        return x + dt * (
            k1 + 2*k2 + 2*k3 + k4
        ) / 6

    def predict(self, u, dt):
        """EKF prediction step."""

        # Discrete state-transition Jacobian
        F = numerical_jacobian(
            lambda x: self.transition(x, u, dt),
            self.x
        )

        # State prediction
        self.x = self.transition(self.x, u, dt)

        # Covariance prediction
        self.P = F @ self.P @ F.T + self.Q

        # Numerical symmetry
        self.P = 0.5 * (self.P + self.P.T)

    def update(self, z):
        """EKF measurement correction."""

        z = np.asarray(z, dtype=float)

        # Predicted sensor measurements
        z_pred = self.H @ self.x

        # Innovation
        innovation = z - z_pred

        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R

        # Kalman gain (without explicit matrix inverse)
        K = np.linalg.solve(
            S,
            self.H @ self.P
        ).T

        # Correct state estimate
        self.x = self.x + K @ innovation

        # Normalize Euler angles
        self.x[6:9] = (
            self.x[6:9] + np.pi
        ) % (2 * np.pi) - np.pi

        # Joseph covariance update
        I = np.eye(12)
        A = I - K @ self.H

        self.P = A @ self.P @ A.T + K @ self.R @ K.T

        # Numerical symmetry
        self.P = 0.5 * (self.P + self.P.T)

        return innovation, K
