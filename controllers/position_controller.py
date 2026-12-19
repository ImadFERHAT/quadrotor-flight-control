
import numpy as np


class PositionPD:
    def __init__(self, Kp, Kd, max_tilt_deg=15.0):
        self.Kp = np.asarray(Kp, dtype=float)
        self.Kd = np.asarray(Kd, dtype=float)
        self.max_tilt = np.deg2rad(max_tilt_deg)

    def compute(self, x, position_ref, velocity_ref, params):
        """
        Outer-loop position controller.

        x: 12-state quadrotor vector
        position_ref: [X_ref, Y_ref, Z_ref]
        velocity_ref: [vx_ref, vy_ref, vz_ref]

        Returns:
            attitude_ref: [phi_ref, theta_ref, psi_ref]
            thrust: total thrust command [N]
        """
        position = x[0:3]
        velocity = x[3:6]

        phi, theta, psi = x[6:9]

        # Position and velocity errors
        e_pos = position_ref - position
        e_vel = velocity_ref - velocity

        # Desired acceleration
        a_cmd = self.Kp * e_pos + self.Kd * e_vel

        m = params["m"]
        g = params["g"]

        # Horizontal acceleration -> desired attitude
        phi_ref = -a_cmd[1] / g
        theta_ref = a_cmd[0] / g
        psi_ref = 0.0

        # Limit desired tilt angles
        phi_ref = np.clip(
            phi_ref, -self.max_tilt, self.max_tilt
        )

        theta_ref = np.clip(
            theta_ref, -self.max_tilt, self.max_tilt
        )

        # Altitude control with tilt compensation
        denominator = np.cos(phi) * np.cos(theta)

        if denominator <= 0.1:
            raise ValueError(
                "Drone attitude is outside the valid hover region"
            )

        thrust = m * (g + a_cmd[2]) / denominator

        # Prevent negative thrust
        thrust = max(0.0, thrust)

        attitude_ref = np.array([
            phi_ref, theta_ref, psi_ref
        ])

        return attitude_ref, thrust