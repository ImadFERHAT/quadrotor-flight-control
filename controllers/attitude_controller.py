
import numpy as np


class AttitudePID:
    def __init__(self, Kp, Ki, Kd):
        self.Kp = np.asarray(Kp, dtype=float)
        self.Ki = np.asarray(Ki, dtype=float)
        self.Kd = np.asarray(Kd, dtype=float)

    def compute(self, angles, rates, integral_error, reference):
        """
        angles: [phi, theta, psi]
        rates: [p, q, r]
        integral_error: integral of attitude error
        reference: desired Euler angles

        Returns:
            torque command [tau_phi, tau_theta, tau_psi]
        """
        error = reference - angles

        torque = (
            self.Kp * error
            + self.Ki * integral_error
            - self.Kd * rates
        )

        return torque