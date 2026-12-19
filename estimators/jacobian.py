
import numpy as np


def numerical_jacobian(f, x, epsilon=1e-6):
    """
    Compute the Jacobian of f(x) numerically.

    Parameters
    ----------
    f : callable
        Function mapping R^n to R^m.
    x : ndarray
        Evaluation point, shape (n,).
    epsilon : float
        Finite-difference step.

    Returns
    -------
    J : ndarray
        Jacobian matrix, shape (m, n).
    """
    x = np.asarray(x, dtype=float)

    n = x.size
    m = np.asarray(f(x)).size

    J = np.zeros((m, n))

    for j in range(n):
        dx = np.zeros(n)
        dx[j] = epsilon

        f_plus = np.asarray(f(x + dx))
        f_minus = np.asarray(f(x - dx))

        J[:, j] = (f_plus - f_minus) / (2 * epsilon)

    return J
