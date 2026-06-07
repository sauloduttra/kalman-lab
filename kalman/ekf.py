"""Extended Kalman Filter (EKF).

For nonlinear models:

    x_t = f(x_{t-1}, u_{t-1}) + w_{t-1}
    z_t = h(x_t)              + v_t

The EKF linearises f and h at each step via their Jacobians:

    F_t = df/dx at x_{t-1}
    H_t = dh/dx at x_pred

then runs the standard Kalman update with these linearized matrices.

Tests verify: when f is linear (f(x) = F*x) the EKF reduces to KF
exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class ExtendedKalmanFilter:
    """EKF where `f`, `h` are user-supplied nonlinear callables and
    `F_jac`, `H_jac` return the Jacobians at the current point."""
    f:     Callable[[np.ndarray, np.ndarray | None], np.ndarray]
    h:     Callable[[np.ndarray], np.ndarray]
    F_jac: Callable[[np.ndarray, np.ndarray | None], np.ndarray]
    H_jac: Callable[[np.ndarray], np.ndarray]
    Q:     np.ndarray
    R:     np.ndarray
    x:     np.ndarray
    P:     np.ndarray

    def predict(self, u: np.ndarray | None = None) -> None:
        F = self.F_jac(self.x, u)
        self.x = self.f(self.x, u)
        self.P = F @ self.P @ F.T + self.Q

    def update(self, z: np.ndarray) -> np.ndarray:
        H = self.H_jac(self.x)
        y = z - self.h(self.x)
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(self.P.shape[0])
        IKH = I - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ self.R @ K.T
        return y

    def step(self, z: np.ndarray,
             u: np.ndarray | None = None) -> np.ndarray:
        self.predict(u)
        return self.update(z)
