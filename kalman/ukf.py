"""Unscented Kalman Filter (Julier-Uhlmann 1997).

Instead of linearizing the nonlinear functions f and h (as the EKF
does), the UKF propagates 2n+1 carefully-chosen "sigma points"
through the nonlinear maps and reconstructs Gaussian sufficient
statistics from the transformed points.

Sigma points (symmetric scheme):

    chi_0   = x
    chi_i   = x + sqrt((n + lambda) P)_i,         i = 1..n
    chi_n+i = x - sqrt((n + lambda) P)_i,         i = 1..n

with weights

    W_m_0   = lambda / (n + lambda)
    W_c_0   = lambda / (n + lambda) + (1 - alpha^2 + beta)
    W_m_i   = W_c_i = 1 / (2(n + lambda))         (for i > 0)

where lambda = alpha^2 (n + kappa) - n.

Typical hyperparameters:  alpha=1e-3, beta=2, kappa=0.

Tests verify: UKF tracks a constant-velocity model perfectly when
f and h are linear (compared to KF reference).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


def _sigma_points(x: np.ndarray, P: np.ndarray, lam: float
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (2n+1, n) sigma-point matrix + weight vectors W_m, W_c."""
    n = x.shape[0]
    # Cholesky of (n + lambda) * P
    try:
        L = np.linalg.cholesky((n + lam) * P)
    except np.linalg.LinAlgError:
        # Add small jitter if P is singular
        L = np.linalg.cholesky((n + lam) * (P + 1e-9 * np.eye(n)))
    pts = np.zeros((2 * n + 1, n))
    pts[0] = x
    for i in range(n):
        pts[i + 1]     = x + L[:, i]
        pts[i + 1 + n] = x - L[:, i]
    W_m = np.full(2 * n + 1, 1.0 / (2 * (n + lam)))
    W_c = np.full(2 * n + 1, 1.0 / (2 * (n + lam)))
    W_m[0] = lam / (n + lam)
    W_c[0] = lam / (n + lam)            # caller may add (1 - alpha^2 + beta)
    return pts, W_m, W_c


@dataclass
class UnscentedKalmanFilter:
    f:     Callable[[np.ndarray, np.ndarray | None], np.ndarray]
    h:     Callable[[np.ndarray], np.ndarray]
    Q:     np.ndarray
    R:     np.ndarray
    x:     np.ndarray
    P:     np.ndarray
    alpha: float = 1e-3
    beta:  float = 2.0
    kappa: float = 0.0

    def _params(self) -> float:
        n = self.x.shape[0]
        return self.alpha ** 2 * (n + self.kappa) - n        # lambda

    def predict(self, u: np.ndarray | None = None) -> None:
        n = self.x.shape[0]
        lam = self._params()
        pts, W_m, W_c = _sigma_points(self.x, self.P, lam)
        # Beta correction for W_c[0]
        W_c = W_c.copy()
        W_c[0] += (1 - self.alpha ** 2 + self.beta)
        # Propagate
        trans = np.array([self.f(pts[i], u) for i in range(pts.shape[0])])
        x_pred = (W_m[:, None] * trans).sum(axis=0)
        diffs = trans - x_pred
        P_pred = (W_c[:, None, None] * diffs[:, :, None] * diffs[:, None, :]).sum(axis=0) + self.Q
        self.x = x_pred
        self.P = P_pred

    def update(self, z: np.ndarray) -> np.ndarray:
        n = self.x.shape[0]
        lam = self._params()
        pts, W_m, W_c = _sigma_points(self.x, self.P, lam)
        W_c = W_c.copy()
        W_c[0] += (1 - self.alpha ** 2 + self.beta)

        obs = np.array([self.h(pts[i]) for i in range(pts.shape[0])])
        z_pred = (W_m[:, None] * obs).sum(axis=0)
        diff_z = obs - z_pred
        S = (W_c[:, None, None] * diff_z[:, :, None] * diff_z[:, None, :]).sum(axis=0) + self.R

        diff_x = pts - self.x
        Cxz = (W_c[:, None, None] * diff_x[:, :, None] * diff_z[:, None, :]).sum(axis=0)
        K = Cxz @ np.linalg.inv(S)

        y = z - z_pred
        self.x = self.x + K @ y
        self.P = self.P - K @ S @ K.T
        return y

    def step(self, z: np.ndarray,
             u: np.ndarray | None = None) -> np.ndarray:
        self.predict(u)
        return self.update(z)
