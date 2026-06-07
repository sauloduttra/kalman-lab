"""Linear Kalman Filter (Kalman 1960).

State-space model:

    x_t  =  F x_{t-1}  +  B u_{t-1}  +  w_{t-1},   w ~ N(0, Q)
    z_t  =  H x_t      +  v_t,                     v ~ N(0, R)

Two recursive steps per time step:

  PREDICT:
      x_pred = F x_prev + B u
      P_pred = F P_prev F^T + Q

  UPDATE (when z_t is observed):
      y     = z_t - H x_pred                      (innovation)
      S     = H P_pred H^T + R                    (innovation cov)
      K     = P_pred H^T S^{-1}                   (Kalman gain)
      x_new = x_pred + K y
      P_new = (I - K H) P_pred                    (or Joseph form for stability)

Algebraic identities the test suite verifies:

  * For F = I, H = I, Q = 0: filter just averages measurements weighted
    by inverse variance (becomes recursive least squares).
  * Gain K is bounded by P/(P + R) in 1D — saturates to 0 if R -> inf
    (we don't trust the measurement) or to 1 if Q -> inf (we don't
    trust the prediction).
  * Symmetric P stays symmetric through updates (round-trip identity).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class KalmanFilter:
    """A linear Kalman filter for a state-space model with matrices
    F, H, Q, R (and optionally control B).  Stores running state."""
    F: np.ndarray             # state transition
    H: np.ndarray             # observation
    Q: np.ndarray             # process noise covariance
    R: np.ndarray             # measurement noise covariance
    x: np.ndarray             # current state estimate
    P: np.ndarray             # current state covariance
    B: np.ndarray | None = None  # control input matrix (optional)

    def predict(self, u: np.ndarray | None = None) -> None:
        """One-step prediction.  Mutates `x` and `P` in place."""
        self.x = self.F @ self.x
        if u is not None and self.B is not None:
            self.x = self.x + self.B @ u
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: np.ndarray) -> np.ndarray:
        """Measurement update with observation `z`.  Returns the
        innovation (z - H x_pred) for residual analysis."""
        y = z - self.H @ self.x                  # innovation
        S = self.H @ self.P @ self.H.T + self.R  # innovation cov
        K = self.P @ self.H.T @ np.linalg.inv(S)  # Kalman gain
        self.x = self.x + K @ y
        # Joseph form for numerical stability
        I = np.eye(self.P.shape[0])
        IKH = I - K @ self.H
        self.P = IKH @ self.P @ IKH.T + K @ self.R @ K.T
        return y

    def step(self, z: np.ndarray,
             u: np.ndarray | None = None) -> np.ndarray:
        """Predict + update in one call.  Returns innovation."""
        self.predict(u)
        return self.update(z)
