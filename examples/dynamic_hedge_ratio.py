"""Pairs trading: Kalman filter for time-varying hedge ratio.

Cointegrated pair y_t ≈ alpha + beta * x_t + e_t.  But alpha and beta
drift over time.  Use a Kalman filter on the state (alpha, beta) to
estimate them online.

State:    z = [alpha, beta]
Trans:    z_t = z_{t-1} + w  (random walk)
Observe:  y_t = [1, x_t] z_t + v
"""
from __future__ import annotations

import numpy as np

from kalman import KalmanFilter

np.random.seed(42)
n = 500

# Simulate a slowly time-varying hedge ratio
true_alpha = np.linspace(0.0, 0.5, n)
true_beta  = np.linspace(0.8, 1.2, n)
x = np.cumsum(np.random.randn(n) * 0.5)
y = true_alpha + true_beta * x + np.random.randn(n) * 0.1

kf = KalmanFilter(
    F=np.eye(2), H=np.zeros((1, 2)),
    Q=np.eye(2) * 1e-4, R=np.eye(1) * 0.01,
    x=np.array([0.0, 1.0]), P=np.eye(2),
)

filtered_alpha = np.zeros(n)
filtered_beta  = np.zeros(n)
for t in range(n):
    kf.H = np.array([[1.0, x[t]]])
    kf.predict()
    kf.update(np.array([y[t]]))
    filtered_alpha[t] = kf.x[0]
    filtered_beta[t]  = kf.x[1]

err_alpha = np.std(filtered_alpha - true_alpha)
err_beta  = np.std(filtered_beta  - true_beta)
print(f"Dynamic hedge ratio recovery over {n} steps:")
print(f"  RMSE on alpha estimate: {err_alpha:.4f}")
print(f"  RMSE on beta  estimate: {err_beta:.4f}")
print(f"  Final filtered alpha:   {filtered_alpha[-1]:.4f}  (true {true_alpha[-1]:.4f})")
print(f"  Final filtered beta:    {filtered_beta[-1]:.4f}   (true {true_beta[-1]:.4f})")
