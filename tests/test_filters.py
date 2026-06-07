"""Identity-based tests for KF, EKF, UKF."""
from __future__ import annotations

import math

import numpy as np

from kalman import ExtendedKalmanFilter, KalmanFilter, UnscentedKalmanFilter


# ----- Linear Kalman Filter --------------------------------------------

def test_kf_predict_only_propagates_state_via_F():
    """x_pred = F x with no control."""
    F = np.array([[1.0, 1.0], [0.0, 1.0]])         # constant-velocity
    H = np.array([[1.0, 0.0]])
    kf = KalmanFilter(F=F, H=H, Q=np.eye(2) * 0.01, R=np.eye(1) * 0.1,
                      x=np.array([10.0, 2.0]), P=np.eye(2))
    kf.predict()
    np.testing.assert_allclose(kf.x, np.array([12.0, 2.0]))


def test_kf_p_stays_symmetric_after_update():
    """Joseph form preserves symmetry of P exactly."""
    np.random.seed(0)
    F = np.eye(2); H = np.eye(2)
    kf = KalmanFilter(F=F, H=H, Q=np.eye(2) * 0.01, R=np.eye(2) * 0.1,
                      x=np.zeros(2), P=np.eye(2))
    for _ in range(20):
        kf.predict()
        kf.update(np.random.randn(2))
    np.testing.assert_allclose(kf.P, kf.P.T, atol=1e-10)


def test_kf_recursive_least_squares_identity():
    """With F=I, H=I, Q=0: filter just averages measurements (RLS).
    After n updates of constant 5.0 with R=I and P0=10*I, x should
    converge to 5.0."""
    F = np.eye(1); H = np.eye(1)
    kf = KalmanFilter(F=F, H=H, Q=np.zeros((1, 1)), R=np.eye(1),
                      x=np.array([0.0]), P=np.eye(1) * 10)
    for _ in range(1000):
        kf.predict()
        kf.update(np.array([5.0]))
    # After ~1000 updates with R=1, posterior variance ~ R/N ~ 0.001
    # so state should be within a few standard errors of 5.0
    assert abs(kf.x[0] - 5.0) < 1e-2


def test_kf_gain_saturates_low_when_R_huge():
    """K -> 0 when R -> infinity (we ignore measurements)."""
    F = np.eye(1); H = np.eye(1)
    kf = KalmanFilter(F=F, H=H, Q=np.eye(1) * 0.001, R=np.eye(1) * 1e10,
                      x=np.array([0.0]), P=np.eye(1) * 1)
    kf.predict()
    pre_x = kf.x.copy()
    kf.update(np.array([100.0]))  # massive measurement
    # State barely moved
    assert abs(kf.x[0] - pre_x[0]) < 0.01


def test_kf_gain_saturates_high_when_Q_huge():
    """When Q -> inf, we have NO faith in our prediction, so the
    measurement dominates entirely."""
    F = np.eye(1); H = np.eye(1)
    kf = KalmanFilter(F=F, H=H, Q=np.eye(1) * 1e10, R=np.eye(1) * 0.1,
                      x=np.array([0.0]), P=np.eye(1) * 0.1)
    kf.predict()
    kf.update(np.array([42.0]))
    assert abs(kf.x[0] - 42.0) < 0.1


def test_kf_step_equals_predict_then_update():
    """step() is just predict() then update() composed."""
    F = np.array([[1.0, 1.0], [0.0, 1.0]]); H = np.array([[1.0, 0.0]])
    common = dict(F=F, H=H, Q=np.eye(2) * 0.01, R=np.eye(1) * 0.1,
                  x=np.array([0.0, 0.0]), P=np.eye(2))
    a = KalmanFilter(**common)
    b = KalmanFilter(**common)
    z = np.array([3.5])

    a.step(z)
    b.predict(); b.update(z)
    np.testing.assert_allclose(a.x, b.x, atol=1e-12)
    np.testing.assert_allclose(a.P, b.P, atol=1e-12)


# ----- EKF reduces to KF when f, h are linear --------------------------

def test_ekf_reduces_to_kf_when_linear():
    """If f(x)=F*x, h(x)=H*x, the EKF and KF must produce IDENTICAL
    trajectories given the same data."""
    np.random.seed(42)
    F = np.array([[1.0, 1.0], [0.0, 1.0]]); H = np.array([[1.0, 0.0]])
    Q = np.eye(2) * 0.01;                  R = np.eye(1) * 0.1
    x0 = np.array([0.0, 0.5]);             P0 = np.eye(2)
    measurements = np.random.randn(20, 1) * 2

    kf = KalmanFilter(F=F, H=H, Q=Q, R=R, x=x0.copy(), P=P0.copy())
    ekf = ExtendedKalmanFilter(
        f=lambda x, u: F @ x,
        h=lambda x: H @ x,
        F_jac=lambda x, u: F,
        H_jac=lambda x: H,
        Q=Q, R=R, x=x0.copy(), P=P0.copy(),
    )
    for z in measurements:
        kf.step(z); ekf.step(z)
    np.testing.assert_allclose(kf.x, ekf.x, atol=1e-9)
    np.testing.assert_allclose(kf.P, ekf.P, atol=1e-9)


# ----- UKF on linear models should also match KF -----------------------

def test_ukf_matches_kf_on_constant_velocity():
    """UKF on a linear model should track KF very closely (within
    numerical tolerance set by alpha/beta/kappa)."""
    np.random.seed(0)
    F = np.array([[1.0, 1.0], [0.0, 1.0]]); H = np.array([[1.0, 0.0]])
    Q = np.eye(2) * 0.01;                  R = np.eye(1) * 0.1
    x0 = np.array([0.0, 0.5]);             P0 = np.eye(2)
    measurements = np.random.randn(20, 1) * 2

    kf = KalmanFilter(F=F, H=H, Q=Q, R=R, x=x0.copy(), P=P0.copy())
    ukf = UnscentedKalmanFilter(
        f=lambda x, u: F @ x,
        h=lambda x: H @ x,
        Q=Q, R=R, x=x0.copy(), P=P0.copy(),
        alpha=1.0, beta=0.0, kappa=0.0,        # tuned for linear case
    )
    for z in measurements:
        kf.step(z); ukf.step(z)
    # The UKF with alpha=1, beta=0, kappa=0 should match KF closely
    assert np.max(np.abs(kf.x - ukf.x)) < 0.01


# ----- Simulated true state recovery -----------------------------------

def test_kf_recovers_true_constant_velocity_path():
    """Generate a true constant-velocity trajectory plus noise, run the
    KF, and verify the filtered estimates are CLOSER to truth than the
    raw measurements (the whole point of filtering)."""
    np.random.seed(7)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    n = 100
    true_x = np.zeros((n, 2))
    true_x[0] = [0.0, 1.0]
    obs = np.zeros(n)
    for t in range(1, n):
        true_x[t] = F @ true_x[t - 1] + np.random.randn(2) * 0.05
        obs[t]    = true_x[t, 0] + np.random.randn() * 1.0       # high noise

    kf = KalmanFilter(F=F, H=H, Q=np.eye(2) * 0.0025,
                      R=np.eye(1) * 1.0,
                      x=np.array([0.0, 1.0]), P=np.eye(2))
    filtered = np.zeros(n)
    for t in range(n):
        kf.predict()
        kf.update(np.array([obs[t]]))
        filtered[t] = kf.x[0]

    raw_err     = np.std(obs - true_x[:, 0])
    filt_err    = np.std(filtered - true_x[:, 0])
    assert filt_err < raw_err
