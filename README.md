# kalman-lab

Kalman filter family from first principles in Python + NumPy:
**linear KF (Kalman 1960)**, **EKF** (linearization via Jacobians),
**UKF** (Julier-Uhlmann 1997, sigma-point unscented transform).

9/9 tests passing in 0.14s, all algebraic-identity-based.

```python
from kalman import KalmanFilter
import numpy as np

# constant-velocity 1D tracker
F = np.array([[1.0, 1.0], [0.0, 1.0]])
H = np.array([[1.0, 0.0]])
kf = KalmanFilter(F=F, H=H, Q=np.eye(2)*0.01, R=np.eye(1)*0.1,
                  x=np.zeros(2), P=np.eye(2))
for z in measurements:
    kf.predict(); kf.update(z)
```

## Algebraic identities tested

- KF with F=I, H=I, Q=0 reduces to Recursive Least Squares
- Kalman gain **saturates to 0 when R → ∞** (measurement ignored)
- Kalman gain **saturates near 1 when Q → ∞** (prediction trusted nothing)
- Joseph form keeps P **symmetric to FP precision** through arbitrary updates
- **EKF with linear f, h reduces to KF exactly** (round-trip identity)
- UKF with α=1, β=0, κ=0 on linear models matches KF closely
- Filtered estimates have **strictly lower error than raw measurements**

## Use case (`examples/dynamic_hedge_ratio.py`)

Pairs trading: `y_t ≈ α + β x_t + ε`, where (α, β) drift over time.
A KF on the state (α, β) recovers both online — final RMSE α=0.06, β=0.04 on a 500-step simulation.

## Related repos

- [`tinystat`](https://github.com/sauloduttra/tinystat) — OLS for static hedge ratio (this repo's input)
- [`cointegration-lab`](https://github.com/sauloduttra/cointegration-lab) — tests *whether* the pair is cointegrated before you bother running the KF

## References

- Kalman, R. E. (1960). *A New Approach to Linear Filtering and Prediction Problems.*
- Julier, S. & Uhlmann, J. (1997). *A New Extension of the Kalman Filter to Nonlinear Systems.*

## License
MIT.
