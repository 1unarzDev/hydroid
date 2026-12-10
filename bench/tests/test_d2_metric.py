"""Synthetic tests for the D2 protocol metric (bench/d2_protocol.py); no data or authors' code needed."""
import numpy as np
import pytest

from bench import d2_protocol as P


class Hold:
    """Predicts that the state never changes."""
    def lift(self, X0):
        return X0.copy()

    def step(self, Z, Ut, t):
        return Z

    def out(self, Z):
        return Z


class LinearTrue:
    """Exact discrete model x+ = A x + B u (the data generator itself)."""
    def __init__(self, A, B):
        self.A, self.B = A, B

    def lift(self, X0):
        return X0.copy()

    def step(self, Z, Ut, t):
        return Z @ self.A.T + Ut @ self.B.T

    def out(self, Z):
        return Z


def _linear_data(T=400, seed=0):
    rng = np.random.default_rng(seed)
    A = np.eye(12) + 0.01 * rng.standard_normal((12, 12))
    A *= 0.99 / max(abs(np.linalg.eigvals(A)))
    B = 0.05 * rng.standard_normal((12, 8))
    U = rng.uniform(-1, 1, (T, 8))
    X = np.zeros((T, 12))
    X[0] = rng.standard_normal(12)
    for k in range(T - 1):
        X[k + 1] = A @ X[k] + B @ U[k]
    return X, U, A, B


@pytest.mark.parametrize("H", [1, 10, 100])
def test_true_model_scores_zero(H):
    X, U, A, B = _linear_data()
    e = P.endpoint_errors(LinearTrue(A, B), X, U, H)
    assert e.shape == (len(X) - H, 12)
    assert P.rmse(e) < 1e-10


def test_endpoint_alignment_and_value_on_ramp():
    # x_j(k) = c_j * k; holding the start state gives endpoint error -c_j * H for every start
    T, H = 300, 10
    c = np.linspace(0.1, 1.2, 12)
    X = np.arange(T)[:, None] * c[None, :]
    e = P.endpoint_errors(Hold(), X, np.zeros((T, 8)), H)
    assert e.shape == (T - H, 12)
    np.testing.assert_allclose(e, np.broadcast_to(-H * c, e.shape))
    assert P.rmse(e) == pytest.approx(H * np.sqrt(np.mean(c ** 2)))
    # unit-normalised: dividing by c makes every state contribute H
    assert P.rmse(e, scale=c) == pytest.approx(H)
    # pose-only subset
    assert P.rmse(e, cols=slice(0, 6)) == pytest.approx(H * np.sqrt(np.mean(c[:6] ** 2)))


def test_rmse_is_mean_over_starts_and_states():
    err = np.array([[3.0, 4.0], [0.0, 0.0]])
    assert P.rmse(err) == pytest.approx(np.sqrt(25.0 / 4))


def test_inputs_used_are_U_k_to_U_k_plus_H_minus_1():
    # scalar integrator in state 0: x+ = x + u1. Endpoint after H steps = x_k + sum(U[k:k+H, 0])
    T, H = 50, 7
    rng = np.random.default_rng(3)
    U = rng.standard_normal((T, 8))
    X = np.zeros((T, 12))
    X[1:, 0] = np.cumsum(U[:-1, 0])
    A, B = np.eye(12), np.zeros((12, 8))
    B[0, 0] = 1.0
    assert P.rmse(P.endpoint_errors(LinearTrue(A, B), X, U, H)) < 1e-12


def test_horizon_longer_than_test_set_raises():
    X, U, A, B = _linear_data(T=50)
    with pytest.raises(ValueError):
        P.endpoint_errors(Hold(), X, U, 50)


def test_split_is_chronological_80_20():
    X = np.arange(45823)[:, None] * np.ones((1, 12))
    (Xtr, _), (Xte, _) = P.split(X, X[:, :8])
    assert len(Xtr) == 36658 and len(Xte) == 9165      # paper: test N = 9165
    assert Xtr[-1, 0] + 1 == Xte[0, 0]


def test_double_integrator_recovers_gains_and_rolls_exactly():
    rng = np.random.default_rng(1)
    T = 2000
    U = rng.uniform(-1, 1, (T, 8))
    K_lin, K_ang = 0.3 * rng.standard_normal((8, 3)), 0.2 * rng.standard_normal((8, 3))
    X = np.zeros((T, 12))
    di_true = P.DoubleIntegrator()
    di_true.K_lin, di_true.K_ang = K_lin, K_ang
    for k in range(T - 1):
        X[k + 1] = di_true.step(X[k:k + 1], U[k:k + 1], 0)[0]
    di = P.DoubleIntegrator().fit(X, U, ridge=1e-9)
    np.testing.assert_allclose(di.K_lin, K_lin, atol=1e-6)
    np.testing.assert_allclose(di.K_ang, K_ang, atol=1e-6)
    assert P.rmse(P.endpoint_errors(di, X[:300], U[:300], 100)) < 1e-6


def test_causal_x0_recovers_body_velocity_and_ignores_future():
    T = 200
    t = np.arange(T) * P.DT
    psi, theta, phi = 0.7, 0.1, -0.05
    v_body = np.array([0.3, -0.1, 0.05])
    R = P._R_b2n(np.array([[phi, theta, psi]]))[0]
    X = np.zeros((T, 12))
    X[:, :3] = t[:, None] * (R @ v_body)[None, :]
    X[:, 3:6] = [phi, theta, psi]
    X[:, 6:9] = v_body
    x0 = P.causal_x0(X, win=10)
    np.testing.assert_allclose(x0[20:, 6:9], np.broadcast_to(v_body, (T - 20, 3)), atol=1e-9)
    np.testing.assert_allclose(x0[20:, 9:12], 0.0, atol=1e-9)
    # perturbing the future does not change the estimate at k
    Xp = X.copy()
    Xp[101:, :6] += 5.0
    np.testing.assert_allclose(P.causal_x0(Xp, win=10)[:101], x0[:101])
