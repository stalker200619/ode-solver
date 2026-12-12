import numpy as np
import pytest # type: ignore
from ode_solver import (
    euler_step,
    solve,
    solve_scipy,
    harmonic,
    harmonic_exact,
    lotka_volterra,
    convergence_errors,
    observed_order,
)


def test_euler_step_on_decay():
    result = euler_step(lambda t, y: -y, 0.0, np.array([1.0]), 0.1)
    assert result[0] == pytest.approx(0.9)


def test_rk4_exact_for_cubic():
    # y' = t^3  ->  y = t^4 / 4; RK4 integrates cubics exactly
    t, y = solve(lambda t, y: np.array([t**3]), [0.0], (0.0, 2.0), 0.5, "rk4")
    assert y[-1, 0] == pytest.approx(4.0)


def test_solve_shape_and_end_time():
    t, y = solve(harmonic, [1.0, 0.0], (0.0, 1.0), 0.1)
    assert t.shape == (11,)
    assert y.shape == (11, 2)
    assert t[-1] == pytest.approx(1.0)


def test_invalid_step_raises():
    with pytest.raises(ValueError):
        solve(harmonic, [1.0, 0.0], (0.0, 1.0), -0.1)


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        solve(harmonic, [1.0, 0.0], (0.0, 1.0), 0.1, "magic")


def test_rk4_matches_exact_harmonic():
    t, y = solve(harmonic, [1.0, 0.0], (0.0, 10.0), 0.01, "rk4")
    assert np.allclose(y, harmonic_exact(t), atol=1e-6)


def test_rk4_matches_scipy_on_lotka_volterra():
    t, y = solve(lotka_volterra, [10.0, 5.0], (0.0, 10.0), 0.001, "rk4")
    ref = solve_scipy(lotka_volterra, [10.0, 5.0], t)
    assert np.allclose(y, ref, atol=1e-5)


@pytest.mark.parametrize("method, order", [("euler", 1), ("heun", 2), ("rk4", 4)])
def test_observed_order(method, order):
    hs = np.array([0.2, 0.1, 0.05, 0.025])
    errors = convergence_errors(method, hs)
    assert observed_order(hs, errors) == pytest.approx(order, abs=0.3)