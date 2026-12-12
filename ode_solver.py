import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


# ---------- Integrators ----------

def euler_step(f, t, y, h):
    """Explicit Euler, order 1."""
    return y + h * f(t, y)


def heun_step(f, t, y, h):
    """Heun's method (improved Euler), order 2."""
    k1 = f(t, y)
    k2 = f(t + h, y + h * k1)
    return y + h / 2 * (k1 + k2)


def rk4_step(f, t, y, h):
    """Classical Runge-Kutta, order 4."""
    k1 = f(t, y)
    k2 = f(t + h / 2, y + h / 2 * k1)
    k3 = f(t + h / 2, y + h / 2 * k2)
    k4 = f(t + h, y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


METHODS = {"euler": euler_step, "heun": heun_step, "rk4": rk4_step}


def solve(f, y0, t_span, h, method="rk4"):
    """Integrate y' = f(t, y) from t_span[0] to t_span[1].

    The step is adjusted slightly so the last point is exactly t_span[1].
    Returns t (n+1,) and y (n+1, dim).
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method. Choose: {', '.join(METHODS)}")
    t0, t1 = t_span
    if h <= 0 or t1 <= t0:
        raise ValueError("Need h > 0 and t_end > t_start")

    step = METHODS[method]
    n = max(1, int(round((t1 - t0) / h)))
    h = (t1 - t0) / n
    y0 = np.asarray(y0, dtype=float)

    t = t0 + h * np.arange(n + 1)
    y = np.empty((n + 1, len(y0)))
    y[0] = y0
    for i in range(n):
        y[i + 1] = step(f, t[i], y[i], h)
    return t, y


def solve_scipy(f, y0, t_eval):
    """Reference solution from SciPy with tight tolerances."""
    sol = solve_ivp(f, (t_eval[0], t_eval[-1]), y0, t_eval=t_eval,
                    method="DOP853", rtol=1e-10, atol=1e-10)
    return sol.y.T


# ---------- Physical problems ----------

def harmonic(t, y):
    """Harmonic oscillator x'' = -x, with y = [x, v]."""
    return np.array([y[1], -y[0]])


def harmonic_exact(t):
    """Exact solution for x(0) = 1, v(0) = 0."""
    t = np.asarray(t, dtype=float)
    return np.stack([np.cos(t), -np.sin(t)], axis=-1)


def pendulum(t, y, g_over_l=9.81):
    """Nonlinear pendulum theta'' = -(g/L) sin(theta), y = [theta, omega]."""
    return np.array([y[1], -g_over_l * np.sin(y[0])])


def lotka_volterra(t, y, alpha=1.0, beta=0.1, delta=0.075, gamma=1.5):
    """Predator-prey model, y = [prey, predators]."""
    prey, pred = y
    return np.array([alpha * prey - beta * prey * pred,
                     delta * prey * pred - gamma * pred])


# name -> (function, initial state, time span, component labels)
PROBLEMS = {
    "harmonic": (harmonic, [1.0, 0.0], (0.0, 10.0), ["x", "v"]),
    "pendulum": (pendulum, [1.0, 0.0], (0.0, 10.0), ["theta (rad)", "omega (rad/s)"]),
    "lotka": (lotka_volterra, [10.0, 5.0], (0.0, 20.0), ["prey", "predators"]),
}


# ---------- Convergence study ----------

def convergence_errors(method, hs, t_end=10.0):
    """Error at t_end for the harmonic oscillator, for each step size."""
    errors = []
    for h in hs:
        t, y = solve(harmonic, [1.0, 0.0], (0.0, t_end), h, method)
        errors.append(np.linalg.norm(y[-1] - harmonic_exact(t[-1])))
    return np.array(errors)


def observed_order(hs, errors):
    """Slope of log(error) vs log(h): the measured order of the method."""
    slope, _ = np.polyfit(np.log(hs), np.log(errors), 1)
    return float(slope)


# ---------- Plots ----------

def plot_solution(problem, h, output=None):
    f, y0, t_span, labels = PROBLEMS[problem]
    fig, axes = plt.subplots(len(labels), 1, figsize=(9, 3.5 * len(labels)), sharex=True)

    t_ref = np.linspace(*t_span, 1000)
    ref = solve_scipy(f, y0, t_ref)
    for k, ax in enumerate(np.atleast_1d(axes)):
        ax.plot(t_ref, ref[:, k], "k-", linewidth=2, alpha=0.4, label="SciPy (reference)")
        for name in METHODS:
            t, y = solve(f, y0, t_span, h, name)
            ax.plot(t, y[:, k], "--", label=name)
        ax.set_ylabel(labels[k])
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].legend()
    np.atleast_1d(axes)[0].set_title(f"{problem}, step h = {h}")
    np.atleast_1d(axes)[-1].set_xlabel("t")
    _finish(fig, output)


def plot_convergence(output=None):
    hs = np.array([0.2, 0.1, 0.05, 0.025, 0.0125])
    fig, ax = plt.subplots(figsize=(7, 6))
    for name in METHODS:
        errors = convergence_errors(name, hs)
        order = observed_order(hs, errors)
        ax.loglog(hs, errors, "o-", label=f"{name} (slope {order:.2f})")
        print(f"{name:<6} observed order: {order:.2f}")
    ax.set_xlabel("Step size h")
    ax.set_ylabel("Error at t = 10")
    ax.set_title("Convergence on the harmonic oscillator")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    _finish(fig, output)


def _finish(fig, output):
    fig.tight_layout()
    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {output}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="ODE solvers: Euler, Heun, RK4")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sol = sub.add_parser("solution", help="Plot solutions of a problem")
    p_sol.add_argument("--problem", choices=PROBLEMS, default="lotka")
    p_sol.add_argument("--h", type=float, default=0.05, help="Step size")
    p_sol.add_argument("-o", "--output", help="Save the plot to a file")

    p_conv = sub.add_parser("convergence", help="Error vs step size plot")
    p_conv.add_argument("-o", "--output", help="Save the plot to a file")

    args = parser.parse_args()
    try:
        if args.command == "solution":
            plot_solution(args.problem, args.h, args.output)
        else:
            plot_convergence(args.output)
    except ValueError as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()