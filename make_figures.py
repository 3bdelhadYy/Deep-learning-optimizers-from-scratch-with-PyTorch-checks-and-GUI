"""Run the experiments and write the figures and tables used by the report.

Run with:  python make_figures.py            (everything)
           python make_figures.py adam check (only these)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import optimizers as opt
from problems import Quadratic, Regression, Rosenbrock
from test_optimizers import PAIRS, paths

OUT = Path(__file__).parent / "report" / "figures"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, GRAY = "#191919", "#666666"
STYLE = {"SGD": (BLUE, "-"), "Momentum": (ORANGE, "--"), "AdaGrad": (AQUA, "-."),
         "RMSProp": (YELLOW, ":"), "Adam": (MAGENTA, "-")}

METHODS = {
    "SGD": opt.SGD,
    "Momentum": opt.Momentum,
    "AdaGrad": lambda lr: opt.AdaGrad(lr, form="standard"),
    "RMSProp": lambda lr: opt.RMSProp(lr, form="standard"),
    "Adam": lambda lr: opt.Adam(lr, form="standard"),
}
RATES = np.logspace(-4, 0.5, 28)
SOLVED = 1e-16

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GRAY,
    "xtick.color": GRAY, "ytick.color": GRAY,
    "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.6, "legend.frameon": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=130)
    plt.close(fig)


def gap(problem, path):
    """f(w_k) - f* along a path."""
    return np.array([problem.f(w) for w in path]) - problem.f_min


def tune(make, problem, steps):
    """Best rate on the grid, with its path and final gap.

    The best rate has the lowest final gap. Gaps under SOLVED count as equal,
    and then the rate that gets there in the fewest steps wins.
    """
    best = None
    for lr in RATES:
        with np.errstate(all="ignore"):  # large rates are expected to diverge
            path = opt.run(make(lr), problem.grad, problem.start, steps)
            loss = gap(problem, path)
        if not np.isfinite(loss[-1]):
            continue
        # steps after the last time the gap was still above SOLVED
        above = np.flatnonzero(~(loss < SOLVED))
        score = (max(loss[-1], SOLVED), above[-1] if len(above) else 0)
        if best is None or score < best[0]:
            best = (score, lr, path, loss[-1])
    return best[1:]


def figure_check():
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.6), sharey=True)
    worst = {}
    for ax, problem_name in zip(axes, ("quadratic", "rosenbrock", "regression")):
        for name in PAIRS:
            mine, reference = paths(name, problem_name)
            error = np.linalg.norm(mine - reference, axis=1)
            worst[name, problem_name] = error.max()
            color, line = STYLE[name]
            ax.semilogy(np.maximum(error, 1e-18), line, color=color, label=name)
        ax.set(title=problem_name.capitalize(), xlabel="step")
    axes[0].set_ylabel(r"$\|w_{mine}-w_{torch}\|$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "check.pdf")
    fig.savefig(OUT / "check.png", dpi=130)
    plt.close(fig)
    rows = [name + " & " + " & ".join(
        latex_number(worst[name, p]) for p in ("quadratic", "rosenbrock", "regression"))
        + r" \\" for name in PAIRS]
    (OUT / "check_table.tex").write_text("\n".join(rows) + "\n")
    print("largest difference from PyTorch:", max(worst.values()))


def figure_step_size():
    problem = Quadratic()
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.6))
    for eta, color, line in ((0.05, BLUE, "-"), (2 / 11, ORANGE, "--"),
                             (0.2, AQUA, "-."), (0.21, YELLOW, ":")):
        path = opt.run(opt.SGD(eta), problem.grad, problem.start, 60)
        left.semilogy(gap(problem, path), line, color=color, label=rf"$\eta={eta:.3g}$")
    left.set(xlabel="step", ylabel="$f(w_k)$", title="Gradient descent, four step sizes",
             ylim=(1e-10, 1e14))
    left.legend(ncol=2, loc="upper center")

    etas = np.linspace(0, 0.24, 400)
    rate = np.abs(1 - np.outer(etas, problem.eigenvalues)).max(axis=1)
    right.plot(etas, rate, color=BLUE)
    right.axhline(1, color=GRAY, lw=0.8)
    right.plot(2 / 11, 9 / 11, "o", color=ORANGE, ms=6)
    right.annotate(r"best: $\eta=2/11$", (2 / 11, 9 / 11), (0.03, 0.83),
                   color=INK, arrowprops={"arrowstyle": "-", "color": GRAY})
    right.annotate(r"limit: $\eta=0.2$", (0.2, 1), (0.085, 1.2),
                   color=INK, arrowprops={"arrowstyle": "-", "color": GRAY})
    right.set(xlabel=r"$\eta$", ylabel=r"$\max_i|1-\eta\lambda_i|$",
              title="Convergence factor", ylim=(0.75, 1.45))
    save(fig, "step_size")


def figure_minibatch():
    problem = Regression()
    w = problem.start
    single = problem.X * (problem.X @ w - problem.y)[:, None]
    full = problem.full_grad(w)
    sigma2 = np.mean(np.sum((single - full) ** 2, axis=1))
    rng = np.random.default_rng(0)
    sizes = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    measured, bias = [], []
    for size in sizes:
        g = single[rng.integers(0, len(single), (5000, size))].mean(axis=1)
        measured.append(np.mean(np.sum((g - full) ** 2, axis=1)))
        bias.append(np.linalg.norm(g.mean(axis=0) - full) / np.linalg.norm(full))
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.loglog(sizes, sigma2 / sizes, color=BLUE, label=r"theory, $\sigma^2/|B|$")
    ax.loglog(sizes, measured, "o", color=ORANGE, ms=5, label="measured, 5000 batches")
    ax.set(xlabel="batch size $|B|$", ylabel=r"$E\|g-\nabla f\|^2$")
    ax.legend()
    save(fig, "minibatch")
    print("minibatch: max relative variance error",
          np.max(np.abs(np.array(measured) * sizes / sigma2 - 1)),
          "max relative bias", max(bias))


def figure_schedules():
    problem = Regression()
    schedules = {
        "constant": (0.3, BLUE, "-"),
        "piecewise constant": (opt.piecewise_constant([0.3, 0.1, 0.03], [200, 500]), ORANGE, "--"),
        "exponential": (opt.exponential(0.3, 0.004), AQUA, "-."),
        "polynomial": (opt.polynomial(0.3, 0.1, 0.5), YELLOW, ":"),
    }
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.6))
    for name, (lr, color, line) in schedules.items():
        rate = lr if callable(lr) else (lambda k, lr=lr: lr)
        left.plot([rate(k) for k in range(1000)], line, color=color, label=name)
        loss = gap(problem, opt.run(opt.SGD(lr), problem.grad, problem.start, 1000))
        # a running median keeps the noise from hiding the trend
        smooth = [np.median(loss[max(0, k - 25):k + 26]) for k in range(len(loss))]
        right.semilogy(smooth, line, color=color, label=name)
        print(f"schedule {name}: median gap over last 100 steps {np.median(loss[-100:]):.2e}")
    left.set(xlabel="step", ylabel=r"$\eta(t)$", title="Learning rate", ylim=(-0.01, 0.52))
    right.set(xlabel="step", ylabel="$f(w_k)-f^*$", title="Loss gap (running median)")
    left.legend(ncol=2, loc="upper center", fontsize=8, columnspacing=1)
    save(fig, "schedules")


def figure_adam():
    problem = Quadratic()
    b1, b2 = 0.9, 0.999
    t = np.arange(1, 3001)
    ratio = (1 - b1 ** t) / (1 - b1) * np.sqrt((1 - b2) / (1 - b2 ** t))
    # feed both forms the same random gradients and compare the actual updates
    rng = np.random.default_rng(0)
    slide, standard = opt.Adam(1.0, form="slide"), opt.Adam(1.0, form="standard")
    measured = []
    for g in rng.normal(1, 0.5, len(t)):
        measured.append(slide.step(0.0, g) / standard.step(0.0, g))
    assert np.allclose(measured, ratio, rtol=1e-6)

    fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.6))
    left.semilogx(t, ratio, color=BLUE)
    left.axhline(1, color=GRAY, lw=0.8)
    peak = ratio.argmax()
    left.annotate(f"peak {ratio[peak]:.2f} at t = {t[peak]}", (t[peak], ratio[peak]),
                  (30, 2.0), color=INK)
    left.annotate(f"limit {np.sqrt(1 - b2) / (1 - b1):.3f}", (3000, ratio[-1]),
                  (60, 0.2), color=INK)
    left.set(xlabel="step t", ylabel="slide step / standard step", ylim=(0, 2.3),
             title="Size of the slide's step")
    for form, color, line in (("standard", BLUE, "-"), ("slide", ORANGE, "--")):
        path = opt.run(opt.Adam(0.1, form=form), problem.grad, problem.start, 300)
        right.semilogy(gap(problem, path), line, color=color, label=form)
    right.set(xlabel="step", ylabel="$f(w_k)$", title=r"Quadratic, $\eta=0.1$")
    right.legend()
    save(fig, "adam")
    crossing = t[1:][ratio[1:] < 1][0]
    print(f"adam ratio: peak {ratio[peak]:.3f} at {t[peak]}, below 1 from t={crossing}, "
          f"at 3000 {ratio[-1]:.3f}, limit {np.sqrt(1 - b2) / (1 - b1):.4f}")


def figure_epsilon():
    problem = Quadratic()
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
    for ax, eta in zip(axes, (1e-4, 1e-2)):
        for form, color, line in (("standard", BLUE, "-"), ("slide", ORANGE, "--")):
            path = opt.run(opt.RMSProp(eta, form=form), problem.grad,
                           np.array([-0.02, 0.01]), 600)
            loss = gap(problem, path)
            ax.semilogy(np.maximum(loss, 1e-30), line, color=color, label=form)
            print(f"epsilon: eta={eta} {form} final gap {loss[-1]:.2e}")
        ax.set(xlabel="step", ylabel="$f(w_k)$", title=rf"RMSProp, $\eta={eta:g}$")
        ax.legend()
    save(fig, "epsilon")


def figures_comparison():
    runs = {"Quadratic": (Quadratic(), 100), "Rosenbrock": (Rosenbrock(), 2000),
            "Regression": (Regression(), 1000)}
    tuned = {(p, m): tune(make, problem, steps)
             for p, (problem, steps) in runs.items() for m, make in METHODS.items()}

    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.7))
    for ax, (p, (problem, _)) in zip(axes, runs.items()):
        for m in METHODS:
            color, line = STYLE[m]
            ax.semilogy(np.maximum(gap(problem, tuned[p, m][1]), 1e-16), line,
                        color=color, label=m, lw=1.3)
        ax.set(title=p, xlabel="step")
    axes[0].set_ylabel("$f(w_k)-f^*$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "comparison.pdf")
    fig.savefig(OUT / "comparison.png", dpi=130)
    plt.close(fig)

    boxes = {"Quadratic": ((-4.6, 1.5), (-2.4, 2.4)), "Rosenbrock": ((-1.8, 1.6), (-0.7, 2.2))}
    fig, axes = plt.subplots(2, 5, figsize=(6.8, 3.2), sharex="row", sharey="row")
    for row, (p, (xlim, ylim)) in zip(axes, boxes.items()):
        problem = runs[p][0]
        x, y = np.meshgrid(np.linspace(*xlim, 200), np.linspace(*ylim, 200))
        z = np.log10(problem.f(np.array([x, y])) + 1e-3)
        for ax, m in zip(row, METHODS):
            ax.grid(False)
            ax.contour(x, y, z, 9, colors="#c2c2c2", linewidths=0.5)
            path = tuned[p, m][1]
            ax.plot(path[:, 0], path[:, 1], "-", color=BLUE, lw=1.1, marker=".", ms=2.5)
            ax.plot(*problem.start, "o", color=INK, ms=4)
            ax.plot(*problem.minimum, "*", color=ORANGE, ms=8)
            ax.set(xlim=xlim, ylim=ylim)
            ax.tick_params(labelsize=7)
            if p == "Quadratic":
                ax.set_title(m)
        row[0].set_ylabel(p)
    save(fig, "paths")

    rows = []
    for m in METHODS:
        cells = []
        for p in runs:
            lr, _, final = tuned[p, m]
            # AdaGrad on the quadratic has no best rate: larger is always faster
            # there (explained in the report), so it ends at the top of the grid.
            if (m, p) != ("AdaGrad", "Quadratic"):
                assert RATES[0] < lr < RATES[-1], f"{m} on {p}: rate at the grid edge"
            cells += [f"{lr:.2g}", "$<10^{-16}$" if final < SOLVED else latex_number(final)]
        rows.append(m + " & " + " & ".join(cells) + r" \\")
    (OUT / "comparison_table.tex").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


def latex_number(x):
    mantissa, exponent = f"{x:.1e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    figures = {"check": figure_check, "step_size": figure_step_size,
               "minibatch": figure_minibatch, "schedules": figure_schedules,
               "adam": figure_adam, "epsilon": figure_epsilon,
               "comparison": figures_comparison}
    for name in sys.argv[1:] or figures:
        figures[name]()
