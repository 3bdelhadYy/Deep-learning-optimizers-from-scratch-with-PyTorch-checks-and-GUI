"""Compare the from-scratch optimizers with torch.optim.

Run with:  python -m pytest test_optimizers.py

PyTorch computes its own gradients with autograd, so these tests check our
gradient formulas as well as the update rules.
"""
import numpy as np
import pytest
import torch

import optimizers as opt
from problems import Quadratic, Regression, Rosenbrock

STEPS = 500
TOLERANCE = 1e-9

# name: (ours, PyTorch's, learning rate on each problem)
PAIRS = {
    "SGD": (
        lambda lr: opt.SGD(lr),
        lambda p, lr: torch.optim.SGD(p, lr=lr),
        {"quadratic": 0.1, "rosenbrock": 1e-3, "regression": 0.1}),
    "Momentum": (
        lambda lr: opt.Momentum(lr, beta=0.9),
        lambda p, lr: torch.optim.SGD(p, lr=lr, momentum=0.9),
        {"quadratic": 0.02, "rosenbrock": 2e-4, "regression": 0.02}),
    "AdaGrad": (
        lambda lr: opt.AdaGrad(lr, eps=1e-6, form="standard"),
        lambda p, lr: torch.optim.Adagrad(p, lr=lr, eps=1e-6),
        {"quadratic": 0.5, "rosenbrock": 0.1, "regression": 0.3}),
    "RMSProp": (
        lambda lr: opt.RMSProp(lr, rho=0.9, eps=1e-6, form="standard"),
        lambda p, lr: torch.optim.RMSprop(p, lr=lr, alpha=0.9, eps=1e-6),
        {"quadratic": 0.01, "rosenbrock": 1e-3, "regression": 0.01}),
    "Adam": (
        lambda lr: opt.Adam(lr, form="standard"),
        lambda p, lr: torch.optim.Adam(p, lr=lr),
        {"quadratic": 0.1, "rosenbrock": 0.02, "regression": 0.05}),
}
PROBLEMS = {"quadratic": Quadratic, "rosenbrock": Rosenbrock, "regression": Regression}


def torch_loss(problem, w, k):
    if isinstance(problem, Regression):
        rows = problem.batches[k]
        X, y = torch.from_numpy(problem.X[rows]), torch.from_numpy(problem.y[rows])
        return 0.5 * torch.mean((X @ w - y) ** 2)
    return problem.f(w)


def torch_path(make_optimizer, problem, lr, steps, make_scheduler=None):
    w = torch.tensor(problem.start, dtype=torch.float64, requires_grad=True)
    optimizer = make_optimizer([w], lr)
    scheduler = make_scheduler(optimizer) if make_scheduler else None
    path = [w.detach().numpy().copy()]
    for k in range(steps):
        optimizer.zero_grad()
        torch_loss(problem, w, k).backward()
        optimizer.step()
        if scheduler:
            scheduler.step()
        path.append(w.detach().numpy().copy())
    return np.array(path)


def paths(name, problem_name, steps=STEPS):
    """The iterates of our optimizer and of PyTorch's, from the same start."""
    ours, theirs, rates = PAIRS[name]
    problem, lr = PROBLEMS[problem_name](), rates[problem_name]
    return (opt.run(ours(lr), problem.grad, problem.start, steps),
            torch_path(theirs, problem, lr, steps))


@pytest.mark.parametrize("problem_name", PROBLEMS)
@pytest.mark.parametrize("name", PAIRS)
def test_same_iterates_as_pytorch(name, problem_name):
    mine, reference = paths(name, problem_name)
    assert np.linalg.norm(mine[-1] - mine[0]) > 0.1  # it did move
    np.testing.assert_allclose(mine, reference, rtol=0, atol=TOLERANCE)


SCHEDULES = {
    "piecewise": (
        opt.piecewise_constant([0.1, 0.05, 0.01], [100, 300]),
        lambda o: torch.optim.lr_scheduler.LambdaLR(
            o, lambda k: 1.0 if k < 100 else 0.5 if k < 300 else 0.1)),
    "exponential": (
        opt.exponential(0.1, 0.01),
        lambda o: torch.optim.lr_scheduler.ExponentialLR(o, gamma=np.exp(-0.01))),
    "polynomial": (
        opt.polynomial(0.1, 0.1, 0.5),
        lambda o: torch.optim.lr_scheduler.LambdaLR(
            o, lambda k: (0.1 * k + 1) ** -0.5)),
}


@pytest.mark.parametrize("name", SCHEDULES)
def test_schedules_match_pytorch(name):
    schedule, make_scheduler = SCHEDULES[name]
    problem = Regression()
    mine = opt.run(opt.SGD(schedule), problem.grad, problem.start, STEPS)
    reference = torch_path(PAIRS["SGD"][1], problem, 0.1, STEPS, make_scheduler)
    np.testing.assert_allclose(mine, reference, rtol=0, atol=TOLERANCE)


def test_slide_adam_agrees_with_pytorch_only_on_the_first_step():
    problem = Quadratic()
    mine = opt.run(opt.Adam(0.1, form="slide"), problem.grad, problem.start, 50)
    reference = torch_path(PAIRS["Adam"][1], problem, 0.1, 50)
    np.testing.assert_allclose(mine[1], reference[1], rtol=0, atol=TOLERANCE)
    assert np.linalg.norm(mine[2] - reference[2]) > 1e-2


def test_unknown_form_is_rejected():
    with pytest.raises(ValueError):
        opt.Adam(0.1, form="slides")
