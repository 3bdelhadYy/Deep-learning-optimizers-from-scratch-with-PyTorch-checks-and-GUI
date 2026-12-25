"""Check that the GUI shows exactly what optimizers.py computes.

Run with:  python -m pytest test_gui.py
"""
import tkinter as tk
from types import SimpleNamespace

import numpy as np
import pytest

import gui
import optimizers as opt
from problems import Himmelblau, Quadratic

DEFAULTS = {key: values[1] for key, values in gui.SETTINGS.items()}


@pytest.fixture(scope="module")
def window():
    root = tk.Tk()
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def app(window):
    app = gui.App(window)
    yield app
    app.pause()
    for child in window.winfo_children():
        child.destroy()


@pytest.mark.parametrize("form", ["slide", "standard"])
@pytest.mark.parametrize("name", gui.PROBLEMS)
def test_race_follows_the_optimizers(name, form):
    problem, _, _, rates = gui.PROBLEMS[name]
    race = gui.Race(problem, problem.start, rates, DEFAULTS, form)
    for _ in range(200):
        race.step()
    expected = {
        "SGD": opt.SGD(rates["SGD"]),
        "Momentum": opt.Momentum(rates["Momentum"], beta=0.9),
        "AdaGrad": opt.AdaGrad(rates["AdaGrad"], eps=1e-6, form=form),
        "RMSProp": opt.RMSProp(rates["RMSProp"], rho=0.9, eps=1e-6, form=form),
        "Adam": opt.Adam(rates["Adam"], beta1=0.9, beta2=0.999, eps=1e-6, form=form),
    }
    assert not race.diverged
    for method, optimizer in expected.items():
        path = opt.run(optimizer, problem.grad, problem.start, 200)
        np.testing.assert_array_equal(race.paths[method], path)


def test_himmelblau_gradient_and_minima():
    problem, h = Himmelblau(), 1e-6
    w = np.array([1.3, -0.7])
    numeric = [(problem.f(w + d) - problem.f(w - d)) / (2 * h) for d in h * np.eye(2)]
    np.testing.assert_allclose(problem.grad(w), numeric, rtol=1e-6)
    assert max(problem.f(m) for m in problem.minimum) < 1e-9


def test_diverging_method_stops_and_the_others_continue():
    race = gui.Race(Quadratic(), [-4, 1.5], {"SGD": 0.5, "Adam": 0.3}, DEFAULTS, "standard")
    for _ in range(100):
        race.step()
    assert race.diverged == {"SGD"}
    assert np.isfinite(race.paths["SGD"]).all()
    assert len(race.paths["Adam"]) == 101


def test_click_sets_the_start_and_restarts(app):
    app.single_step()
    app.click_map(SimpleNamespace(inaxes=app.map_axes, button=1, xdata=2.0, ydata=-1.0))
    assert app.race.steps == 0
    np.testing.assert_array_equal(app.race.paths["SGD"][0], [2.0, -1.0])


def test_play_and_pause(app):
    app.speed.set(5)
    app.toggle_play()
    assert app.playing and app.race.steps == 5
    app.toggle_play()
    assert not app.playing and app.timer is None


@pytest.mark.parametrize("text", ["", "abc", "0", "-1", "nan"])
def test_bad_learning_rate_shows_a_message_and_recovers(app, text):
    app.rates["SGD"].set(text)
    assert app.race is None and "η for SGD" in app.message.get()
    app.toggle_play()
    app.single_step()  # must not crash
    app.rates["SGD"].set("0.1")
    assert app.race is not None


def test_unchecked_method_does_not_race(app):
    app.enabled["Adam"].set(False)
    assert "Adam" not in app.race.paths


def test_formula_switch_reaches_the_optimizer(app):
    app.form.set("slide")
    assert app.race.optimizers["Adam"].form == "slide"
