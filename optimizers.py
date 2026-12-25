"""The optimizers of the Week 14 lecture, written from scratch with NumPy.

Every optimizer has one method, step(w, g): it takes the current weights and
the gradient at those weights, and returns the new weights. GD, SGD and
minibatch SGD share one class because their update is the same; they only
differ in how many samples are used to compute g.

The learning rate can be a number or a function of k, the number of steps
already taken, so eta(0) is the rate of the first step.

AdaGrad, RMSProp and Adam have two forms:
    form="slide"     the formula exactly as printed in the lecture
    form="standard"  the published formula, which is also what PyTorch uses
"""
import numpy as np


# ---------- learning-rate schedules (slide 3) ----------

def piecewise_constant(rates, boundaries):
    """rates[i] is used until boundaries[i] is reached."""
    return lambda k: rates[int(np.searchsorted(boundaries, k, side="right"))]


def exponential(eta0, lam):
    return lambda k: eta0 * np.exp(-lam * k)


def polynomial(eta0, beta, alpha):
    return lambda k: eta0 * (beta * k + 1) ** (-alpha)


# ---------- optimizers ----------

class Optimizer:
    def __init__(self, lr):
        self.lr = lr
        self.k = 0  # steps already taken

    def step(self, w, g):
        eta = self.lr(self.k) if callable(self.lr) else self.lr
        self.k += 1
        return w - self.update(eta, g)

    def update(self, eta, g):
        raise NotImplementedError


def check_form(form):
    if form not in ("slide", "standard"):
        raise ValueError(f"form must be 'slide' or 'standard', got {form!r}")
    return form


class SGD(Optimizer):
    """w <- w - eta g"""

    def update(self, eta, g):
        return eta * g


class Momentum(Optimizer):
    """v <- beta v + g,   w <- w - eta v"""

    def __init__(self, lr, beta=0.9):
        super().__init__(lr)
        self.beta = beta
        self.v = 0.0

    def update(self, eta, g):
        self.v = self.beta * self.v + g
        return eta * self.v


class AdaGrad(Optimizer):
    """s <- s + g*g,   w <- w - eta g / sqrt(s + eps)"""

    def __init__(self, lr, eps=1e-6, form="slide"):
        super().__init__(lr)
        self.eps = eps
        self.form = check_form(form)
        self.s = 0.0

    def update(self, eta, g):
        self.s = self.s + g * g
        return eta * g / self.denominator()

    def denominator(self):
        if self.form == "slide":
            return np.sqrt(self.s + self.eps)
        return np.sqrt(self.s) + self.eps


class RMSProp(AdaGrad):
    """s <- rho s + (1 - rho) g*g,   then the same update as AdaGrad"""

    def __init__(self, lr, rho=0.9, eps=1e-6, form="slide"):
        super().__init__(lr, eps, form)
        self.rho = rho

    def update(self, eta, g):
        self.s = self.rho * self.s + (1 - self.rho) * g * g
        return eta * g / self.denominator()


class Adam(Optimizer):
    """Momentum on g and RMSProp on g*g, both divided by a normalizing factor.

    slide:     1 - beta          standard:  1 - beta**t
    """

    def __init__(self, lr, beta1=0.9, beta2=0.999, eps=1e-8, form="slide"):
        super().__init__(lr)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.form = check_form(form)
        self.v = 0.0
        self.s = 0.0

    def update(self, eta, g):
        self.v = self.beta1 * self.v + (1 - self.beta1) * g
        self.s = self.beta2 * self.s + (1 - self.beta2) * g * g
        t = 1 if self.form == "slide" else self.k  # k is already t here
        v_hat = self.v / (1 - self.beta1 ** t)
        s_hat = self.s / (1 - self.beta2 ** t)
        return eta * v_hat / (np.sqrt(s_hat) + self.eps)


def run(optimizer, grad, w0, steps):
    """Return all the iterates, one per row, starting with w0.

    grad(w, k) is the gradient at step k. Deterministic problems ignore k;
    stochastic ones use it to select the minibatch.
    """
    path = [np.asarray(w0, dtype=float)]
    for k in range(steps):
        path.append(optimizer.step(path[-1], grad(path[-1], k)))
    return np.array(path)
