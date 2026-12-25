"""The three test problems used in the report, and one extra for the GUI."""
import numpy as np


class Quadratic:
    """f(w) = (w1^2 + 10 w2^2) / 2, minimum 0 at the origin, condition number 10."""
    eigenvalues = np.array([1.0, 10.0])
    start = np.array([-4.0, 1.5])
    minimum = np.zeros(2)
    f_min = 0.0

    def f(self, w):
        return 0.5 * (w[0] ** 2 + 10 * w[1] ** 2)

    def grad(self, w, k=0):
        return self.eigenvalues * w


class Rosenbrock:
    """f(w) = (1 - w1)^2 + 100 (w2 - w1^2)^2, minimum 0 at (1, 1)."""
    start = np.array([-1.2, 1.0])
    minimum = np.ones(2)
    f_min = 0.0

    def f(self, w):
        return (1 - w[0]) ** 2 + 100 * (w[1] - w[0] ** 2) ** 2

    def grad(self, w, k=0):
        r = w[1] - w[0] ** 2
        return np.array([-2 * (1 - w[0]) - 400 * w[0] * r, 200 * r])


class Himmelblau:
    """f(w) = (w1^2 + w2 - 11)^2 + (w1 + w2^2 - 7)^2, four minima, all 0. GUI only."""
    start = np.array([-0.5, -0.5])
    minimum = np.array([[3.0, 2.0], [-2.805118, 3.131313],
                        [-3.779310, -3.283186], [3.584428, -1.848127]])
    f_min = 0.0

    def f(self, w):
        return (w[0] ** 2 + w[1] - 11) ** 2 + (w[0] + w[1] ** 2 - 7) ** 2

    def grad(self, w, k=0):
        a, b = w[0] ** 2 + w[1] - 11, w[0] + w[1] ** 2 - 7
        return np.array([4 * w[0] * a + 2 * b, 2 * a + 4 * w[1] * b])


class Regression:
    """Least squares on simulated data: f(w) = mean((Xw - y)^2) / 2.

    The columns of X have different scales, so the problem is badly conditioned.
    Minibatches are drawn with replacement and fixed in advance, so every
    optimizer sees the same samples.
    """

    def __init__(self, n=200, batch=16, steps=1000, seed=404):
        rng = np.random.default_rng(seed)
        scales = np.array([1.0, 0.7, 0.5, 0.35, 0.25])
        self.X = rng.normal(size=(n, 5)) * scales
        self.y = self.X @ np.array([1.0, -2.0, 3.0, -1.0, 2.0]) + rng.normal(0, 0.5, n)
        self.batches = rng.integers(0, n, size=(steps, batch))
        self.start = np.zeros(5)
        self.minimum = np.linalg.lstsq(self.X, self.y, rcond=None)[0]
        self.f_min = self.f(self.minimum)

    def f(self, w):
        return 0.5 * np.mean((self.X @ w - self.y) ** 2)

    def full_grad(self, w, k=0):
        return self.X.T @ (self.X @ w - self.y) / len(self.y)

    def grad(self, w, k):
        X, y = self.X[self.batches[k]], self.y[self.batches[k]]
        return X.T @ (X @ w - y) / len(y)
