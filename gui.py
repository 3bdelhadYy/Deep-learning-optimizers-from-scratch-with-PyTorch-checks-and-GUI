"""Optimizer playground: race the from-scratch optimizers on a contour map.

Run with:  python gui.py        (needs numpy and matplotlib)

Click the map to choose the starting point, then press Play.
"""
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import optimizers as opt
from problems import Himmelblau, Quadratic, Rosenbrock

MAX_STEPS = 3000
FAR_AWAY = 1e6   # a method that gets this far out is stopped as diverged
LOSS_FLOOR = 1e-16
FRAME_MS = 30

# problem, map limits, and a learning rate for each method that works there
PROBLEMS = {
    "Quadratic": (Quadratic(), (-5, 5), (-3, 3),
                  {"SGD": 0.1, "Momentum": 0.015, "AdaGrad": 1.0, "RMSProp": 0.05, "Adam": 0.3}),
    "Rosenbrock": (Rosenbrock(), (-2, 2), (-1, 3),
                   {"SGD": 0.001, "Momentum": 0.0005, "AdaGrad": 0.5, "RMSProp": 0.01, "Adam": 0.1}),
    "Himmelblau (4 minima)": (Himmelblau(), (-5, 5), (-5, 5),
                              {"SGD": 0.01, "Momentum": 0.002, "AdaGrad": 0.5, "RMSProp": 0.05,
                               "Adam": 0.2}),
}
COLORS = {"SGD": "#257de0", "Momentum": "#f47230", "AdaGrad": "#00b894",
          "RMSProp": "#f2a600", "Adam": "#ee7fac"}
# setting: (label, default, smallest allowed, largest allowed); the ends are excluded
SETTINGS = {
    "beta": ("Momentum β", 0.9, 0, 1),
    "rho": ("RMSProp ρ", 0.9, 0, 1),
    "beta1": ("Adam β₁", 0.9, 0, 1),
    "beta2": ("Adam β₂", 0.999, 0, 1),
    "eps": ("ε", 1e-6, 0, np.inf),
    "noise": ("Gradient noise", 0.0, -1e-12, np.inf),
}


def make_optimizer(name, lr, settings, form):
    if name == "SGD":
        return opt.SGD(lr)
    if name == "Momentum":
        return opt.Momentum(lr, settings["beta"])
    if name == "AdaGrad":
        return opt.AdaGrad(lr, settings["eps"], form)
    if name == "RMSProp":
        return opt.RMSProp(lr, settings["rho"], settings["eps"], form)
    return opt.Adam(lr, settings["beta1"], settings["beta2"], settings["eps"], form)


class Race:
    """Several optimizers starting from the same point. Has no GUI code."""

    def __init__(self, problem, start, rates, settings, form):
        self.problem = problem
        self.noise = settings["noise"]
        self.rng = np.random.default_rng(404)
        self.steps = 0
        self.optimizers = {m: make_optimizer(m, lr, settings, form) for m, lr in rates.items()}
        start = np.asarray(start, dtype=float)
        self.paths = {m: [start] for m in rates}
        self.losses = {m: [problem.f(start) - problem.f_min] for m in rates}
        self.diverged = set()

    def step(self):
        # all methods get the same noise, so the comparison is fair
        noise = self.noise * self.rng.normal(size=2)
        self.steps += 1
        for name, optimizer in self.optimizers.items():
            if name in self.diverged:
                continue
            w = self.paths[name][-1]
            w = optimizer.step(w, self.problem.grad(w) + noise)
            if not np.all(np.abs(w) < FAR_AWAY):  # also true for nan
                self.diverged.add(name)
                continue
            self.paths[name].append(w)
            self.losses[name].append(self.problem.f(w) - self.problem.f_min)

    def finished(self):
        return self.steps >= MAX_STEPS or len(self.diverged) == len(self.optimizers)


class App:
    def __init__(self, root):
        self.root = root
        root.title("Math 404: optimizer playground")
        self.race = None
        self.playing = False
        self.timer = None

        self.problem_name = tk.StringVar(value="Quadratic")
        self.form = tk.StringVar(value="standard")
        self.speed = tk.IntVar(value=1)
        self.message = tk.StringVar()
        self.enabled = {m: tk.BooleanVar(value=True) for m in COLORS}
        self.rates = {m: tk.StringVar() for m in COLORS}
        self.results = {m: tk.StringVar() for m in COLORS}
        self.settings = {s: tk.StringVar(value=f"{SETTINGS[s][1]:g}") for s in SETTINGS}

        self.build_controls()
        self.build_plots()
        self.choose_problem()
        # from here on, any changed setting restarts the race
        for var in (*self.enabled.values(), *self.rates.values(), *self.settings.values(), self.form):
            var.trace_add("write", lambda *_: self.reset())
        root.protocol("WM_DELETE_WINDOW", self.close)

    # ---------- layout ----------

    def build_controls(self):
        panel = ttk.Frame(self.root, padding=12)
        panel.pack(side="left", fill="y")

        ttk.Label(panel, text="Function").pack(anchor="w")
        box = ttk.Combobox(panel, textvariable=self.problem_name, values=list(PROBLEMS),
                           state="readonly")
        box.pack(fill="x", pady=(2, 10))
        box.bind("<<ComboboxSelected>>", lambda _: self.choose_problem())

        table = ttk.LabelFrame(panel, text="Algorithms", padding=8)
        table.pack(fill="x", pady=(0, 10))
        for column, title in enumerate(("", "", "η", "f(w)")):
            ttk.Label(table, text=title).grid(row=0, column=column)
        for row, (name, color) in enumerate(COLORS.items(), start=1):
            tk.Frame(table, bg=color, width=12, height=12).grid(row=row, column=0, padx=(0, 4))
            ttk.Checkbutton(table, text=name, variable=self.enabled[name]).grid(
                row=row, column=1, sticky="w")
            ttk.Entry(table, textvariable=self.rates[name], width=8).grid(
                row=row, column=2, padx=6, pady=2)
            ttk.Label(table, textvariable=self.results[name], width=9, anchor="e").grid(
                row=row, column=3)

        forms = ttk.LabelFrame(panel, text="AdaGrad, RMSProp and Adam formula", padding=8)
        forms.pack(fill="x", pady=(0, 10))
        ttk.Radiobutton(forms, text="Standard (same as PyTorch)", value="standard",
                        variable=self.form).pack(anchor="w")
        ttk.Radiobutton(forms, text="As printed on the slides", value="slide",
                        variable=self.form).pack(anchor="w")

        box = ttk.LabelFrame(panel, text="Settings", padding=8)
        box.pack(fill="x", pady=(0, 10))
        for row, (key, (label, *_)) in enumerate(SETTINGS.items()):
            ttk.Label(box, text=label).grid(row=row, column=0, sticky="w")
            ttk.Entry(box, textvariable=self.settings[key], width=10).grid(
                row=row, column=1, padx=8, pady=2)

        buttons = ttk.Frame(panel)
        buttons.pack(fill="x")
        self.play_button = ttk.Button(buttons, text="Play", command=self.toggle_play)
        self.play_button.pack(side="left", expand=True, fill="x")
        ttk.Button(buttons, text="Step", command=self.single_step).pack(
            side="left", expand=True, fill="x", padx=4)
        ttk.Button(buttons, text="Reset", command=self.reset).pack(
            side="left", expand=True, fill="x")

        ttk.Label(panel, text="Speed (steps per frame)").pack(anchor="w", pady=(10, 0))
        tk.Scale(panel, from_=1, to=20, orient="horizontal", variable=self.speed).pack(fill="x")
        ttk.Label(panel, textvariable=self.message, wraplength=250).pack(anchor="w", pady=(8, 0))

    def build_plots(self):
        figure = Figure(figsize=(10.5, 6.2), layout="constrained")
        self.map_axes, self.loss_axes = figure.subplots(1, 2, width_ratios=(1.25, 1))
        self.canvas = FigureCanvasTkAgg(figure, self.root)
        self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self.click_map)
        # Drawing the whole figure is slow, so it is only done when the axes change.
        # Otherwise the saved background is restored and the moving lines are redrawn.
        self.background = None
        self.canvas.mpl_connect("draw_event", self.save_background)

    def draw_problem(self):
        """Draw everything that stays the same until another function is chosen."""
        problem, xlim, ylim, _ = PROBLEMS[self.problem_name.get()]
        ax = self.map_axes
        ax.clear()
        x, y = np.meshgrid(np.linspace(*xlim, 300), np.linspace(*ylim, 300))
        z = np.log10(problem.f(np.array([x, y])) + 1e-2)
        ax.contourf(x, y, z, 14, cmap="Greys_r", alpha=0.45)
        ax.contour(x, y, z, 14, colors="white", linewidths=0.6)
        minima = np.atleast_2d(problem.minimum)
        ax.plot(minima[:, 0], minima[:, 1], "*", color="#191919", ms=13, zorder=4)
        ax.set(xlim=xlim, ylim=ylim, xlabel="$w_1$", ylabel="$w_2$",
               title="Click to choose the start (stars are minima)")
        self.start_mark, = ax.plot([], [], "o", mfc="white", mec="#191919", ms=8, zorder=5)
        self.trails = {m: ax.plot([], [], color=c, lw=1.8)[0] for m, c in COLORS.items()}
        self.heads = {m: ax.plot([], [], "o", color=c, mec="white", ms=9, zorder=6)[0]
                      for m, c in COLORS.items()}

        ax = self.loss_axes
        ax.clear()
        ax.set_yscale("log")
        ax.grid(color="#e7e7e7", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set(xlabel="step", ylabel="$f(w)$", title="Loss")
        self.curves = {m: ax.plot([], [], color=c, lw=1.8, label=m)[0] for m, c in COLORS.items()}
        ax.legend(loc="lower left", frameon=False)
        self.moving = [*self.trails.values(), self.start_mark, *self.heads.values(),
                       *self.curves.values()]
        for line in self.moving:
            line.set_animated(True)  # leaves it out of the background

    def save_background(self, _event):
        self.background = self.canvas.copy_from_bbox(self.canvas.figure.bbox)
        self.draw_moving()

    def draw_moving(self):
        for line in self.moving:
            line.axes.draw_artist(line)

    # ---------- actions ----------

    def choose_problem(self):
        problem, _, _, rates = PROBLEMS[self.problem_name.get()]
        self.start = problem.start
        self.race = None
        self.draw_problem()
        for name, lr in rates.items():
            self.rates[name].set(f"{lr:g}")
        self.reset()

    def click_map(self, event):
        if event.inaxes is self.map_axes and event.button == 1:
            self.start = np.array([event.xdata, event.ydata])
            self.reset()

    def read_settings(self):
        """Return (rates, settings), or raise ValueError with a message to show."""
        def number(var, label, low, high):
            try:
                value = float(var.get())
            except ValueError:
                raise ValueError(f"{label} must be a number.") from None
            if not low < value < high:
                limits = f"between {low:g} and {high:g}" if high < np.inf else (
                    "0 or more" if low < 0 else f"greater than {low:g}")
                raise ValueError(f"{label} must be {limits}.")
            return value

        rates = {m: number(self.rates[m], f"η for {m}", 0, np.inf)
                 for m in COLORS if self.enabled[m].get()}
        if not rates:
            raise ValueError("Choose at least one algorithm.")
        settings = {key: number(self.settings[key], label, low, high)
                    for key, (label, _, low, high) in SETTINGS.items()}
        return rates, settings

    def reset(self):
        self.pause()
        problem = PROBLEMS[self.problem_name.get()][0]
        try:
            rates, settings = self.read_settings()
        except ValueError as error:
            self.race = None
            self.message.set(str(error))
            return
        self.race = Race(problem, self.start, rates, settings, self.form.get())
        self.show()

    def toggle_play(self):
        if self.playing:
            self.pause()
        elif self.race and not self.race.finished():
            self.playing = True
            self.play_button.config(text="Pause")
            self.tick()

    def pause(self):
        self.playing = False
        self.play_button.config(text="Play")
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def single_step(self):
        self.pause()
        if self.race and not self.race.finished():
            self.race.step()
            self.show()

    def tick(self):
        self.timer = None
        for _ in range(self.speed.get()):
            if not self.race.finished():
                self.race.step()
        self.show()
        if self.race.finished():
            self.pause()
        else:
            self.timer = self.root.after(FRAME_MS, self.tick)

    def show(self):
        race = self.race
        self.start_mark.set_data(*self.start[:, None])
        for name in COLORS:
            racing = name in race.paths
            path = np.array(race.paths[name]) if racing else np.empty((0, 2))
            loss = np.maximum(race.losses[name], LOSS_FLOOR) if racing else []
            self.trails[name].set_data(path[:, 0], path[:, 1])
            self.heads[name].set_data(path[-1:, 0], path[-1:, 1])
            self.curves[name].set_data(range(len(loss)), loss)
            self.results[name].set("" if not racing else "diverged" if name in race.diverged
                                   else f"{race.losses[name][-1]:.1e}")
        self.message.set(f"Step {race.steps}" + (" (finished)" if race.finished() else ""))
        if self.fit_loss_axes() or self.background is None:
            self.canvas.draw_idle()
        else:
            self.canvas.restore_region(self.background)
            self.draw_moving()
            self.canvas.blit()

    def fit_loss_axes(self):
        """Grow the loss axes in big jumps, and return True if they changed."""
        race, ax = self.race, self.loss_axes
        shown = np.concatenate([np.maximum(l, LOSS_FLOOR) for l in race.losses.values()])
        # cap the top so one diverging method does not flatten the others
        top = min(shown.max(), 1e4 * max(shown[0], 1))
        low, high = np.log10([shown.min(), top]) / 3  # in units of three decades
        limits = ((0, 50 * 2 ** max(0, int(np.ceil(np.log2(max(race.steps, 1) / 50))))),
                  (10.0 ** (3 * np.floor(low)), 10.0 ** (3 * np.floor(high) + 3)))
        if limits == (ax.get_xlim(), ax.get_ylim()):
            return False
        ax.set(xlim=limits[0], ylim=limits[1])
        return True

    def close(self):
        self.pause()
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    App(window)
    window.mainloop()
