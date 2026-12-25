# Math 404 bonus: deep learning optimizers from scratch

## Try the GUI

On Windows, download
**[Optimizer-Playground.exe]([https://github.com/3bdelhadYy/math404-optimizers-from-scratch/raw/main/Optimizer-Playground.exe](https://github.com/3bdelhadYy/Deep-learning-optimizers-from-scratch-with-PyTorch-checks-and-GUI/releases/latest/download/Optimizer-Playground.exe))**
and double-click it. Nothing needs to be installed, and the file works on its own. It unpacks
itself first, so it takes 10 to 25 seconds to open. The program is not signed, so Windows may
show a warning: click **More info**, then **Run anyway**.

If the .exe is blocked, download this repository and double-click `Run GUI.bat` instead. It
needs Python 3, and offers to install NumPy and Matplotlib if they are missing.

On any system, from a terminal:

```
pip install numpy matplotlib
python gui.py
```

1. Choose a function and tick the algorithms to race.
2. Click the map to set the starting point.
3. Press **Play**, or **Step** for one step at a time.

Changing any setting restarts the race. "As printed on the slides" switches AdaGrad,
RMSProp and Adam from the PyTorch formula to the lecture formula. "Gradient noise" adds
random noise to every gradient, to imitate minibatch training.

Things to try:

- **Quadratic, SGD only:** η = 0.19 converges, 0.2 stops improving and 0.21 diverges
  (Theorem 1 in the report).
- **Quadratic, noise = 1:** the methods stop getting closer and move around the minimum.
- **Himmelblau:** a small change in the starting point can change which minimum is reached.

## Files

| File | Contents |
|---|---|
| `optimizers.py` | The algorithms, written from scratch |
| `problems.py` | The test functions |
| `Optimizer-Playground.exe` | The GUI as a standalone Windows program |
| `Run GUI.bat` | Opens `gui.py` with the installed Python (Windows) |
| `gui.py` | The GUI |
| `test_optimizers.py` | Comparison with PyTorch |
| `test_gui.py` | Checks that the GUI matches `optimizers.py` |
| `make_figures.py` | Reproduces the report's figures and tables |


The tests also need `pip install torch pytest`. Run them with `python -m pytest`.
