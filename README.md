# Mathematical Activation Analyzer

A Streamlit research dashboard for exploring mathematically constructed
neural-network activation functions. It connects mathematical structure,
activation behaviour, derivatives, growth, numerical stability, and measured
network performance.

## Current phase

The application includes a PyTorch experiment runner in addition to the
Dashboard, Activation Explorer, Mathematical Analysis, and Results views. The
Experiment Lab supports all six activations, the targets `x²`, `x³`, and
`sin(x)`, configurable training settings, and repeated runs over explicit random
seeds. It uses a shared 200-point input grid on `[-2, 2]`, a `1 → hidden → 1`
network, full-batch MSE, and Adam for every activation comparison. Default
settings follow the existing notebook baseline: learning rate `0.01`, 1,000
epochs, 16 hidden units, and seeds `1, 10, 42, 100, 2026`.

Experiment configurations and individual run records are persisted to
`data/experiments.sqlite3`. Failed runs retain their status, partial finite loss
history, and failure reason; they are excluded from mean and population
standard-deviation summaries. The Results page presents application runs
separately from the historical notebook measurements.

The Explorer and Mathematical Analysis use the same PyTorch modules for ReLU,
Tanh, GELU, and finite-series Original Zeta, Even-Zeta, and Normalized-Zeta
activations. The Zeta-labelled functions are finite-series constructions, not
direct evaluations of the raw Riemann zeta function. The direct
`torch.special.zeta` formula remains in `notebooks/zeta_activation.ipynb`; it is
not the implementation plotted by the app. Analysis first and second derivatives
are computed with PyTorch autograd, and finite-value diagnostics use the selected
input domain and Zeta parameters.

Historical measurements on the Dashboard and Results page come from
`notebooks/zeta(2).ipynb`, are labelled as such, and are not presented as new
application experiments. The Results page retains the recorded NaN entry rather
than treating it as a numeric measurement.

The notebooks retain their historical training loops and findings; the
application runner does not execute or modify them. Historical comparisons use
MSE for selected activations and do not cover every function currently shown in
the Explorer. A separate x³ troubleshooting run records a NaN at epoch 254.
Those notebook records remain distinct from application-generated runs.
Activation, derivative, runner, persistence, and UI tests can be run with:

```powershell
py -3.13 -m unittest discover -s tests -v
```

## Run on Windows

From the project directory in PowerShell:

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 -m streamlit run app.py
```

If your Python environment is already activated, the main launch command is:

```powershell
streamlit run app.py
```

The original notebooks in `notebooks/` are retained unchanged.