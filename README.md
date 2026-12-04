# MH6832 Assignment 1

This repository contains a self-contained Python solution for the three numerical tasks in the assignment:

1. Value iteration
2. Policy iteration
3. First-visit Monte Carlo control

The script defines one binomial market, one wealth grid, and one finite portfolio menu, then uses the same setup for all three tasks.

## Files

- `solution.py` - main implementation and experiment runner.
- `solution_report.md` - generated summary of numerical choices and results.
- `outputs/` - generated figures and CSV tables.

## Requirements

Use Python 3.10 or newer. The code was run with Python 3.13.

Python packages:

```bash
pip install numpy matplotlib
```

If you prefer a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install numpy matplotlib
```

On macOS/Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## How to Run

From the project directory, run:

```bash
python solution.py
```

The run takes about 1-2 minutes on a normal laptop. When it finishes, the terminal should print lines similar to:

```text
VI sweeps: 601, v*(x0)=30.459248
PI rounds: 5, v_pi(x0)=30.459249
Outputs written to solution_report.md and outputs/
```

## Generated Outputs

Running `solution.py` creates or overwrites:

- `solution_report.md`
- `outputs/figure1_value_iteration.png`
- `outputs/figure2_policy_iteration.png`
- `outputs/figure3_mc_control.png`
- `outputs/figure_episode_lengths.png`
- `outputs/table1_policy_portfolios.csv`
- `outputs/table2_mc_policy_tests.csv`
- `outputs/table3_mc_checkpoints.csv`

## Reproducibility

The Monte Carlo experiments use fixed random seeds inside `solution.py`, so repeated runs should produce the same results on the same package versions.

The main numerical settings are defined near the top of `solution.py`:

- `build_market()` defines the 10-stock binomial market.
- `build_actions()` defines the finite portfolio menu.
- `build_model()` defines the wealth grid, utility parameter, discount factor, and starting wealth.

## Troubleshooting

If Python cannot import `numpy` or `matplotlib`, install the dependencies:

```bash
pip install numpy matplotlib
```

If `python` points to the wrong interpreter, try:

```bash
py solution.py
```

on Windows, or:

```bash
python3 solution.py
```

on macOS/Linux.
