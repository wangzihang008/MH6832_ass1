# MH6832 Assignment 1

Portfolio optimization in a ten-stock binomial market with a finite wealth grid and portfolio menu. All three tasks use the same market, feasible portfolios, rewards, and exit rules.

| Task | What it does | Outputs |
| --- | --- | --- |
| [1. Value iteration](task1.py) | Starts at zero and applies the Bellman optimality update under the known market law until the max-norm change is at most `1e-8`. | [Figure 1](outputs/figure1_value_iteration.png) |
| [2. Policy iteration](task2.py) | Solves the Bellman equations for the current policy and improves it greedily until the policy is stable. Its converged value is the numerical benchmark. | [Figure 2](outputs/figure2_policy_iteration.png), [Table 1](outputs/table1_policy_portfolios.csv) |
| [3. First-visit Monte Carlo control](task3.py) | Learns one exploring-starts policy and two on-policy epsilon-greedy policies from sampled episodes. Evaluates frozen policies under the known law and simulates fresh exit episodes for Table 2. | [Figure 3](outputs/figure3_mc_control.png), [Table 2](outputs/table2_mc_policy_tests.csv), [checkpoint CSV](outputs/table3_mc_checkpoints.csv) |

## Setup and run

The reported results were reproduced with Python 3.13.2, NumPy 2.2.3, and Matplotlib 3.10.8. From the repository root, run the commands for your operating system.

Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.2.3 matplotlib==3.10.8
.\.venv\Scripts\python.exe task1.py
.\.venv\Scripts\python.exe task2.py
.\.venv\Scripts\python.exe task3.py
```

macOS or Linux

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install numpy==2.2.3 matplotlib==3.10.8
./.venv/bin/python task1.py
./.venv/bin/python task2.py
./.venv/bin/python task3.py
```

Run any of the three scripts on its own. Each creates `outputs/` if needed and writes its own figures and CSVs. Keep the three scripts together in the repository. Task 1 defines the shared market model. Task 2 imports its value-iteration function to verify agreement. Task 3 computes the policy-iteration benchmark and the value-iteration policy for the [episode-length plot](outputs/figure_episode_lengths.png) in memory, so it needs no figures or CSVs from Tasks 1 and 2.

In PyCharm, use a Python run configuration for the task script you want to run and set the working directory to the repository root.

## Check the results

```text
VI sweeps: 601, v*(x0)=30.459248
PI rounds: 5, v_pi(x0)=30.459249
Max VI/PI value difference: 3.177e-07
Greedy actions agree at 40/40 states
PI benchmark at x0: 30.459249
exploring starts final gap: 0.447157
epsilon=0.05 final gap: 2.519413
epsilon=0.15 final gap: 4.209323
```

Both dynamic programming methods select an investment of 80 split equally across the ten stocks at the initial wealth of 100. Task 3 trains for 10,000 episodes per run. Its seeds are 7 (exploring starts), 11 (epsilon 0.05), and 13 (epsilon 0.15). The final optimality gaps in that order are 0.447157, 2.519413, and 4.209323. Table 2 uses 2,000 fresh episodes per policy with seed 101. Each simulated episode runs to a wealth-boundary exit, so runtime varies with episode lengths and hardware.

## Report

The [report PDF](MH6832_Report_Filled.pdf) uses the supplied LaTeX template. To rebuild it from `MH6832_Report_Filled.tex` and the generated figures, run Tectonic from the repository root.

```bash
tectonic MH6832_Report_Filled.tex
```
