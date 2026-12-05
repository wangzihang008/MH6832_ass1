# Assignment 1 Solution
## Market and numerical choices
- Stocks: d=10; independent weekly binomial returns with distinct probabilities p=[0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19].
- Grid: L=60, H=140, step=2, x0=100; |G|=40 with states 60,...,138.
- Portfolio menu: 32 nonzero long-only portfolios. Feasible actions satisfy invested amount b(a)<=x. The menu includes conservative, balanced, growth, and concentrated profiles at total investments 10 to 140.
- Utility and discount: U_alpha(y)=1-exp(-alpha*y), alpha=0.02; gamma=0.97. VI tolerance eta=1e-8.
- Risk-return tradeoff at x0: investing 60 equally in S6-S10 has mean dollar gain 4.533 and variance 43.031; investing 60 equally in all ten stocks has mean 4.023 and variance 27.066.
- Episode length plot from x0 under representative final policies: `outputs/figure_episode_lengths.png`.

## Task 1. Value iteration
- Converged after 601 sweeps; final max-norm delta=9.868e-09.
- v*(x0)=30.459248.
- Greedy portfolio at x0: total invested 80.0; S1:8.0 S2:8.0 S3:8.0 S4:8.0 S5:8.0 S6:8.0 S7:8.0 S8:8.0 S9:8.0 S10:8.0.
- Figure: `outputs/figure1_value_iteration.png`.

## Task 2. Policy iteration
- Converged after 5 policy-evaluation/improvement rounds.
- Final v_pi(x0)=30.459249; absolute difference from VI benchmark=3.176e-07.
- Final greedy portfolio at x0: total invested 80.0; S1:8.0 S2:8.0 S3:8.0 S4:8.0 S5:8.0 S6:8.0 S7:8.0 S8:8.0 S9:8.0 S10:8.0.
- Figure: `outputs/figure2_policy_iteration.png`.
- Table: `outputs/table1_policy_portfolios.csv`.

## Task 3. First-visit Monte Carlo control
- Training used one exploring-starts run and two on-policy epsilon-greedy runs with epsilon=0.05 and epsilon=0.15. Checkpoints were 50, 200, 1000, 5000, and 10000 episodes.
- Seeds were 7, 11, and 13. Initial action values were zero and ties selected the first feasible portfolio in menu order. Exploring starts drew a uniform grid state, then a uniform feasible action there. Both epsilon-greedy runs started from x0.
- Frozen policies were evaluated under the known market law using the converged policy-iteration benchmark 30.459249. Each final policy in Table 2 was tested for 2000 fresh episodes (seed 101).
- exploring starts: gap changed from 2.364958 at n=50 to 0.447157 at n=10000; qhat_n(x0) changed from 27.629830 to 29.967652; greedy x0 portfolio changed from S6:2.0 S7:2.0 S8:2.0 S9:2.0 S10:2.0 to S6:8.0 S7:8.0 S8:8.0 S9:8.0 S10:8.0.
- epsilon=0.05: gap changed from 8.764165 at n=50 to 2.519413 at n=10000; qhat_n(x0) changed from 25.452077 to 27.963395; greedy x0 portfolio changed from S6:16.0 S7:16.0 S8:16.0 S9:16.0 S10:16.0 to S6:2.0 S7:2.0 S8:2.0 S9:2.0 S10:2.0.
- epsilon=0.15: gap changed from 10.636913 at n=50 to 4.209323 at n=10000; qhat_n(x0) changed from 22.809451 to 26.557390; greedy x0 portfolio changed from S1:4.0 S2:4.0 S3:4.0 S4:4.0 S5:4.0 S6:4.0 S7:4.0 S8:4.0 S9:4.0 S10:4.0 to S1:2.0 S2:2.0 S3:2.0 S4:2.0 S5:2.0.
- Figure: `outputs/figure3_mc_control.png`.
- Table: `outputs/table2_mc_policy_tests.csv`.
- Checkpoint data: `outputs/table3_mc_checkpoints.csv`.

## Short discussion
Value iteration and policy iteration agree to numerical precision; policy iteration reaches the fixed point in far fewer outer rounds because each policy evaluation solves the linear Bellman equations exactly. MC control is much noisier: exploring starts covers the state-action space more evenly, while the epsilon-greedy runs depend strongly on epsilon. The larger epsilon explores more but keeps paying an exploration cost in the evaluated stochastic policy, so its value gap can remain larger even after many episodes.
