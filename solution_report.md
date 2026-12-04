# Assignment 1 Solution
## Market and numerical choices
- Stocks: d=10; independent weekly binomial returns. The market parameters are generated with fixed random seed 6832, with distinct values in reasonable ranges.
- r_up=[1.0275, 1.0079, 0.9516, 0.9339, 0.8893, 0.8284, 0.7475, 0.6911, 0.6775, 0.6408], r_down=[-0.0772, -0.0766, -0.0564, -0.0558, -0.0541, -0.0492, -0.0484, -0.0452, -0.0411, -0.0317], p_up=[0.1132, 0.1238, 0.1247, 0.1508, 0.1591, 0.1688, 0.1690, 0.1873, 0.1925, 0.1981].
- Grid: L=60, H=140, step=2, x0=100; |G|=40 with states 60,...,138.
- Portfolio menu: 32 nonzero long-only portfolios. Feasible actions satisfy invested amount b(a)<=x. The menu includes conservative, balanced, growth, and concentrated profiles at total investments 10 to 140.
- Utility and discount: U_alpha(y)=1-exp(-alpha*y), alpha=0.02; gamma=0.97. VI tolerance eta=1e-8.
- Risk-return tradeoff: at x0 the concentrated/growth portfolios have larger expected dollar return and variance than conservative/balanced portfolios, so the menu is nontrivial.
- Episode length plot from x0 under representative final policies: `outputs/figure_episode_lengths.png`.

## Task 1. Value iteration
- Converged after 601 sweeps; final max-norm delta=9.938e-09.
- v*(x0)=30.387811.
- Greedy portfolio at x0: total invested 60.0; S1:6.0 S2:6.0 S3:6.0 S4:6.0 S5:6.0 S6:6.0 S7:6.0 S8:6.0 S9:6.0 S10:6.0.
- Figure: `outputs/figure1_value_iteration.png`.

## Task 2. Policy iteration
- Converged after 6 policy-evaluation/improvement rounds.
- Final v_pi(x0)=30.387812; absolute difference from VI benchmark=3.202e-07.
- Final greedy portfolio at x0: total invested 60.0; S1:6.0 S2:6.0 S3:6.0 S4:6.0 S5:6.0 S6:6.0 S7:6.0 S8:6.0 S9:6.0 S10:6.0.
- Figure: `outputs/figure2_policy_iteration.png`.
- Table: `outputs/table1_policy_portfolios.csv`.

## Task 3. First-visit Monte Carlo control
- Training used one exploring-starts run and two on-policy epsilon-greedy runs with epsilon=0.05 and epsilon=0.15. Checkpoints were 50, 200, 1000, 5000, and 10000 episodes.
- exploring starts: gap changed from 23.138858 at n=50 to 2.939964 at n=10000; qhat_n(x0) changed from 3.205816 to 15.163173; final greedy x0 portfolio S1:6.0 S2:6.0 S3:6.0 S4:6.0 S5:6.0 S6:6.0 S7:6.0 S8:6.0 S9:6.0 S10:6.0.
- epsilon=0.05: gap changed from 23.717157 at n=50 to 4.115196 at n=10000; qhat_n(x0) changed from 7.125556 to 15.059546; final greedy x0 portfolio S6:4.0 S7:4.0 S8:4.0 S9:4.0 S10:4.0.
- epsilon=0.15: gap changed from 12.038487 at n=50 to 8.017134 at n=10000; qhat_n(x0) changed from 11.405376 to 13.392421; final greedy x0 portfolio S1:13.0 S2:7.0.
- Figure: `outputs/figure3_mc_control.png`.
- Table: `outputs/table2_mc_policy_tests.csv`.
- Checkpoint data: `outputs/table3_mc_checkpoints.csv`.

## Short discussion
Value iteration and policy iteration agree to numerical precision; policy iteration reaches the fixed point in far fewer outer rounds because each policy evaluation solves the linear Bellman equations exactly. MC control is much noisier: exploring starts covers the state-action space more evenly, while the epsilon-greedy runs depend strongly on epsilon. The larger epsilon explores more but keeps paying an exploration cost in the evaluated stochastic policy, so its value gap can remain larger even after many episodes.
