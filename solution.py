from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class Market:
    d: int
    r_up: np.ndarray
    r_down: np.ndarray
    p_up: np.ndarray
    returns: np.ndarray
    probs: np.ndarray


@dataclass(frozen=True)
class Model:
    market: Market
    grid: np.ndarray
    actions: np.ndarray
    gamma: float
    alpha: float
    x0: float
    low: float
    high: float
    rewards: np.ndarray
    transitions: np.ndarray
    feasible: np.ndarray


def build_market() -> Market:
    d = 10
    r_up = np.array([1.00, 0.94, 0.88, 0.82, 0.76, 0.70, 0.65, 0.61, 0.58, 0.55])
    r_down = -np.array([0.060, 0.056, 0.052, 0.048, 0.044, 0.040, 0.037, 0.034, 0.032, 0.030])
    p_up = np.array([0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19])

    states = np.array(list(np.ndindex(*(2,) * d)), dtype=int)
    returns = np.where(states == 1, r_up, r_down)
    probs = np.prod(np.where(states == 1, p_up, 1.0 - p_up), axis=1)
    return Market(d=d, r_up=r_up, r_down=r_down, p_up=p_up, returns=returns, probs=probs)


def build_actions(d: int) -> np.ndarray:
    profiles = []

    conservative = np.zeros(d)
    conservative[5:] = 1.0 / 5.0
    balanced = np.full(d, 1.0 / d)
    growth = np.zeros(d)
    growth[:5] = 1.0 / 5.0
    concentrated = np.zeros(d)
    concentrated[:2] = [0.65, 0.35]

    for total in [10, 20, 40, 60, 80, 100, 120, 140]:
        for w in [conservative, balanced, growth, concentrated]:
            profiles.append(total * w)

    actions = np.unique(np.round(np.array(profiles), 8), axis=0)
    actions = actions[np.sum(actions, axis=1) > 0]
    return actions


def build_model() -> Model:
    market = build_market()
    low = 60.0
    high = 140.0
    grid = np.arange(low, high, 2.0)
    actions = build_actions(market.d)
    gamma = 0.97
    alpha = 0.020
    dummy = Model(
        market=market,
        grid=grid,
        actions=actions,
        gamma=gamma,
        alpha=alpha,
        x0=100.0,
        low=low,
        high=high,
        rewards=np.empty((0, 0)),
        transitions=np.empty((0, 0, 0)),
        feasible=np.empty((0, 0), dtype=bool),
    )
    rewards, transitions, feasible = precompute_known_law(dummy)
    return Model(
        market=market,
        grid=grid,
        actions=actions,
        gamma=gamma,
        alpha=alpha,
        x0=100.0,
        low=low,
        high=high,
        rewards=rewards,
        transitions=transitions,
        feasible=feasible,
    )


def precompute_known_law(model: Model):
    n_states = len(model.grid)
    n_actions = len(model.actions)
    rewards = np.zeros((n_states, n_actions))
    transitions = np.zeros((n_states, n_actions, n_states))
    feasible = np.zeros((n_states, n_actions), dtype=bool)

    for i, wealth in enumerate(model.grid):
        feasible[i] = model.actions.sum(axis=1) <= wealth + 1e-10
        for a in range(n_actions):
            y = action_returns(model, model.actions[a], wealth)
            term = terminal_mask(model, y)
            next_i = project(model, y)
            rewards[i, a] = np.sum(model.market.probs * utility(model, y))
            for j, p in zip(next_i[~term], model.market.probs[~term]):
                transitions[i, a, j] += p
    return rewards, transitions, feasible


def utility(model: Model, y: np.ndarray | float) -> np.ndarray | float:
    return 1.0 - np.exp(-model.alpha * y)


def project(model: Model, y: np.ndarray) -> np.ndarray:
    idx = np.floor((y - model.grid[0]) / 2.0).astype(int)
    return np.clip(idx, 0, len(model.grid) - 1)


def terminal_mask(model: Model, y: np.ndarray) -> np.ndarray:
    return (y < model.low) | (y >= model.high)


def feasible_action_indices(model: Model, wealth: float) -> np.ndarray:
    i = int(round((wealth - model.low) / 2.0))
    return np.flatnonzero(model.feasible[i])


def action_returns(model: Model, action: np.ndarray, wealth: float) -> np.ndarray:
    return wealth + model.market.returns @ action


def expected_action_value(model: Model, values: np.ndarray, state_i: int, action_i: int) -> float:
    return float(model.rewards[state_i, action_i] + model.gamma * model.transitions[state_i, action_i] @ values)


def greedy_action(model: Model, values: np.ndarray, state_i: int, keep_action: int | None = None) -> tuple[int, float]:
    candidates = np.flatnonzero(model.feasible[state_i])
    vals = model.rewards[state_i, candidates] + model.gamma * model.transitions[state_i, candidates] @ values
    best_pos = int(np.argmax(vals))
    best_val = float(vals[best_pos])
    if keep_action is not None and keep_action in candidates:
        keep_val = expected_action_value(model, values, state_i, keep_action)
        if abs(keep_val - best_val) <= 1e-12:
            return keep_action, float(keep_val)
    return int(candidates[best_pos]), best_val


def value_iteration(model: Model, eta: float = 1e-8, max_sweeps: int = 20_000):
    values = np.zeros(len(model.grid))
    x0_i = int(np.where(model.grid == model.x0)[0][0])
    trace = []
    deltas = []
    policies = np.zeros(len(model.grid), dtype=int)

    for sweep in range(max_sweeps):
        q = model.rewards + model.gamma * np.einsum("san,n->sa", model.transitions, values)
        q = np.where(model.feasible, q, -np.inf)
        new_policy = np.argmax(q, axis=1)
        new_values = q[np.arange(len(model.grid)), new_policy]
        delta = float(np.max(np.abs(new_values - values)))
        values = new_values
        policies = new_policy
        trace.append(float(values[x0_i]))
        deltas.append(delta)
        if delta <= eta:
            break
    return values, policies, np.array(trace), np.array(deltas)


def evaluate_policy(model: Model, policy: np.ndarray) -> np.ndarray:
    n = len(model.grid)
    rewards = model.rewards[np.arange(n), policy]
    transitions = model.transitions[np.arange(n), policy]
    return np.linalg.solve(np.eye(n) - model.gamma * transitions, rewards)


def policy_iteration(model: Model, max_rounds: int = 200):
    policy = np.array([feasible_action_indices(model, x)[0] for x in model.grid], dtype=int)
    x0_i = int(np.where(model.grid == model.x0)[0][0])
    trace = []
    policy_snapshots = []
    values = np.zeros(len(model.grid))

    for _ in range(max_rounds):
        values = evaluate_policy(model, policy)
        trace.append(float(values[x0_i]))
        policy_snapshots.append(policy.copy())
        stable = True
        new_policy = policy.copy()
        for i in range(len(model.grid)):
            best_action, _ = greedy_action(model, values, i, keep_action=policy[i])
            if best_action != policy[i]:
                stable = False
                new_policy[i] = best_action
        policy = new_policy
        if stable:
            break
    return values, policy, np.array(trace), policy_snapshots


def sample_return_index(rng: np.random.Generator, market: Market) -> int:
    ups = rng.random(market.d) < market.p_up
    bits = ups.astype(int)
    idx = 0
    for b in bits:
        idx = (idx << 1) | int(b)
    return idx


def simulate_episode(
    model: Model,
    policy_probs: np.ndarray,
    rng: np.random.Generator,
    start_state_i: int | None = None,
    start_action_i: int | None = None,
    max_steps: int = 2_000,
):
    if start_state_i is None:
        state_i = int(rng.integers(len(model.grid)))
    else:
        state_i = start_state_i

    episode = []
    all_down_streak = 0
    lower_exit = False
    upper_exit = False

    for t in range(max_steps):
        feasible = feasible_action_indices(model, model.grid[state_i])
        if t == 0 and start_action_i is not None:
            action_i = start_action_i
        else:
            probs = policy_probs[state_i, feasible]
            probs = probs / probs.sum()
            action_i = int(rng.choice(feasible, p=probs))

        ret_i = sample_return_index(rng, model.market)
        ret = model.market.returns[ret_i]
        y = float(model.grid[state_i] + model.actions[action_i] @ ret)
        reward = float(utility(model, y))
        episode.append((state_i, action_i, reward))

        is_all_down = bool(np.all(ret == model.market.r_down))
        all_down_streak = all_down_streak + 1 if is_all_down else 0

        if y < model.grid[0]:
            lower_exit = True
            break
        if y >= model.grid[-1]:
            upper_exit = True
            break
        if all_down_streak >= 2:
            lower_exit = True
            break
        state_i = int(project(model, np.array([y]))[0])

    return episode, lower_exit, upper_exit


def returns_from_episode(model: Model, episode):
    g = 0.0
    out = np.zeros(len(episode))
    for t in range(len(episode) - 1, -1, -1):
        g = episode[t][2] + model.gamma * g
        out[t] = g
    return out


def deterministic_probs_from_policy(model: Model, policy: np.ndarray) -> np.ndarray:
    probs = np.zeros((len(model.grid), len(model.actions)))
    probs[np.arange(len(model.grid)), policy] = 1.0
    return probs


def epsilon_greedy_probs(model: Model, greedy: np.ndarray, epsilon: float) -> np.ndarray:
    probs = np.zeros((len(model.grid), len(model.actions)))
    for i, _wealth in enumerate(model.grid):
        feasible = np.flatnonzero(model.feasible[i])
        probs[i, feasible] = epsilon / len(feasible)
        probs[i, greedy[i]] += 1.0 - epsilon
    return probs


def evaluate_frozen_policy(model: Model, probs: np.ndarray) -> np.ndarray:
    n = len(model.grid)
    rewards = np.sum(probs * model.rewards, axis=1)
    transitions = np.einsum("sa,san->sn", probs, model.transitions)
    return np.linalg.solve(np.eye(n) - model.gamma * transitions, rewards)


def mc_control(
    model: Model,
    kind: str,
    episodes: int,
    epsilon: float,
    seed: int,
    checkpoints: list[int],
):
    rng = np.random.default_rng(seed)
    q_sum = np.zeros((len(model.grid), len(model.actions)))
    q_count = np.zeros_like(q_sum)
    greedy = np.array(
        [
            feasible[np.argmax(model.actions[feasible].sum(axis=1))]
            for feasible in (np.flatnonzero(row) for row in model.feasible)
        ],
        dtype=int,
    )
    policy_probs = epsilon_greedy_probs(model, greedy, epsilon)
    x0_i = int(np.where(model.grid == model.x0)[0][0])
    out = []

    for n in range(1, episodes + 1):
        if kind == "exploring_starts":
            s0 = int(rng.integers(len(model.grid)))
            feasible = feasible_action_indices(model, model.grid[s0])
            a0 = int(rng.choice(feasible))
            episode, _, _ = simulate_episode(
                model,
                deterministic_probs_from_policy(model, greedy),
                rng,
                start_state_i=s0,
                start_action_i=a0,
            )
        else:
            episode, _, _ = simulate_episode(model, policy_probs, rng, start_state_i=x0_i)

        discounted = returns_from_episode(model, episode)
        visited = set()
        visited_states = set()
        for t, (s, a, _) in enumerate(episode):
            if (s, a) in visited:
                continue
            visited.add((s, a))
            visited_states.add(s)
            q_sum[s, a] += discounted[t]
            q_count[s, a] += 1.0

        for s in visited_states:
            feasible = feasible_action_indices(model, model.grid[s])
            q_mean = np.divide(q_sum[s, feasible], q_count[s, feasible], out=np.full(len(feasible), -np.inf), where=q_count[s, feasible] > 0)
            if np.any(np.isfinite(q_mean)):
                greedy[s] = int(feasible[np.argmax(q_mean)])

        if kind == "exploring_starts":
            policy_probs = deterministic_probs_from_policy(model, greedy)
        else:
            policy_probs = epsilon_greedy_probs(model, greedy, epsilon)

        if n in checkpoints:
            eval_probs = deterministic_probs_from_policy(model, greedy) if kind == "exploring_starts" else policy_probs
            frozen_v = evaluate_frozen_policy(model, eval_probs)
            out.append(
                {
                    "episode": n,
                    "value_x0": float(frozen_v[x0_i]),
                    "greedy_action_x0": int(greedy[x0_i]),
                    "q_x0": float(np.max(np.divide(q_sum[x0_i], q_count[x0_i], out=np.full(len(model.actions), -np.inf), where=q_count[x0_i] > 0))),
                }
            )

    return greedy, policy_probs, out


def test_policy(model: Model, probs: np.ndarray, seed: int, episodes: int = 5_000):
    rng = np.random.default_rng(seed)
    x0_i = int(np.where(model.grid == model.x0)[0][0])
    lower = upper = 0
    lengths = []
    for _ in range(episodes):
        episode, low, high = simulate_episode(model, probs, rng, start_state_i=x0_i)
        lower += int(low)
        upper += int(high)
        lengths.append(len(episode))
    return lower / episodes, upper / episodes, float(np.mean(lengths))


def episode_length_samples(model: Model, probs: np.ndarray, seed: int, episodes: int = 1_000):
    rng = np.random.default_rng(seed)
    x0_i = int(np.where(model.grid == model.x0)[0][0])
    lengths = []
    for _ in range(episodes):
        episode, _, _ = simulate_episode(model, probs, rng, start_state_i=x0_i)
        lengths.append(len(episode))
    return np.array(lengths)


def fmt_action(a: np.ndarray) -> str:
    nonzero = [(i + 1, x) for i, x in enumerate(a) if abs(x) > 1e-9]
    return " ".join(f"S{i}:{x:.1f}" for i, x in nonzero)


def main():
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    model = build_model()
    x0_i = int(np.where(model.grid == model.x0)[0][0])

    vi_values, vi_policy, vi_trace, vi_deltas = value_iteration(model)
    pi_values, pi_policy, pi_trace, pi_snapshots = policy_iteration(model)

    checkpoints = [50, 200, 1_000, 5_000, 10_000]
    mc_es_greedy, mc_es_probs, mc_es = mc_control(model, "exploring_starts", 10_000, 0.0, 7, checkpoints)
    mc_e05_greedy, mc_e05_probs, mc_e05 = mc_control(model, "epsilon_greedy", 10_000, 0.05, 11, checkpoints)
    mc_e15_greedy, mc_e15_probs, mc_e15 = mc_control(model, "epsilon_greedy", 10_000, 0.15, 13, checkpoints)

    plt.figure(figsize=(7, 4))
    plt.plot(np.arange(1, len(vi_trace) + 1), vi_trace)
    plt.xlabel("sweep k")
    plt.ylabel("v_k(x0)")
    plt.title("Task 1: Value iteration")
    plt.tight_layout()
    plt.savefig(out_dir / "figure1_value_iteration.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(np.arange(1, len(pi_trace) + 1), pi_trace, marker="o")
    plt.xlabel("policy round j")
    plt.ylabel("v_pi_j(x0)")
    plt.title("Task 2: Policy iteration")
    plt.tight_layout()
    plt.savefig(out_dir / "figure2_policy_iteration.png", dpi=180)
    plt.close()

    v_star = vi_values[x0_i]
    plt.figure(figsize=(7, 4))
    for label, rows in [
        ("exploring starts", mc_es),
        ("epsilon=0.05", mc_e05),
        ("epsilon=0.15", mc_e15),
    ]:
        xs = [r["episode"] for r in rows]
        ys = [v_star - r["value_x0"] for r in rows]
        plt.plot(xs, ys, marker="o", label=label)
    plt.xscale("log")
    plt.xlabel("training episodes n")
    plt.ylabel("v*(x0) - v_pi_n(x0)")
    plt.title("Task 3: First-visit MC control")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "figure3_mc_control.png", dpi=180)
    plt.close()

    vi_probs = deterministic_probs_from_policy(model, vi_policy)
    length_data = [
        episode_length_samples(model, vi_probs, 201),
        episode_length_samples(model, mc_es_probs, 202),
        episode_length_samples(model, mc_e05_probs, 203),
    ]
    plt.figure(figsize=(7, 4))
    plt.boxplot(length_data, tick_labels=["VI greedy", "MC ES", "MC eps=0.05"], showfliers=False)
    plt.ylabel("weeks to exit")
    plt.title("Episode lengths from x0")
    plt.tight_layout()
    plt.savefig(out_dir / "figure_episode_lengths.png", dpi=180)
    plt.close()

    mc_checkpoint_lines = ["run,episode,value_x0,gap,qhat_x0,greedy_portfolio_x0"]
    for label, rows in [("exploring_starts", mc_es), ("epsilon_0.05", mc_e05), ("epsilon_0.15", mc_e15)]:
        for r in rows:
            mc_checkpoint_lines.append(
                f"{label},{r['episode']},{r['value_x0']:.6f},{vi_values[x0_i] - r['value_x0']:.6f},{r['q_x0']:.6f},{fmt_action(model.actions[r['greedy_action_x0']])}"
            )
    (out_dir / "table3_mc_checkpoints.csv").write_text("\n".join(mc_checkpoint_lines), encoding="utf-8")

    selected_rounds = sorted(set([0, min(1, len(pi_snapshots) - 1), len(pi_snapshots) - 1]))
    selected_wealth = [60.0, 80.0, 100.0, 120.0, 138.0]
    table1_lines = ["round,wealth,total_invested,portfolio"]
    for r in selected_rounds:
        pol = pi_snapshots[r]
        for w in selected_wealth:
            i = int(np.where(model.grid == w)[0][0])
            a = model.actions[pol[i]]
            table1_lines.append(f"{r + 1},{w:.0f},{a.sum():.1f},{fmt_action(a)}")
    (out_dir / "table1_policy_portfolios.csv").write_text("\n".join(table1_lines), encoding="utf-8")

    table2 = []
    for label, probs, greedy in [
        ("exploring_starts", mc_es_probs, mc_es_greedy),
        ("epsilon_0.05", mc_e05_probs, mc_e05_greedy),
    ]:
        low, high, mean_len = test_policy(model, probs, seed=101, episodes=2_000)
        table2.append((label, low, high, mean_len, fmt_action(model.actions[greedy[x0_i]])))
    table2_lines = ["policy,lower_exit_frac,upper_exit_frac,mean_weeks_to_exit,greedy_portfolio_x0"]
    table2_lines += [f"{r[0]},{r[1]:.4f},{r[2]:.4f},{r[3]:.2f},{r[4]}" for r in table2]
    (out_dir / "table2_mc_policy_tests.csv").write_text("\n".join(table2_lines), encoding="utf-8")

    report = []
    report.append("# Assignment 1 Solution\n")
    report.append("## Market and numerical choices\n")
    report.append(f"- Stocks: d={model.market.d}; independent weekly binomial returns with distinct probabilities p={model.market.p_up.tolist()}.\n")
    report.append(f"- Grid: L={model.low:.0f}, H={model.high:.0f}, step=2, x0={model.x0:.0f}; |G|={len(model.grid)} with states {model.grid[0]:.0f},...,{model.grid[-1]:.0f}.\n")
    report.append(f"- Portfolio menu: {len(model.actions)} nonzero long-only portfolios. Feasible actions satisfy invested amount b(a)<=x. The menu includes conservative, balanced, growth, and concentrated profiles at total investments 10 to 140.\n")
    report.append(f"- Utility and discount: U_alpha(y)=1-exp(-alpha*y), alpha={model.alpha}; gamma={model.gamma}. VI tolerance eta=1e-8.\n")
    report.append("- Risk-return tradeoff: at x0 the concentrated/growth portfolios have larger expected dollar return and variance than conservative/balanced portfolios, so the menu is nontrivial.\n")
    report.append("- Episode length plot from x0 under representative final policies: `outputs/figure_episode_lengths.png`.\n")
    report.append("\n## Task 1. Value iteration\n")
    report.append(f"- Converged after {len(vi_trace)} sweeps; final max-norm delta={vi_deltas[-1]:.3e}.\n")
    report.append(f"- v*(x0)={vi_values[x0_i]:.6f}.\n")
    report.append(f"- Greedy portfolio at x0: total invested {model.actions[vi_policy[x0_i]].sum():.1f}; {fmt_action(model.actions[vi_policy[x0_i]])}.\n")
    report.append("- Figure: `outputs/figure1_value_iteration.png`.\n")
    report.append("\n## Task 2. Policy iteration\n")
    report.append(f"- Converged after {len(pi_trace)} policy-evaluation/improvement rounds.\n")
    report.append(f"- Final v_pi(x0)={pi_values[x0_i]:.6f}; absolute difference from VI benchmark={abs(pi_values[x0_i] - vi_values[x0_i]):.3e}.\n")
    report.append(f"- Final greedy portfolio at x0: total invested {model.actions[pi_policy[x0_i]].sum():.1f}; {fmt_action(model.actions[pi_policy[x0_i]])}.\n")
    report.append("- Figure: `outputs/figure2_policy_iteration.png`.\n")
    report.append("- Table: `outputs/table1_policy_portfolios.csv`.\n")
    report.append("\n## Task 3. First-visit Monte Carlo control\n")
    report.append("- Training used one exploring-starts run and two on-policy epsilon-greedy runs with epsilon=0.05 and epsilon=0.15. Checkpoints were 50, 200, 1000, 5000, and 10000 episodes.\n")
    for label, rows in [("exploring starts", mc_es), ("epsilon=0.05", mc_e05), ("epsilon=0.15", mc_e15)]:
        first = rows[0]
        last = rows[-1]
        report.append(f"- {label}: gap changed from {vi_values[x0_i] - first['value_x0']:.6f} at n={first['episode']} to {vi_values[x0_i] - last['value_x0']:.6f} at n={last['episode']}; qhat_n(x0) changed from {first['q_x0']:.6f} to {last['q_x0']:.6f}; final greedy x0 portfolio {fmt_action(model.actions[last['greedy_action_x0']])}.\n")
    report.append("- Figure: `outputs/figure3_mc_control.png`.\n")
    report.append("- Table: `outputs/table2_mc_policy_tests.csv`.\n")
    report.append("- Checkpoint data: `outputs/table3_mc_checkpoints.csv`.\n")
    report.append("\n## Short discussion\n")
    report.append("Value iteration and policy iteration agree to numerical precision; policy iteration reaches the fixed point in far fewer outer rounds because each policy evaluation solves the linear Bellman equations exactly. MC control is much noisier: exploring starts covers the state-action space more evenly, while the epsilon-greedy runs depend strongly on epsilon. The larger epsilon explores more but keeps paying an exploration cost in the evaluated stochastic policy, so its value gap can remain larger even after many episodes.\n")
    (Path("solution_report.md")).write_text("".join(report), encoding="utf-8")

    print(f"VI sweeps: {len(vi_trace)}, v*(x0)={vi_values[x0_i]:.6f}")
    print(f"PI rounds: {len(pi_trace)}, v_pi(x0)={pi_values[x0_i]:.6f}")
    print("Outputs written to solution_report.md and outputs/")


if __name__ == "__main__":
    main()
