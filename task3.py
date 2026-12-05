from __future__ import annotations

from bisect import bisect_right
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from task1 import Model, build_model, feasible_action_indices, fmt_action, terminal_mask, utility, value_iteration
from task2 import policy_iteration


def simulate_episode(
    model: Model,
    policy_probs: np.ndarray,
    rng: np.random.Generator,
    start_state_i: int | None = None,
    start_action_i: int | None = None,
):
    if start_state_i is None:
        state_i = int(rng.integers(len(model.grid)))
    else:
        state_i = start_state_i

    grid = model.grid.tolist()
    action_cdf = np.cumsum(policy_probs, axis=1)
    action_cdf = (action_cdf / action_cdf[:, -1:]).tolist()
    # Each return vector has its joint probability under the independent binomial stocks.
    return_cdf = np.cumsum(model.market.probs).tolist()
    return_cdf[-1] = 1.0

    episode = []
    while True:
        if not episode and start_action_i is not None:
            action_i = start_action_i
        else:
            action_i = bisect_right(action_cdf[state_i], rng.random())

        ret_i = bisect_right(return_cdf, rng.random())
        ret = model.market.returns[ret_i]
        y = float(grid[state_i] + model.actions[action_i] @ ret)
        reward = float(utility(model, y))
        episode.append((state_i, action_i, reward))

        if terminal_mask(model, y):
            return episode, y < model.low, y >= model.high
        state_i = bisect_right(grid, y) - 1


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
    q_mean = np.zeros(model.feasible.shape)
    q_count = np.zeros(model.feasible.shape, dtype=int)
    # np.argmax breaks ties by the first feasible action in menu order.
    greedy = np.argmax(model.feasible, axis=1)
    if kind == "exploring_starts":
        policy_probs = deterministic_probs_from_policy(model, greedy)
    else:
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
                policy_probs,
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
            q_count[s, a] += 1
            q_mean[s, a] += (discounted[t] - q_mean[s, a]) / q_count[s, a]

        for s in visited_states:
            feasible = feasible_action_indices(model, model.grid[s])
            greedy[s] = feasible[np.argmax(q_mean[s, feasible])]

        if kind == "exploring_starts":
            policy_probs = deterministic_probs_from_policy(model, greedy)
        else:
            policy_probs = epsilon_greedy_probs(model, greedy, epsilon)

        if n in checkpoints:
            frozen_v = evaluate_frozen_policy(model, policy_probs)
            out.append(
                {
                    "episode": n,
                    "value_x0": float(frozen_v[x0_i]),
                    "greedy_action_x0": int(greedy[x0_i]),
                    "q_x0": float(q_mean[x0_i, greedy[x0_i]]),
                }
            )

    return greedy, policy_probs, out


def simulate_policy_exits(model: Model, probs: np.ndarray, seed: int, episodes: int = 5_000):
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


def main():
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    model = build_model()
    x0_i = int(np.where(model.grid == model.x0)[0][0])
    pi_values, _, _, _ = policy_iteration(model)
    _, vi_policy, _, _ = value_iteration(model)

    checkpoints = [50, 200, 1_000, 5_000, 10_000]
    mc_es_greedy, mc_es_probs, mc_es = mc_control(model, "exploring_starts", 10_000, 0.0, 7, checkpoints)
    mc_e05_greedy, mc_e05_probs, mc_e05 = mc_control(model, "epsilon_greedy", 10_000, 0.05, 11, checkpoints)
    _, _, mc_e15 = mc_control(model, "epsilon_greedy", 10_000, 0.15, 13, checkpoints)

    v_star = pi_values[x0_i]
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
                f"{label},{r['episode']},{r['value_x0']:.6f},{v_star - r['value_x0']:.6f},{r['q_x0']:.6f},{fmt_action(model.actions[r['greedy_action_x0']])}"
            )
    (out_dir / "table3_mc_checkpoints.csv").write_text("\n".join(mc_checkpoint_lines), encoding="utf-8")

    table2 = []
    for label, probs, greedy in [
        ("exploring_starts", mc_es_probs, mc_es_greedy),
        ("epsilon_0.05", mc_e05_probs, mc_e05_greedy),
    ]:
        low, high, mean_len = simulate_policy_exits(model, probs, seed=101, episodes=2_000)
        table2.append((label, low, high, mean_len, fmt_action(model.actions[greedy[x0_i]])))
    table2_lines = ["policy,lower_exit_frac,upper_exit_frac,mean_weeks_to_exit,greedy_portfolio_x0"]
    table2_lines += [f"{r[0]},{r[1]:.4f},{r[2]:.4f},{r[3]:.2f},{r[4]}" for r in table2]
    (out_dir / "table2_mc_policy_tests.csv").write_text("\n".join(table2_lines), encoding="utf-8")

    print(f"PI benchmark at x0: {v_star:.6f}")
    for label, rows in [
        ("exploring starts", mc_es), ("epsilon=0.05", mc_e05), ("epsilon=0.15", mc_e15)
    ]:
        print(f"{label} final gap: {v_star - rows[-1]['value_x0']:.6f}")
    for label, low, high, mean_len, _ in table2:
        print(f"{label}: lower={low:.4f}, upper={high:.4f}, mean weeks={mean_len:.2f}")


if __name__ == "__main__":
    main()
