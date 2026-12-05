from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from task1 import Model, build_model, feasible_action_indices, fmt_action, value_iteration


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


def main():
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    model = build_model()
    x0_i = int(np.where(model.grid == model.x0)[0][0])
    pi_values, pi_policy, pi_trace, pi_snapshots = policy_iteration(model)
    vi_values, vi_policy, _, _ = value_iteration(model)

    plt.figure(figsize=(7, 4))
    plt.plot(np.arange(1, len(pi_trace) + 1), pi_trace, marker="o")
    plt.xlabel("policy round j")
    plt.ylabel("v_pi_j(x0)")
    plt.title("Task 2: Policy iteration")
    plt.tight_layout()
    plt.savefig(out_dir / "figure2_policy_iteration.png", dpi=180)
    plt.close()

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

    print(f"PI rounds: {len(pi_trace)}, v_pi(x0)={pi_values[x0_i]:.6f}")
    print(f"Max VI/PI value difference: {np.max(np.abs(vi_values - pi_values)):.3e}")
    print(f"Greedy actions agree at {np.count_nonzero(vi_policy == pi_policy)}/{len(model.grid)} states")
    print(f"Greedy portfolio at x0: {fmt_action(model.actions[pi_policy[x0_i]])}")


if __name__ == "__main__":
    main()
