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


def terminal_mask(model: Model, y: np.ndarray | float) -> np.ndarray | bool:
    return (y < model.low) | (y >= model.high)


def feasible_action_indices(model: Model, wealth: float) -> np.ndarray:
    i = int(round((wealth - model.low) / 2.0))
    return np.flatnonzero(model.feasible[i])


def action_returns(model: Model, action: np.ndarray, wealth: float) -> np.ndarray:
    return wealth + model.market.returns @ action


def fmt_action(a: np.ndarray) -> str:
    nonzero = [(i + 1, x) for i, x in enumerate(a) if abs(x) > 1e-9]
    return " ".join(f"S{i}:{x:.1f}" for i, x in nonzero)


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


def main():
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    model = build_model()
    x0_i = int(np.where(model.grid == model.x0)[0][0])
    values, policy, vi_trace, deltas = value_iteration(model)

    plt.figure(figsize=(7, 4))
    plt.plot(np.arange(1, len(vi_trace) + 1), vi_trace)
    plt.xlabel("sweep k")
    plt.ylabel("v_k(x0)")
    plt.title("Task 1: Value iteration")
    plt.tight_layout()
    plt.savefig(out_dir / "figure1_value_iteration.png", dpi=180)
    plt.close()

    print(f"VI sweeps: {len(vi_trace)}, v*(x0)={values[x0_i]:.6f}")
    print(f"Final max-norm change: {deltas[-1]:.3e}")
    print(f"Greedy portfolio at x0: {fmt_action(model.actions[policy[x0_i]])}")


if __name__ == "__main__":
    main()
