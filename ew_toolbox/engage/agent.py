"""Jamming policies for the engagement model: fixed ones, a rule of thumb, and one learned by Q-learning.

A policy is a function of what the aircraft's warning receiver reports (one of 27 states: how many
radars track it, how many searching radars it is in range of, and how the nearest threat's range
compares with the two burn-through ranges) that returns "silent", "barrage" or "spot".

:class:`QAgent` learns such a policy from scratch with tabular Q-learning (Watkins, 1989): it
flies randomly drawn scenarios, tries actions, and keeps a running estimate of the long-run cost
of each action in each state. With 27 states and 3 actions the whole policy is a table of 81
numbers, small enough to read (:meth:`QAgent.table_lines`).

Reference: R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed.,
section 6.5.
"""

from __future__ import annotations

import numpy as np

from .model import ACTIONS, BARRAGE, N_OBS, SILENT, SPOT, Engagement, Jammer, Radar, Scenario, describe_obs


def always(action: int):
    def policy(obs: int, step: int) -> int:
        return action
    policy.__name__ = f"always {ACTIONS[action]}"
    return policy


def rule_of_thumb(obs: int, step: int) -> int:
    """Stay silent until tracked; spot-jam a single tracker; barrage two, if both are beyond burn-through."""
    tracking, zone = obs // 9, obs % 3
    if tracking == 0 or zone == 0:
        return SILENT
    if tracking == 1:
        return SPOT
    return BARRAGE if zone == 2 else SPOT


def demo_scenario() -> Scenario:
    """Three radars and a west-to-east flight that passes 12 km from the middle one."""
    radars = [Radar("A", (-75.0, 30.0), freq_hz=2.9e9, phase=0.10), Radar("B", (0.0, -12.0), freq_hz=3.1e9, phase=0.45),
              Radar("C", (70.0, 26.0), freq_hz=3.3e9, phase=0.80)]
    return Scenario(radars, [(-200.0, 8.0), (-40.0, 0.0), (40.0, -4.0), (200.0, 4.0)])


def random_scenario(rng) -> Scenario:
    """Three radars scattered over 180 x 80 km, at least 50 km apart, and a 400 km flight across them."""
    spots: list = []
    while len(spots) < 3:
        p = np.array([rng.uniform(-90, 90), rng.uniform(-40, 40)])
        if all(np.hypot(*(p - q)) >= 50.0 for q in spots):
            spots.append(p)
    radars = [Radar("ABC"[i], tuple(p), freq_hz=(2.9 + 0.2 * i) * 1e9, phase=float(rng.random())) for i, p in enumerate(spots)]
    return Scenario(radars, [(-200.0, rng.uniform(-25, 25)), (0.0, rng.uniform(-20, 20)), (200.0, rng.uniform(-25, 25))])


def evaluate(policy, scenarios, seeds=(0,)) -> float:
    """Mean cost of a policy per flight over the given scenarios and random seeds."""
    return float(np.mean([Engagement(sc).run(policy, seed).total for sc in scenarios for seed in seeds]))


def test_set(n: int = 20, seed: int = 1000) -> list:
    rng = np.random.default_rng(seed)
    return [random_scenario(rng) for _ in range(n)]


class QAgent:
    """Tabular Q-learning over the warning receiver's 27 states."""

    def __init__(self, alpha: float = 0.2, gamma: float = 0.95, seed: int = 0, alpha_min: float = 0.005):
        self.q = np.zeros((N_OBS, len(ACTIONS)))
        self.visits = np.zeros((N_OBS, len(ACTIONS)), int)
        self.alpha, self.gamma, self.alpha_min = alpha, gamma, alpha_min
        self.rng = np.random.default_rng(seed)
        self.epsilon = 0.0

    def policy(self, obs: int, step: int = 0) -> int:
        """The learned policy: the action with the best value. States never visited stay silent."""
        return int(np.argmax(self.q[obs])) if self.visits[obs].any() else SILENT

    def _explore(self, obs: int, step: int) -> int:
        return int(self.rng.integers(len(ACTIONS))) if self.rng.random() < self.epsilon else int(np.argmax(self.q[obs]))

    def _learn(self, obs: int, action: int, reward: float, nxt: int, done: bool) -> None:
        target = reward + (0.0 if done else self.gamma * self.q[nxt].max())
        self.visits[obs, action] += 1
        rate = max(self.alpha_min, self.alpha / (1.0 + self.visits[obs, action] / 200.0))
        self.q[obs, action] += rate * (target - self.q[obs, action])

    def train(self, episodes: int = 300, eps_start: float = 0.4, eps_end: float = 0.02) -> np.ndarray:
        """Fly ``episodes`` random scenarios, exploring less as it goes. Returns the cost of each flight."""
        costs = np.zeros(episodes)
        for ep in range(episodes):
            self.epsilon = eps_start + (eps_end - eps_start) * ep / max(episodes - 1, 1)
            eng = Engagement(random_scenario(self.rng))
            costs[ep] = eng.run(self._explore, int(self.rng.integers(2 ** 31)), self._learn).total
        self.epsilon = 0.0
        return costs

    def table_lines(self) -> list[str]:
        """The learned policy, one line per state the agent met."""
        out = []
        for s in range(N_OBS):
            if self.visits[s].sum() >= 20:
                out.append(f"  {describe_obs(s):104s} -> {ACTIONS[self.policy(s)]}")
        return out


__all__ = ["QAgent", "always", "rule_of_thumb", "demo_scenario", "random_scenario", "evaluate", "test_set", "Jammer", "Radar"]
