# dyna_pi.py

import math
import random
from collections import defaultdict


class DynaPI:
    """Dyna-PI architecture from Sutton (1990), Sections 2-3."""

    def __init__(self, actions, beta=0.1, gamma=0.9, alpha=10.0, planning_steps=10, seed=None):
        self.actions = list(actions)
        self.beta = beta
        self.gamma = gamma
        self.alpha = alpha
        self.planning_steps = planning_steps
        self.rng = random.Random(seed) if seed is not None else random

        self.e = defaultdict(float)  # evaluation function e(x)
        self.w = defaultdict(lambda: {a: 0.0 for a in self.actions})  # policy preferences w_xa
        self.model = {}  # learned deterministic model: (x, a) -> (y, r)
        self.visited_states = []
        self.visited_set = set()

    def action_probabilities(self, state):
        """Boltzmann distribution: P(a|x) = exp(w_xa) / sum_j exp(w_xj)."""
        prefs = self.w[state]
        max_w = max(prefs.values())  # subtract max for numerical stability (e.g. alpha=1000)
        exp_w = {a: math.exp(prefs[a] - max_w) for a in self.actions}
        total = sum(exp_w.values())
        return {a: exp_w[a] / total for a in self.actions}

    def select_action(self, state):
        """Sample an action stochastically using the Boltzmann policy."""
        probs = self.action_probabilities(state)
        r = self.rng.random()
        cumulative = 0.0
        for a in self.actions:
            cumulative += probs[a]
            if r <= cumulative:
                return a
        return self.actions[-1]

    def _update(self, x, a, y, r):
        # TD error: delta = r + gamma * e(y) - e(x)
        td_error = r + self.gamma * self.e[y] - self.e[x]

        # Evaluation function update (Step 6):
        # e(x) <- e(x) + beta * (r + gamma * e(y) - e(x))
        self.e[x] += self.beta * td_error

        # Policy update (Step 7):
        # w_{x,a} <- w_{x,a} + alpha * (r + gamma * e(y) - e(x)) (this is the same naming used in paper)
        self.w[x][a] += self.alpha * td_error

    def plan(self):
        """Perform k hypothetical planning steps using the learned model."""
        if not self.visited_states:
            return
        for _ in range(self.planning_steps):
            x = self.rng.choice(self.visited_states)
            a = self.select_action(x)
            if (x, a) in self.model:
                y, r = self.model[(x, a)]
                self._update(x, a, y, r)

    def step_env(self, env):
        """Take one real step in env, update model/policy/values, then plan."""
        x = env.state
        if x not in self.visited_set:
            self.visited_set.add(x)
            self.visited_states.append(x)

        a = self.select_action(x)
        y, r, done = env.step(a)

        self.model[(x, a)] = (y, r)
        self._update(x, a, y, r)
        self.plan()

        return y, r, done