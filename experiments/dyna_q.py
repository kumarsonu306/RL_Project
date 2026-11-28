# dyna_q.py

import random
from collections import defaultdict


class DynaQ:
    """Dyna-Q (Dyna-Q-) architecture without exploration bonus from Sutton (1990), Sections 5-6."""

    def __init__(self, actions, beta=0.5, gamma=0.9, planning_steps=10, seed=None):
        self.actions = list(actions)
        self.beta = beta
        self.gamma = gamma
        self.planning_steps = planning_steps
        self.rng = random.Random(seed) if seed is not None else random

        self.Q = defaultdict(lambda: {a: 0.0 for a in self.actions})
        self.model = {}  # learned deterministic model: (x, a) -> (y, r)
        self.visited_states = []
        self.visited_set = set()

    def select_action(self, state):
        """Greedily select action with maximal Q_{x,a}, breaking ties randomly."""
        q_vals = self.Q[state]
        max_q = max(q_vals.values())
        best_actions = [a for a, q in q_vals.items() if q == max_q]
        return self.rng.choice(best_actions)

    def _update(self, x, a, y, r):
        # State evaluation: e(y) = max_{a'} Q_{y,a'}
        e_y = max(self.Q[y].values())

        # Q-value update (Eq. 4):
        # Q_{x,a} <- Q_{x,a} + beta * (r + gamma * e(y) - Q_{x,a})
        self.Q[x][a] += self.beta * (r + self.gamma * e_y - self.Q[x][a])

    def plan(self):
        """Perform k hypothetical planning steps with uniform random action selection."""
        if not self.visited_states:
            return
        for _ in range(self.planning_steps):
            x = self.rng.choice(self.visited_states)
            a = self.rng.choice(self.actions)
            if (x, a) in self.model:
                y, r = self.model[(x, a)]
                self._update(x, a, y, r)

    def step_env(self, env):
        """Take one real step in env, update Q-values and model, then plan."""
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