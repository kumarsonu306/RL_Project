# dyna_q_plus.py

import math
import random
from collections import defaultdict


class DynaQPlus:
    """Dyna-Q+ architecture with exploration bonus from Sutton (1990), Sections 5-6."""

    def __init__(self, actions, beta=0.5, gamma=0.9, epsilon=0.001, planning_steps=10, seed=None):
        self.actions = list(actions)
        self.beta = beta
        self.gamma = gamma
        self.epsilon = epsilon
        self.planning_steps = planning_steps
        self.rng = random.Random(seed) if seed is not None else random

        self.Q = defaultdict(lambda: {a: 0.0 for a in self.actions})
        self.model = {}  # (x, a) -> (y, r); untried actions default to (x, 0.0)
        self.last_tried = defaultdict(int)
        self.time_step = 0
        self.visited_states = []
        self.visited_set = set()

    def select_action(self, state):
        """Select action maximizing Q_{x,a} + epsilon * sqrt(n_{x,a}) (Footnote 4)."""
        scores = {}
        for a in self.actions:
            n_xa = self.time_step - self.last_tried[(state, a)]
            scores[a] = self.Q[state][a] + self.epsilon * math.sqrt(n_xa)
        max_score = max(scores.values())
        best_actions = [a for a, s in scores.items() if s == max_score]
        return self.rng.choice(best_actions)

    def _update_real(self, x, a, y, r):
        # State evaluation: e(y) = max_{a'} Q_{y,a'}
        e_y = max(self.Q[y].values())

        # Q-value update on real experience where n_{x,a} = 0 (Eq. 4 / Footnote 3):
        # Q_{x,a} <- Q_{x,a} + beta * (r + gamma * e(y) - Q_{x,a})
        self.Q[x][a] += self.beta * (r + self.gamma * e_y - self.Q[x][a])

    def _update_hypothetical(self, x, a, y, r, n_xa):
        # State evaluation: e(y) = max_{a'} Q_{y,a'}
        e_y = max(self.Q[y].values())

        # Q-value update with exploration bonus on hypothetical experience (Eq. 5):
        # Q_{x,a} <- Q_{x,a} + beta * (r + epsilon * sqrt(n_{x,a}) + gamma * e(y) - Q_{x,a})
        bonus = self.epsilon * math.sqrt(n_xa)
        self.Q[x][a] += self.beta * (r + bonus + self.gamma * e_y - self.Q[x][a])

    def plan(self):
        """Perform k hypothetical planning steps, including untried actions."""
        if not self.visited_states:
            return
        for _ in range(self.planning_steps):
            x = self.rng.choice(self.visited_states)
            a = self.rng.choice(self.actions)
            # Untried actions are assumed to give 0 reward and stay in state x
            y, r = self.model.get((x, a), (x, 0.0))
            n_xa = self.time_step - self.last_tried[(x, a)]
            self._update_hypothetical(x, a, y, r, n_xa)

    def step_env(self, env):
        """Take one real step in env, update Q-values, model, and recency, then plan."""
        x = env.state
        if x not in self.visited_set:
            self.visited_set.add(x)
            self.visited_states.append(x)

        a = self.select_action(x)
        y, r, done = env.step(a)

        self.time_step += 1
        self.last_tried[(x, a)] = self.time_step
        self.model[(x, a)] = (y, r)

        self._update_real(x, a, y, r)
        self.plan()

        return y, r, done