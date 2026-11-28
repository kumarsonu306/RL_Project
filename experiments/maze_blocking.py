# maze_blocking.py

class BlockingMaze:
    """6x9 blocking maze from Sutton (1990), Section 6 / Figure 5."""

    UP, DOWN, RIGHT, LEFT = 0, 1, 2, 3
    ACTIONS = [UP, DOWN, RIGHT, LEFT]
    ACTION_DELTAS = {
        UP: (-1, 0),
        DOWN: (1, 0),
        RIGHT: (0, 1),
        LEFT: (0, -1),
    }

    def __init__(self):
        self.rows = 6
        self.cols = 9
        self.start = (5, 3)
        self.goal = (0, 8)

        # Phase 1: short path open on the right (col 8)
        self.initial_walls = {(3, c) for c in range(0, 8)}
        # Phase 2: short path blocked, longer path open on the left (col 0)
        self.blocked_walls = {(3, c) for c in range(1, 9)}

        self.walls = set(self.initial_walls)
        self.states = self._valid_states()
        self.state = self.start

    def _valid_states(self):
        return [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in self.walls and (r, c) != self.goal
        ]

    def switch_to_blocked(self):
        """Block the right path and open the left path mid-run."""
        self.walls = set(self.blocked_walls)
        self.states = self._valid_states()

    def reset(self, restore_initial=True):
        """Reset agent to start (and optionally restore the initial maze)."""
        if restore_initial:
            self.walls = set(self.initial_walls)
            self.states = self._valid_states()
        self.state = self.start
        return self.state

    def transition(self, state, action):
        """Pure transition function: returns (next_state, reward, done)."""
        dr, dc = self.ACTION_DELTAS[action]
        nr, nc = state[0] + dr, state[1] + dc

        if not (0 <= nr < self.rows and 0 <= nc < self.cols) or (nr, nc) in self.walls:
            return state, 0.0, False

        if (nr, nc) == self.goal:
            return self.start, 1.0, True

        return (nr, nc), 0.0, False

    def step(self, action):
        """Advance the environment by one step from the current state."""
        next_state, reward, done = self.transition(self.state, action)
        self.state = next_state
        return next_state, reward, done