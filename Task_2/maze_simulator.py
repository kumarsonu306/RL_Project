class MazeEnv:
    def __init__(self):
        self.rows = 6
        self.cols = 9
        self.start = (3, 1)
        self.goal = (1, 9)
        self.barriers = [(2, 3), (3, 3), (4, 3), (1, 8), (2, 8), (3, 8), (5, 6)]
        self.actions = ["UP", "DOWN", "LEFT", "RIGHT"]
        self.moves = {
            "UP": (-1, 0),
            "DOWN": (1, 0),
            "LEFT": (0, -1),
            "RIGHT": (0, 1),
        }
        self.state = self.start
        self.time = 0
        self.total_reward = 0
        self.trips = 0

    def reset(self):
        self.state = self.start
        self.time = 0
        self.total_reward = 0
        self.trips = 0
        return self.state

    def next_cell(self, state, action):
        di, dj = self.moves[action]
        new_i = state[0] + di
        new_j = state[1] + dj
        if new_i < 1 or new_i > self.rows or new_j < 1 or new_j > self.cols:
            return state
        if (new_i, new_j) in self.barriers:
            return state
        return (new_i, new_j)

    def step(self, action):
        target = self.next_cell(self.state, action)
        reward = 0
        if target == self.goal:
            reward = 1
            self.state = self.start
            self.trips = self.trips + 1
        else:
            self.state = target
        self.time = self.time + 1
        self.total_reward = self.total_reward + reward
        return self.state, reward

    def add_barrier(self, cell):
        if cell not in self.barriers:
            self.barriers.append(cell)

    def remove_barrier(self, cell):
        if cell in self.barriers:
            self.barriers.remove(cell)

    def show(self):
        for i in range(1, self.rows + 1):
            line = ""
            for j in range(1, self.cols + 1):
                if (i, j) == self.state:
                    line = line + "A "
                elif (i, j) == self.start:
                    line = line + "S "
                elif (i, j) == self.goal:
                    line = line + "G "
                elif (i, j) in self.barriers:
                    line = line + "# "
                else:
                    line = line + ". "
            print(line)
