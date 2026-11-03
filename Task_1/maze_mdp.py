rows = 6
cols = 9
start = (3, 1)
goal = (1, 9)
barriers = [(2, 3), (3, 3), (4, 3), (1, 8), (2, 8), (3, 8), (5, 6)]
actions = ["UP", "DOWN", "LEFT", "RIGHT"]
gamma = 0.9

moves = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}

states = []
for i in range(1, rows + 1):
    for j in range(1, cols + 1):
        if (i, j) not in barriers and (i, j) != goal:
            states.append((i, j))


def move(state, action):
    di, dj = moves[action]
    new_i = state[0] + di
    new_j = state[1] + dj
    new_state = (new_i, new_j)
    if new_i < 1 or new_i > rows or new_j < 1 or new_j > cols:
        return state
    if new_state in barriers:
        return state
    return new_state


P = {}
R = {}
for s in states:
    for a in actions:
        target = move(s, a)
        if target == goal:
            P[(s, a)] = {start: 1.0}
            R[(s, a)] = 1
        else:
            P[(s, a)] = {target: 1.0}
            R[(s, a)] = 0


if __name__ == "__main__":
    print("number of states:", len(states))
    print("number of barriers:", len(barriers))
    print("start:", start, "goal:", goal)
    print("gamma:", gamma)
    for s in states:
        for a in actions:
            if R[(s, a)] == 1:
                print("rewarding transition:", s, a, "->", P[(s, a)], "reward", R[(s, a)])
    total = 0
    for key in P:
        total = total + sum(P[key].values())
    print("sum of probabilities:", total, "expected:", len(states) * len(actions))
