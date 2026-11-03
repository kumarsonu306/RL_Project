from maze_mdp import states, actions, P, R, gamma, start, goal

theta = 1e-8

V = {}
for s in states:
    V[s] = 0.0

sweeps = 0
while True:
    delta = 0
    new_V = {}
    for s in states:
        best = -1000
        for a in actions:
            total = 0
            for s_next in P[(s, a)]:
                total = total + P[(s, a)][s_next] * (R[(s, a)] + gamma * V[s_next])
            if total > best:
                best = total
        new_V[s] = best
        diff = abs(new_V[s] - V[s])
        if diff > delta:
            delta = diff
    V = new_V
    sweeps = sweeps + 1
    if delta < theta:
        break

policy = {}
for s in states:
    best = -1000
    best_action = None
    for a in actions:
        total = 0
        for s_next in P[(s, a)]:
            total = total + P[(s, a)][s_next] * (R[(s, a)] + gamma * V[s_next])
        if total > best + 1e-9:
            best = total
            best_action = a
    policy[s] = best_action

print("sweeps to converge:", sweeps)
print("V(start):", round(V[start], 4))
print("V(2,9):", round(V[(2, 9)], 4))

path = [start]
s = start
steps = 0
while True:
    a = policy[s]
    steps = steps + 1
    if R[(s, a)] == 1:
        path.append(goal)
        break
    s = list(P[(s, a)].keys())[0]
    path.append(s)

print("optimal path length:", steps)
print("path:", path)

arrows = {"UP": "^", "DOWN": "v", "LEFT": "<", "RIGHT": ">"}
print()
print("policy grid (# = barrier, G = goal):")
for i in range(1, 7):
    line = ""
    for j in range(1, 10):
        if (i, j) == goal:
            line = line + "G "
        elif (i, j) in states:
            line = line + arrows[policy[(i, j)]] + " "
        else:
            line = line + "# "
    print(line)

print()
print("value grid:")
for i in range(1, 7):
    line = ""
    for j in range(1, 10):
        if (i, j) in states:
            line = line + format(V[(i, j)], ".3f") + " "
        else:
            line = line + " ---  "
    print(line)
