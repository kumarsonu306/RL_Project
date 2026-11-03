import random
import matplotlib.pyplot as plt
from maze_simulator import MazeEnv

random.seed(1)
total_steps = 5000


def random_policy(state, env):
    return random.choice(env.actions)


route = ["DOWN", "DOWN", "RIGHT", "RIGHT", "RIGHT", "UP", "RIGHT",
         "RIGHT", "RIGHT", "RIGHT", "RIGHT", "UP", "UP", "UP"]


def run(policy_name, steps):
    env = MazeEnv()
    state = env.reset()
    path = [state]
    rewards = []
    cumulative = []
    trip_lengths = []
    last_trip_time = 0
    for t in range(steps):
        if policy_name == "random":
            action = random_policy(state, env)
        else:
            action = route[t % len(route)]
        state, reward = env.step(action)
        path.append(state)
        rewards.append(reward)
        cumulative.append(env.total_reward)
        if reward == 1:
            trip_lengths.append(env.time - last_trip_time)
            last_trip_time = env.time
    return env, path, rewards, cumulative, trip_lengths


env = MazeEnv()
print("maze layout (S start, G goal, # barrier, A agent):")
env.reset()
env.show()
print()

env_r, path_r, rew_r, cum_r, trips_r = run("random", total_steps)
env_f, path_f, rew_f, cum_f, trips_f = run("fixed", total_steps)

print("RANDOM POLICY, steps simulated:", total_steps)
print("first 15 states of the sample path:", path_r[:15])
print("goal reached (trips):", env_r.trips)
print("total reward:", env_r.total_reward)
print("steps per trip, first 10 trips:", trips_r[:10])
if len(trips_r) > 0:
    print("average steps per trip:", round(sum(trips_r) / len(trips_r), 1))
print()

print("FIXED 14-ACTION ROUTE, steps simulated:", total_steps)
print("goal reached (trips):", env_f.trips)
print("total reward:", env_f.total_reward)
print("steps per trip, first 5 trips:", trips_f[:5])
print()

visits = {}
for s in path_r:
    visits[s] = visits.get(s, 0) + 1
print("most visited cells under random policy:")
ordered = sorted(visits.items(), key=lambda x: x[1], reverse=True)
for cell, count in ordered[:5]:
    print(cell, count)

plt.figure(figsize=(6, 4))
plt.plot(cum_r, label="random policy")
plt.plot(cum_f, label="fixed 14-step route")
plt.xlabel("time steps")
plt.ylabel("cumulative reward")
plt.legend()
plt.tight_layout()
plt.savefig("cumulative_reward.png", dpi=200)

grid = []
for i in range(1, 7):
    row = []
    for j in range(1, 10):
        row.append(visits.get((i, j), 0))
    grid.append(row)
plt.figure(figsize=(7, 4.5))
plt.imshow(grid, cmap="Blues")
plt.colorbar(label="visits")
for b in env.barriers:
    plt.text(b[1] - 1, b[0] - 1, "#", ha="center", va="center")
plt.text(env.start[1] - 1, env.start[0] - 1, "S", ha="center", va="center")
plt.text(env.goal[1] - 1, env.goal[0] - 1, "G", ha="center", va="center")
plt.xticks(range(9), range(1, 10))
plt.yticks(range(6), range(1, 7))
plt.tight_layout()
plt.savefig("random_visits.png", dpi=200)
