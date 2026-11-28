# run_experiments.py

import numpy as np
import matplotlib.pyplot as plt

from maze_navigation import NavigationMaze
from maze_blocking import BlockingMaze
from maze_shortcut import ShortcutMaze
from dyna_pi import DynaPI
from dyna_q import DynaQ
from dyna_q_plus import DynaQPlus


# Paper experiment counts
NAV_RUNS = 100
NAV_EPISODES = 100

CHANGE_RUNS = 50
BLOCKING_STEPS = 3000
BLOCKING_SWITCH = 1000
SHORTCUT_STEPS = 6000
SHORTCUT_SWITCH = 3000


def run_navigation_trial_experiment(agent_factory, n_runs=NAV_RUNS, n_episodes=NAV_EPISODES):
    """Run an agent on NavigationMaze and return mean steps per episode."""
    steps_per_ep = np.zeros((n_runs, n_episodes))

    for run in range(n_runs):
        env = NavigationMaze()
        agent = agent_factory(env.ACTIONS, seed=run)

        for ep in range(n_episodes):
            env.reset()
            steps = 0
            while True:
                _, _, done = agent.step_env(env)
                steps += 1
                if done or steps >= 10000:
                    break
            steps_per_ep[run, ep] = steps

    return steps_per_ep.mean(axis=0)


def run_changing_world_experiment(env_cls, switch_fn_name, total_steps, switch_step,
                                  agent_factory, n_runs=CHANGE_RUNS):
    """Run an agent on BlockingMaze or ShortcutMaze and return mean cumulative reward."""
    cum_rewards = np.zeros((n_runs, total_steps + 1))

    for run in range(n_runs):
        env = env_cls()
        env.reset(restore_initial=True)
        agent = agent_factory(env.ACTIONS, seed=run)
        total_r = 0.0

        for t in range(1, total_steps + 1):
            if t == switch_step + 1:
                getattr(env, switch_fn_name)()
            _, r, _ = agent.step_env(env)
            total_r += r
            cum_rewards[run, t] = total_r

    return cum_rewards.mean(axis=0)


def experiment_navigation():
    """Experiment 1: Navigation Maze (Paper Fig. 3 + comparison of all 3 agents)."""
    print("Running Navigation Maze experiments...")
    episodes = np.arange(1, NAV_EPISODES + 1)

    # Paper Figure 3: Dyna-PI with k = 0, 10, 100
    pi_k0 = run_navigation_trial_experiment(
        lambda actions, seed: DynaPI(actions, beta=0.1, gamma=0.9, alpha=1000.0, planning_steps=0, seed=seed)
    )
    pi_k10 = run_navigation_trial_experiment(
        lambda actions, seed: DynaPI(actions, beta=0.1, gamma=0.9, alpha=10.0, planning_steps=10, seed=seed)
    )
    pi_k100 = run_navigation_trial_experiment(
        lambda actions, seed: DynaPI(actions, beta=0.1, gamma=0.9, alpha=10.0, planning_steps=100, seed=seed)
    )

    # All three algorithms at k = 10
    dyna_q_k10 = run_navigation_trial_experiment(
        lambda actions, seed: DynaQ(actions, beta=0.5, gamma=0.9, planning_steps=10, seed=seed)
    )
    dyna_qp_k10 = run_navigation_trial_experiment(
        lambda actions, seed: DynaQPlus(actions, beta=0.5, gamma=0.9, epsilon=0.001, planning_steps=10, seed=seed)
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: Reproduction of Paper Figure 3
    axes[0].plot(episodes, pi_k0, label="Dyna-PI (0 planning steps)")
    axes[0].plot(episodes, pi_k10, label="Dyna-PI (10 planning steps)")
    axes[0].plot(episodes, pi_k100, label="Dyna-PI (100 planning steps)")
    axes[0].axhline(14, color="gray", linestyle="--", linewidth=0.8, label="Optimal (14 steps)")
    axes[0].set_title("Navigation Maze: Dyna-PI (Paper Fig. 3)")
    axes[0].set_xlabel("Trials (Episodes)")
    axes[0].set_ylabel("Steps per Trial")
    axes[0].set_xlim(1, NAV_EPISODES)
    axes[0].set_ylim(0, 800)
    axes[0].legend()

    # Right: Comparison of Dyna-PI, Dyna-Q-, and Dyna-Q+ (k = 10)
    axes[1].plot(episodes, pi_k10, label="Dyna-PI (k=10)")
    axes[1].plot(episodes, dyna_q_k10, label="Dyna-Q- (k=10)")
    axes[1].plot(episodes, dyna_qp_k10, label="Dyna-Q+ (k=10)")
    axes[1].axhline(14, color="gray", linestyle="--", linewidth=0.8, label="Optimal (14 steps)")
    axes[1].set_title("Navigation Maze: All Three Algorithms (k=10)")
    axes[1].set_xlabel("Trials (Episodes)")
    axes[1].set_ylabel("Steps per Trial")
    axes[1].set_xlim(1, NAV_EPISODES)
    axes[1].set_ylim(0, 800)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("navigation_results.png", dpi=150)


def experiment_blocking():
    """Experiment 2: Blocking Maze (Paper Fig. 5)."""
    print("Running Blocking Maze experiments...")
    steps = np.arange(0, BLOCKING_STEPS + 1)

    agents = {
        "Dyna-PI": lambda actions, seed: DynaPI(actions, beta=0.1, gamma=0.9, alpha=10.0, planning_steps=10, seed=seed),
        "Dyna-Q-": lambda actions, seed: DynaQ(actions, beta=0.5, gamma=0.9, planning_steps=10, seed=seed),
        "Dyna-Q+": lambda actions, seed: DynaQPlus(actions, beta=0.5, gamma=0.9, epsilon=0.001, planning_steps=10, seed=seed),
    }

    plt.figure(figsize=(6.5, 4.8))
    for name, factory in agents.items():
        curve = run_changing_world_experiment(
            BlockingMaze, "switch_to_blocked", BLOCKING_STEPS, BLOCKING_SWITCH, factory
        )
        plt.plot(steps, curve, label=name)

    plt.axvline(BLOCKING_SWITCH, color="gray", linestyle=":", linewidth=1.2)
    plt.title("Blocking Task (Paper Fig. 5)")
    plt.xlabel("Time Steps")
    plt.ylabel("Cumulative Reward")
    plt.xlim(0, BLOCKING_STEPS)
    plt.ylim(0, 160)
    plt.legend()
    plt.tight_layout()
    plt.savefig("blocking_results.png", dpi=150)


def experiment_shortcut():
    """Experiment 3: Shortcut Maze (Paper Fig. 6)."""
    print("Running Shortcut Maze experiments...")
    steps = np.arange(0, SHORTCUT_STEPS + 1)

    agents = {
        "Dyna-PI": lambda actions, seed: DynaPI(actions, beta=0.1, gamma=0.9, alpha=10.0, planning_steps=10, seed=seed),
        "Dyna-Q-": lambda actions, seed: DynaQ(actions, beta=0.5, gamma=0.9, planning_steps=10, seed=seed),
        "Dyna-Q+": lambda actions, seed: DynaQPlus(actions, beta=0.5, gamma=0.9, epsilon=0.001, planning_steps=10, seed=seed),
    }

    plt.figure(figsize=(6.5, 4.8))
    for name, factory in agents.items():
        curve = run_changing_world_experiment(
            ShortcutMaze, "open_shortcut", SHORTCUT_STEPS, SHORTCUT_SWITCH, factory
        )
        plt.plot(steps, curve, label=name)

    plt.axvline(SHORTCUT_SWITCH, color="gray", linestyle=":", linewidth=1.2)
    plt.title("Shortcut Task (Paper Fig. 6)")
    plt.xlabel("Time Steps")
    plt.ylabel("Cumulative Reward")
    plt.xlim(0, SHORTCUT_STEPS)
    plt.ylim(0, 420)
    plt.legend()
    plt.tight_layout()
    plt.savefig("shortcut_results.png", dpi=150)


if __name__ == "__main__":
    experiment_navigation()
    experiment_blocking()
    experiment_shortcut()
    plt.show()