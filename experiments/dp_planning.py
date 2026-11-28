# dp_planning.py

from maze_navigation import NavigationMaze


def value_iteration(env, gamma=0.9, theta=1e-6):
    """Find optimal value function and policy using Value Iteration."""
    V = {s: 0.0 for s in env.states}
    iterations = 0

    while True:
        delta = 0.0
        iterations += 1
        for s in env.states:
            old_v = V[s]
            best_v = max(
                r + gamma * V[ns]
                for a in env.ACTIONS
                for ns, r, _ in [env.transition(s, a)]
            )
            V[s] = best_v
            delta = max(delta, abs(old_v - best_v))

        if delta < theta:
            break

    policy = {}
    for s in env.states:
        policy[s] = max(
            env.ACTIONS,
            key=lambda a: (lambda ns, r, _: r + gamma * V[ns])(*env.transition(s, a)),
        )

    return V, policy, iterations


def policy_iteration(env, gamma=0.9, theta=1e-6):
    """Find optimal value function and policy using Policy Iteration."""
    V = {s: 0.0 for s in env.states}
    policy = {s: env.ACTIONS[0] for s in env.states}
    iterations = 0

    while True:
        iterations += 1

        # 1. Policy Evaluation
        while True:
            delta = 0.0
            for s in env.states:
                old_v = V[s]
                ns, r, _ = env.transition(s, policy[s])
                V[s] = r + gamma * V[ns]
                delta = max(delta, abs(old_v - V[s]))
            if delta < theta:
                break

        # 2. Policy Improvement
        policy_stable = True
        for s in env.states:
            old_a = policy[s]
            ns_old, r_old, _ = env.transition(s, old_a)
            old_val = r_old + gamma * V[ns_old]

            best_a = old_a
            best_val = old_val
            for a in env.ACTIONS:
                ns, r, _ = env.transition(s, a)
                val = r + gamma * V[ns]
                if val > best_val + 1e-12:  # avoid cycling on equal-value ties
                    best_val = val
                    best_a = a

            if best_a != old_a:
                policy[s] = best_a
                policy_stable = False

        if policy_stable:
            break

    return V, policy, iterations


def evaluate_policy_steps(env, policy, max_steps=500):
    """Roll out a deterministic policy from start to goal and count steps."""
    state = env.reset()
    for step in range(1, max_steps + 1):
        state, _, done = env.step(policy[state])
        if done:
            return step
    return None


def print_policy(env, policy):
    """Display the greedy policy as an arrow grid."""
    arrows = {env.UP: "^", env.DOWN: "v", env.RIGHT: ">", env.LEFT: "<"}
    for r in range(env.rows):
        row_str = []
        for c in range(env.cols):
            pos = (r, c)
            if pos in env.walls:
                row_str.append("#")
            elif pos == env.goal:
                row_str.append("G")
            else:
                row_str.append(arrows[policy[pos]])
        print(" ".join(row_str))


def run_navigation_dp(gamma=0.9):
    """Run both Value Iteration and Policy Iteration on NavigationMaze."""
    env = NavigationMaze()

    V_vi, pi_vi, iters_vi = value_iteration(env, gamma=gamma)
    steps_vi = evaluate_policy_steps(env, pi_vi)

    V_pi, pi_pi, iters_pi = policy_iteration(env, gamma=gamma)
    steps_pi = evaluate_policy_steps(env, pi_pi)

    print(f"=== Value Iteration (gamma={gamma}) ===")
    print(f"Converged in {iters_vi} iterations | Optimal steps S->G: {steps_vi} | V(S)={V_vi[env.start]:.4f}")
    print_policy(env, pi_vi)

    print(f"\n=== Policy Iteration (gamma={gamma}) ===")
    print(f"Converged in {iters_pi} iterations | Optimal steps S->G: {steps_pi} | V(S)={V_pi[env.start]:.4f}")
    print_policy(env, pi_pi)

    return {
        "value_iteration": (V_vi, pi_vi, iters_vi, steps_vi),
        "policy_iteration": (V_pi, pi_pi, iters_pi, steps_pi),
    }


if __name__ == "__main__":
    run_navigation_dp()