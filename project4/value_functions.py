import numpy as np

from gridworld import GridWorld

# finds all q
def action_values(world: GridWorld, V, state):
    q = np.zeros(4)

    
    for possible_moves in range(len(world.MOVES)):
        # Find rewards for each possible move
        next_state, reward = world.step(state, possible_moves)
        # After finding the reward for possible move x, calculate the current state's approximate rewards from that state
        q[possible_moves] = reward + world.gamma * V[next_state]

    return q

def run_bellman_sweep(world: GridWorld, V_old, policy):
    V_new = np.zeros_like(V_old)

    # loop through every row and column
    for row in range(world.N):
        for col in range(world.N):

            # all 4 move values for this state
            q = action_values(world, V_old, (row, col))
            # policy weighted sum from bellman
            V_new[row, col] = np.sum(policy[row, col] * q)

    return V_new

def policy_evaluation(world: GridWorld, policy, max_iter=10):
    V = np.zeros((world.N, world.N))
    history = [V]
    deltas = []

    for i in range(max_iter):
        V_new = run_bellman_sweep(world, V, policy)

        history.append(V_new) 
        deltas.append(V_new - V)

        V = V_new

    return history, deltas



# finding optimal policy methods
def random_policy(world):
    n_actions = len(world.MOVES)
    return np.full((world.N, world.N, n_actions), 1/n_actions)

def optimal_policy(world):
    V_star = value_iteration(world)
    return greedy_policy(world, V_star), V_star


def value_iteration(world: GridWorld, theta=1e-6):
    V = np.zeros((world.N, world.N))

    while True:
        V_new = np.zeros((world.N, world.N))
        for row in range(world.N):
            for col in range(world.N):
                q = action_values(world, V, (row, col))
                # find the best action value for the state
                V_new[row, col] = max(q)

        # if the change is accurate enough then stop
        if np.max(np.abs(V_new - V)) < theta:
            return V_new

        V = V_new

def greedy_policy(world: GridWorld, V):
    policy = np.zeros((world.N, world.N, 4))

    for row in range(world.N):
        for col in range(world.N):
            q = action_values(world, V, (row, col))
            best = np.isclose(q, np.max(q))
            policy[row, col] = best / best.sum()

    return policy
