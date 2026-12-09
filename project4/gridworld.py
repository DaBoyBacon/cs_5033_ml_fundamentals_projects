import numpy as np

class GridWorld:
    N = 5 # grid is NxN

    A, A_PRIME = (0, 1), (4, 1)
    B, B_PRIME = (0, 3), (2, 3)

    MOVES = [
        (-1, 0),    # up
        (1, 0),     # down
        (0, -1),    # left
        (0, 1)      # right
    ]


    def __init__(self, b_reward=5.0, a_reward=10.0, gamma=0.9):
        self.b_reward = b_reward
        self.a_reward = a_reward
        self.gamma = gamma

    def step(self, state, action):

        # From state A, all four actions yield a reward of +10 and take the agent to A'
        if state == self.A:
            return self.A_PRIME, self.a_reward

        # From state B, all actions yield a reward of +5 and take the agent to B'
        if state == self.B:
            return self.B_PRIME, self.b_reward

        # normal cell
        delta_r, delta_c = self.MOVES[action]
        r, c = state[0] + delta_r, state[1] + delta_c

        # check if it is in bounds
        # if it is in bounds, then it returns a reward of 0?
        if 0 <= r < self.N and 0 <= c < self.N:
            return (r, c), 0.0

        # out of bounds so stay in place but reward = -1
        return state, -1.0
