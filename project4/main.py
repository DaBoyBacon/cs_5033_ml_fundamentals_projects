import numpy as np
from value_functions import value_iteration, greedy_policy, random_policy, optimal_policy, run_bellman_sweep, policy_evaluation
from gridworld import GridWorld
import random

def main(questions: list):
    # build gridworld

    # Question 3: For the uniform random policy, calculate the value function over all cells of the grid.
    if 3 in questions:
        gw = GridWorld()
        print()
        print()
        print()
        print()
        print("Random Policy Implementation")
        policy = random_policy(gw)
        history2, deltas2 = policy_evaluation(gw, policy)
        num = 1
        for array in history2:
            print("Step ", num, ":")
            print(array)
            num += 1

        print("=============")
        num = 1
        for array in deltas2:
            print("Step ", num, ":")
            print(array)
            num += 1

    if 5 in questions:
        gw = GridWorld()
        print()
        print()
        print()
        print()
        print("Optimal Policy Implementation")
        policy, Vstar = optimal_policy(gw)
        history1, deltas1 = policy_evaluation(gw, policy)
        num = 1
        for array in history1:
            print("Step ", num, ":")
            print(array)
            num += 1

        print("=============")
        num = 1
        for array in deltas1:
            print("Step ", num, ":")
            print(array)
            num += 1

    if 7 in questions:
        # subtract history 1 from history 2
        # print result

        print("DIFFERENCES")
        diff_in_results = np.subtract(history2, history1)

        num = 0
        for array in diff_in_results:
            print("Step ", num, ":")
            print(array)
            num += 1

    if 9 in questions:
        gw = GridWorld(b_reward=7)
        print()
        print()
        print()
        print()
        print("Optimal Policy Implementation B7")
        policy, Vstar = optimal_policy(gw)
        history, deltas = policy_evaluation(gw, policy)
        num = 1
        for array in history:
            print("Step ", num, ":")
            print(array)
            num += 1

        print("=============")
        num = 1
        for array in deltas:
            print("Step ", num, ":")
            print(array)
            num += 1

    if 12 in questions:
            gw = GridWorld(b_reward=6)
            print()
            print()
            print()
            print()
            print("Optimal Policy Implementation B6")
            policy, Vstar = optimal_policy(gw)
            history, deltas = policy_evaluation(gw, policy)
            num = 1
            for array in history:
                print("Step ", num, ":")
                print(array)
                num += 1
    
            print("=============")
            num = 1
            for array in deltas:
                print("Step ", num, ":")
                print(array)
                num += 1


        
    

questions_to_answer = list()
#questions_to_answer.append(3)
#questions_to_answer.append(5)
#questions_to_answer.append(7)
#questions_to_answer.append(9)
questions_to_answer.append(12)
main(questions_to_answer)