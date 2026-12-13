"""Exercise the team interface with a labeled random test agent."""
from random import Random

from gridworld import Gridworld


def main():
    env = Gridworld("original")
    rng = Random(4)
    state = env.reset(seed=14)
    print("Random test agent, no training")
    print("States:", len(env.get_states()), "actions:", env.get_actions())
    for action in env.get_actions():
        print("Planner input:", state, action, env.get_transitions(state, action))
    for _ in range(env.config.max_steps):
        action = rng.choice(env.get_actions())
        state, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    print(env.get_episode_statistics())


if __name__ == "__main__":
    main()
