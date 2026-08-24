import gymnasium as gym
import flappy_bird_gymnasium

env = gym.make("FlappyBird-v0")

print("Environment created")

state, info = env.reset()

print("Reset successful")
print("State:", state)
print("State shape:", state.shape)

for i in range(10):
    action = env.action_space.sample()

    next_state, reward, terminated, truncated, info = env.step(action)

    print(
        "Step:", i,
        "State:", next_state,
        "Reward:", reward,
        "Terminated:", terminated
    )

    if terminated or truncated:
        state, info = env.reset()

env.close()

print("Environment test finished")