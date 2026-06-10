import pandas as pd
from stable_baselines3.common.env_checker import check_env
from env import TradingEnv

df = pd.read_csv("../data/train.csv")
env = TradingEnv(df)

# SB3's built-in checker — will catch shape mismatches, dtype issues, etc.
print("Running SB3 environment checker...")
check_env(env, warn=True)
print("✓ Environment passed all checks!")

# Manual episode with random actions
obs, _ = env.reset()

# Force: buy on step 1, hold 10 steps, sell
actions = [2] + [1]*10 + [0]
for a in actions:
    obs, r, term, trunc, info = env.step(a)
    action_name = ["SELL","HOLD","BUY"][a]
    print(f"{action_name:4s} | reward: {r:+.6f} | portfolio: ${info['portfolio_value']:.2f}")
