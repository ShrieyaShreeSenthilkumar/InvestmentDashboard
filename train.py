import pandas as pd
from stable_baselines3 import PPO
from investment_env import InvestmentEnv

# -----------------------------
# LOAD DATA
# -----------------------------
users = pd.read_csv("users_dataset.csv")
market_data = pd.read_csv("market_data.csv")

# -----------------------------
# CREATE ENVIRONMENT
# -----------------------------
env = InvestmentEnv(users, market_data)

# -----------------------------
# PPO MODEL
# -----------------------------
model = PPO(
    policy="MlpPolicy",
    env=env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    gae_lambda=0.95,
)

# -----------------------------
# TRAIN
# -----------------------------
model.learn(total_timesteps=200000)

# -----------------------------
# SAVE MODEL
# -----------------------------
model.save("ppo_investment_model")

print("Training completed")