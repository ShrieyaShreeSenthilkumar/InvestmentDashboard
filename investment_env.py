import gymnasium as gym
import numpy as np
from gymnasium import spaces

class InvestmentEnv(gym.Env):
    def __init__(self, users, market_data):
        super().__init__()

        self.users = users
        self.market_data = market_data

        self.current_step = 0
        self.initial_balance = 10000
        self.balance = self.initial_balance

        # 5 assets: stock, sip, gold, crypto, fd
        self.action_space = spaces.Box(low=0, high=1, shape=(5,), dtype=np.float32)

        # state = user + market
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(users.shape[1] - 1 + 4,),
            dtype=np.float32
        )

        self.base_fd_rate = 0.05

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_step = 0
        self.balance = self.initial_balance

       
        idx = np.random.randint(len(self.users))
        self.user = self.users.iloc[idx].values  # remove user_id

        self.user_horizon = self.user[-1]  # last column

        return self._get_state(), {}

    def _get_state(self):
        market = self.market_data.iloc[self.current_step].values
        return np.concatenate([self.user, market]).astype(np.float32)

    def get_fd_return(self):
        time_trend = 0.00002 * self.current_step
        noise = np.random.normal(0, 0.0005)
        tenure_bonus = min(self.user_horizon / 120, 0.02)

        fd_rate = self.base_fd_rate + time_trend + noise + tenure_bonus
        return fd_rate / 252

    def step(self, action):

        if np.sum(action) == 0:
            action = np.ones_like(action) / len(action)
        else:
            action = action / np.sum(action)

        market = self.market_data.iloc[self.current_step]

        fd_return = self.get_fd_return()

        returns = np.array([
            market["stock"],
            market["sip"],
            market["gold"],
            market["crypto"],
            fd_return
        ])

        portfolio_return = np.dot(action, returns)

        self.balance *= (1 + portfolio_return)

        # risk penalty
        risk = np.std(returns)

        reward = (
    100 * portfolio_return
    - 5 * risk
    - 10 * max(0, -portfolio_return)
)
        self.current_step += 1

        terminated = self.current_step >= len(self.market_data) - 1
        truncated = False  # no time limit truncation here

        return self._get_state(), reward, terminated, truncated, {}