import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


class TradingEnv(gym.Env):

    metadata = {"render_modes": ["human"]}

    def __init__(self, df: pd.DataFrame, initial_cash: float = 10_000.0, window: int = 30):
        super().__init__()
        self.df           = df.reset_index(drop=True)
        self.initial_cash = initial_cash
        self.window       = window

        self.action_space      = spaces.Discrete(3)  # 0=sell 1=hold 2=buy
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(window + 4,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.cash          = float(self.initial_cash)
        self.shares_held   = 0.0
        self.current_step  = self.window
        self.prev_value    = float(self.initial_cash)
        self.trade_log     = []
        return self._get_obs(), {}

    def step(self, action: int):
        price = float(self.df["Close"].iloc[self.current_step])
        COST  = 0.001

        # Execute 
        if action == 2 and self.shares_held == 0 and self.cash > 0:
            self.shares_held = self.cash * (1 - COST) / price
            self.cash        = 0.0
            self.trade_log.append(("BUY", self.current_step, price))

        elif action == 0 and self.shares_held > 0:
            self.cash        = self.shares_held * price * (1 - COST)
            self.shares_held = 0.0
            self.trade_log.append(("SELL", self.current_step, price))

        self.current_step += 1
        terminated = self.current_step >= len(self.df) - 1

        # Force-close at end
        if terminated and self.shares_held > 0:
            p = float(self.df["Close"].iloc[self.current_step])
            self.cash        = self.shares_held * p * (1 - COST)
            self.shares_held = 0.0

        curr_value = self._portfolio_value()

        # Reward
        reward = float(np.log(curr_value / (self.prev_value + 1e-9)))
        self.prev_value = curr_value

        obs  = self._get_obs()
        info = {"portfolio_value": curr_value}
        return obs, reward, terminated, False, info

    
    def _portfolio_value(self):
        price = float(self.df["Close"].iloc[
            min(self.current_step, len(self.df) - 1)
        ])
        return self.cash + self.shares_held * price

    def _get_obs(self):
        closes = self.df["Close"].iloc[
            self.current_step - self.window : self.current_step
        ].values.astype(np.float32)
        closes = closes / (closes[-1] + 1e-9)   # normalize: last price = 1.0

        rsi   = float(self.df["RSI"].iloc[self.current_step])  / 100.0
        macd  = float(np.clip(
            self.df["MACD"].iloc[self.current_step] / 10.0, -3.0, 3.0
        ))
        pos   = 1.0 if self.shares_held > 0 else 0.0
        cash  = self.cash / self.initial_cash

        return np.concatenate([closes, [rsi, macd, pos, cash]]).astype(np.float32)

    def render(self):
        print(
            f"Step {self.current_step:4d} | "
            f"Price: ${float(self.df['Close'].iloc[self.current_step]):.2f} | "
            f"Portfolio: ${self._portfolio_value():.2f}"
        )