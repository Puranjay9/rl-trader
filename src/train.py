import os
import gc
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # no GUI — saves memory
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from env import TradingEnv


class PortfolioCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_returns   = []   # actual % return
        self.episode_portfolio = []
        self._ep_start_value   = None

    def _on_step(self) -> bool:
        info = self.locals["infos"][0]

        # Capture start value at beginning of episode
        if self._ep_start_value is None:
            self._ep_start_value = info.get("portfolio_value", 10_000)

        if self.locals["dones"][0]:
            final = info.get("portfolio_value", 10_000)
            ret   = (final - 10_000) / 10_000 * 100
            self.episode_returns.append(ret)
            self.episode_portfolio.append(final)
            self._ep_start_value = None

            if len(self.episode_returns) % 5 == 0:
                avg_ret = np.mean(self.episode_returns[-5:])
                avg_pf  = np.mean(self.episode_portfolio[-5:])
                print(
                    f"  Ep {len(self.episode_returns):4d} | "
                    f"Avg Return: {avg_ret:+.2f}% | "
                    f"Avg Portfolio: ${avg_pf:,.2f}"
                )
            gc.collect()
        return True


def train(total_timesteps: int = 500_000):
    train_df = pd.read_csv("../data/train.csv")
    train_df = train_df[["Close", "RSI", "MACD"]].copy()

    train_env = Monitor(TradingEnv(train_df))

    os.makedirs("../models", exist_ok=True)

    print(f"\n{'='*50}")
    print(f"  Training PPO — {total_timesteps:,} timesteps")
    print(f"{'='*50}\n")

    model = PPO(
        policy         = "MlpPolicy",
        env            = train_env,
        learning_rate  = 1e-4,      # slower, more stable
        n_steps        = 512,
        batch_size     = 64,
        n_epochs       = 10,
        gamma          = 0.99,
        gae_lambda     = 0.95,
        clip_range     = 0.2,
        ent_coef       = 0.02,
        verbose        = 0,
        device         = "cpu",
        policy_kwargs  = dict(net_arch=[128, 128]),  # bigger network
    )

    callback = PortfolioCallback()
    model.learn(
        total_timesteps = total_timesteps,
        callback        = callback,
        progress_bar    = True,
    )

    model.save("../models/ppo_trader")
    print("\n✓ Model saved to models/ppo_trader.zip")
    del model
    gc.collect()
    return callback


def plot_training(callback: PortfolioCallback):
    if not callback.episode_returns:
        print("No episodes recorded.")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    fig.suptitle("PPO Training Progress", fontweight="bold")

    def smooth(arr, n=5):
        return pd.Series(arr).rolling(n, min_periods=1).mean().values

    eps = range(1, len(callback.episode_returns) + 1)

    ax1.plot(eps, callback.episode_returns, alpha=0.2, color="steelblue")
    ax1.plot(eps, smooth(callback.episode_returns), color="steelblue", lw=2)
    ax1.axhline(0, color="red", linestyle="--", alpha=0.4)
    ax1.set_ylabel("Episode Reward")
    ax1.grid(alpha=0.3)

    ax2.plot(eps, callback.episode_portfolio, alpha=0.2, color="green")
    ax2.plot(eps, smooth(callback.episode_portfolio), color="green", lw=2)
    ax2.axhline(10_000, color="red", linestyle="--", alpha=0.4, label="$10k start")
    ax2.set_ylabel("Portfolio Value ($)")
    ax2.set_xlabel("Episode")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs("../plots", exist_ok=True)
    plt.savefig("../plots/ppo_training.png", dpi=100)
    plt.close()  # don't display — just save
    print("✓ Plot saved to plots/ppo_training.png")


if __name__ == "__main__":
    callback = train(total_timesteps=500_000)
    plot_training(callback)