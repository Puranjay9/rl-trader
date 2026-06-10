import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from stable_baselines3 import PPO
from env import TradingEnv


def run_episode(model, df, label):
    env = TradingEnv(df)
    obs, _ = env.reset()

    portfolio_history = [env.initial_cash]
    actions_taken = []
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        portfolio_history.append(info["portfolio_value"])
        actions_taken.append(int(action))
        done = terminated or truncated

    final  = portfolio_history[-1]
    ret    = (final - env.initial_cash) / env.initial_cash * 100
    sharpe = sharpe_ratio(portfolio_history)

    action_counts = {
        "BUY  (2)": actions_taken.count(2),
        "HOLD (1)": actions_taken.count(1),
        "SELL (0)": actions_taken.count(0),
    }

    print(f"\n{'─'*40}")
    print(f"  {label}")
    print(f"{'─'*40}")
    print(f"  Final portfolio : ${final:,.2f}")
    print(f"  Total return    : {ret:+.2f}%")
    print(f"  Sharpe ratio    : {sharpe:.3f}")
    print(f"  Max drawdown    : {max_drawdown(portfolio_history):.2f}%")
    print(f"  Action breakdown: {action_counts}")

    return portfolio_history


def buy_and_hold(df, initial_cash=10_000.0):
    start_price = df["Close"].iloc[30]
    shares      = initial_cash / start_price
    history     = [shares * p for p in df["Close"].iloc[30:].values]

    final  = history[-1]
    ret    = (final - initial_cash) / initial_cash * 100
    sharpe = sharpe_ratio(history)

    print(f"\n{'─'*40}")
    print(f"  Buy & Hold Baseline")
    print(f"{'─'*40}")
    print(f"  Final portfolio : ${final:,.2f}")
    print(f"  Total return    : {ret:+.2f}%")
    print(f"  Sharpe ratio    : {sharpe:.3f}")
    print(f"  Max drawdown    : {max_drawdown(history):.2f}%")

    return history


def sharpe_ratio(history, risk_free=0.0):
    returns = np.diff(history) / (np.array(history[:-1]) + 1e-9)
    if returns.std() == 0:
        return 0.0
    return float((returns.mean() - risk_free) / returns.std() * np.sqrt(252))


def max_drawdown(history):
    peak = history[0]
    max_dd = 0.0
    for val in history:
        if val > peak:
            peak = val
        dd = (peak - val) / peak * 100
        if dd > max_dd:
            max_dd = dd
    return max_dd


def plot_results(results: dict):
    os.makedirs("../plots", exist_ok=True)

    # Chart 1
    fig, ax = plt.subplots(figsize=(12, 5))
    colors  = {"PPO Agent": "steelblue", "Buy & Hold": "gray"}

    for label, history in results.items():
        ax.plot(history, label=label, color=colors.get(label, "orange"),
                lw=2, alpha=0.85)

    ax.axhline(10_000, color="red", linestyle="--",
               alpha=0.4, lw=1, label="Starting capital $10k")
    ax.set_title("Test Period: PPO Agent vs Buy & Hold (AAPL)", fontweight="bold")
    ax.set_xlabel("Trading Day")
    ax.set_ylabel("Portfolio Value ($)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("../plots/comparison.png", dpi=130)
    plt.close()
    print("\n✓ Saved plots/comparison.png")

    # Chart 2
    fig, ax = plt.subplots(figsize=(12, 4))

    for label, history in results.items():
        drawdowns = []
        peak = history[0]
        for val in history:
            if val > peak:
                peak = val
            drawdowns.append(-(peak - val) / peak * 100)
        ax.plot(drawdowns, label=label,
                color=colors.get(label, "orange"), lw=1.5, alpha=0.8)

    ax.fill_between(range(len(drawdowns)), drawdowns, 0,
                    alpha=0.08, color="red")
    ax.set_title("Drawdown Over Time", fontweight="bold")
    ax.set_xlabel("Trading Day")
    ax.set_ylabel("Drawdown (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("../plots/drawdown.png", dpi=130)
    plt.close()
    print("✓ Saved plots/drawdown.png")


if __name__ == "__main__":
    test_df = pd.read_csv("../data/test.csv")
    test_df = test_df[["Close", "RSI", "MACD"]].copy()

    model = PPO.load("../models/ppo_trader", device="cpu")

    results = {}
    results["PPO Agent"] = run_episode(model, test_df, "PPO Agent")
    results["Buy & Hold"] = buy_and_hold(test_df)

    plot_results(results)