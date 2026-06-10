# RL Stock Trader — Deep Reinforcement Learning for Portfolio Management

A PPO-based reinforcement learning agent trained to trade AAPL stock, built
from scratch as a project for Amazon ML Summer School.

---

## The Problem

Can a reinforcement learning agent learn a profitable trading strategy purely
from price signals — with no hand-coded rules?

---

## Results (TL;DR)

Evaluated on held-out test data (2021–2024), never seen during training:

| Agent | Final Portfolio | Return | Sharpe Ratio | Max Drawdown |
|-------|----------------|--------|--------------|--------------|
| **PPO Agent** | **$13,098** | **+30.99%** | **0.749** | 28.26% |
| Buy & Hold | $12,336 | +23.36% | 0.584 | 28.26% |

The PPO agent outperformed passive buy-and-hold by **+7.63% return** and
**+28% better Sharpe ratio** on unseen test data.

---

## Approach

### Environment (Custom Gymnasium Env)

| Component | Design |
|-----------|--------|
| **State** | 30-day normalized price window + RSI + MACD + position held + cash ratio (34-dim) |
| **Actions** | Discrete(3) — Buy (all-in), Hold, Sell (liquidate) |
| **Reward** | Log return of portfolio value each step: `log(V_t / V_{t-1})` |
| **Episode** | Full pass through training data (~1,800 trading days) |
| **Transaction cost** | 0.1% per trade, baked directly into reward |

The reward formulation was the most critical design decision. Log return was
chosen because transaction costs register as immediate negative rewards,
making churning naturally unprofitable without any explicit penalty term.

### Algorithm: PPO (Proximal Policy Optimization)

PPO was chosen over DQN for a practical reason: DQN's experience replay buffer
exhausted 12GB of system RAM on a 4GB VRAM machine. PPO's on-policy rollouts
keep memory usage flat (~400MB) regardless of training length.

Key hyperparameters:

| Parameter | Value | Reason |
|-----------|-------|--------|
| `n_steps` | 512 | Rollout length per policy update |
| `batch_size` | 64 | Minibatch size for gradient updates |
| `ent_coef` | 0.02 | Entropy bonus — prevents premature convergence to degenerate policy |
| `learning_rate` | 1e-4 | Conservative — financial reward signals are noisy |
| `net_arch` | [128, 128] | Two hidden layers, sufficient for 34-dim input |
| `total_timesteps` | 500,000 | ~280 full episodes of AAPL history |

---

## What the Agent Learned

Action breakdown on test set: **342 buys, 50 holds, 27 sells**

The agent learned an active trading strategy — entering positions, holding
through upswings, and occasionally liquidating. This contrasts with the
degenerate buy-and-hold policy it converged to in earlier training runs,
and demonstrates genuine market timing behaviour emerging from the reward
signal alone.

---

## Reward Hacking — Two Degenerate Policies Encountered

This is the most instructive part of the project. Two exploitable policies
were discovered before the correct reward formulation was found:

### Degenerate Policy 1 — Always Buy
**Reward used:** `(new_price - old_price) / old_price` per step

The agent issued 400+ buy actions per episode. Each buy generated a tiny
positive reward from price movement perception, while transaction costs bled
the portfolio to near-zero. The reward signal incentivised *observing price
changes*, not *growing the portfolio*.

**Root cause:** Reward was decoupled from actual cash position.

### Degenerate Policy 2 — Always Hold
**Reward used:** Step reward + terminal bonus for beating buy-and-hold

The agent discovered that holding guarantees $10,000 (zero variance, zero
risk). Any trade introduces variance. The terminal bonus was insufficient
to overcome the agent's preference for the guaranteed safe point.

**Root cause:** The reward landscape had a local optimum at "do nothing."

### Fix
Log return `log(V_t / V_{t-1})` grounded the reward in actual portfolio
value. Transaction costs appear as immediate negative log returns. There is
no safe fixed point — holding when prices fall is penalised just as trading
into losses is. Both exploits were eliminated simultaneously.

---

## Technical Challenges

**Memory constraints:** DQN with a 50k replay buffer exhausted system RAM
(12GB) on a laptop with a 4GB VRAM GPU. Diagnosed by monitoring `free -h`
during training. Resolution: switched to PPO (on-policy, no replay buffer,
flat ~400MB memory footprint).

**Reward engineering:** Three reward formulations were attempted. Each
failure was diagnostic — the degenerate policy the agent found pointed
directly to the flaw in the reward design. This iterative process is
standard in applied RL and is documented here as a first-class result.

---

## Project Structure

```
rl-trader/
├── data/
│   ├── train.csv          # AAPL 2015–2021 (80% split)
│   └── test.csv           # AAPL 2021–2024 (held out, never seen in training)
├── models/
│   └── ppo_trader.zip     # Trained PPO weights
├── plots/
│   ├── ppo_training.png   # Episode return & portfolio over training
│   └── comparison.png     # Agent vs Buy & Hold on test set
├── src/
│   ├── env.py             # Custom Gymnasium trading environment
│   ├── train.py           # PPO training loop with callbacks
│   ├── evaluate.py        # Evaluation, metrics, and plotting
│   ├── data.py            # Data download, RSI & MACD computation
│   └── check_env.py       # Environment correctness checks (SB3 checker)
└── README.md
```

---

## Setup & Reproduction

```bash
git clone <repo-url>
cd rl-trader
python -m venv venv && source venv/bin/activate
pip install gymnasium stable-baselines3[extra] yfinance pandas numpy matplotlib torch

python src/data.py        # download & prepare AAPL data
python src/check_env.py   # verify environment is correct
python src/train.py       # train PPO agent (~6 min on CPU)
python src/evaluate.py    # evaluate on held-out test set
```

No GPU required. Tested on CPU with ~400MB peak memory usage.

---

## Key Learnings

**1. Reward engineering is the core problem in RL, not the algorithm.**
PPO is ~50 lines of configuration. Designing a reward that correctly
incentivises the desired behaviour took three iterations and is where
the real intellectual work happened.

**2. Degenerate policies are diagnostic, not failures.**
Each exploit the agent found (always buy, always hold) revealed a specific
flaw in the environment design. Treating them as debugging information
rather than dead ends is the correct mental model.

**3. Algorithm choice has practical hardware consequences.**
On-policy (PPO) vs off-policy (DQN) is not just a theoretical distinction —
it determined whether the project was runnable on available hardware.

**4. Matching the baseline is a valid result; beating it requires calibration.**
The first working agent replicated buy-and-hold (+23.36%). The final agent
beat it (+30.99%). The difference was 300k additional training timesteps and
a corrected callback that gave the agent honest episode-level feedback.