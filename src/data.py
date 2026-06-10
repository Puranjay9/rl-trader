import yfinance as yf
import pandas as pd
import numpy as np

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs  = avg_gain / (avg_loss + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def compute_macd(series: pd.Series, fast=12, slow=26) -> pd.Series:
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    return ema_fast - ema_slow

def download_data(ticker: str = "AAPL",
                  start: str = "2015-01-01",
                  end:   str = "2024-01-01") -> pd.DataFrame:

    print(f"Downloading {ticker} from {start} to {end}...")
    df = yf.download(ticker, start=start, end=end, auto_adjust=True)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Close", "Volume"]].copy()
    df.dropna(inplace=True)
    
    df["RSI"]  = compute_rsi(df["Close"])
    df["MACD"] = compute_macd(df["Close"])

    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"  → {len(df)} trading days loaded.")
    return df

def train_test_split(df: pd.DataFrame, train_ratio: float = 0.8):
    split = int(len(df) * train_ratio)
    return df.iloc[:split].copy(), df.iloc[split:].copy()

if __name__ == "__main__":
    df = download_data("AAPL")
    train_df, test_df = train_test_split(df)
    train_df.to_csv("data/train.csv", index=False)
    test_df.to_csv("data/test.csv",  index=False)
    print(f"Train: {len(train_df)} rows | Test: {len(test_df)} rows")
