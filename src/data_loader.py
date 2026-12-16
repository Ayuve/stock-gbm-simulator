"""Dataset loading, Yahoo Finance fetching, and quality guardrails for stock series."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, List, Dict, Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KO_PATH = PROJECT_ROOT / "data" / "KO_2019_2026_daily.csv"


def _match_column(columns: pd.Index, candidates: List[str]) -> str | None:
    """Find the first column matching any candidate name case-insensitively."""
    lower_map = {str(c).strip().lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def prepare_stock_dataframe(
    raw_df: pd.DataFrame,
    train_ratio: float = 0.80,
    min_rows: int = 250,
    min_test_rows: int = 20,
    source_label: str = "Dataset",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str], Dict[str, Any]]:
    """Validate, clean, compute log returns, and chronologically split a stock DataFrame."""
    if raw_df is None or raw_df.empty:
        raise ValueError("Dataset kosong atau tidak memiliki baris data.")

    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

    warnings_list: List[str] = []

    date_col = _match_column(df.columns, ["Date", "Datetime", "Tanggal", "timestamp"])
    if date_col is None:
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index().rename(columns={"index": "Date"})
            date_col = "Date"
        else:
            raise ValueError("Kolom tanggal ('Date') tidak ditemukan pada dataset.")

    adj_col = _match_column(df.columns, ["Adj Close", "Adj_Close", "AdjClose"])
    close_col = _match_column(df.columns, ["Close", "Harga", "Price"])
    if adj_col is None and close_col is None:
        raise ValueError("Kolom harga ('Adj Close' atau 'Close') tidak ditemukan.")

    if adj_col is None:
        df["Adj Close"] = pd.to_numeric(df[close_col], errors="coerce")
        warnings_list.append(
            "Kolom 'Adj Close' tidak tersedia; menggunakan kolom 'Close' sebagai harga acuan."
        )
    else:
        df["Adj Close"] = pd.to_numeric(df[adj_col], errors="coerce")

    if close_col is None:
        df["Close"] = df["Adj Close"]
    elif close_col != "Close":
        df["Close"] = pd.to_numeric(df[close_col], errors="coerce")
    else:
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

    for col_name, cands in [("Open", ["Open"]), ("High", ["High"]), ("Low", ["Low"]), ("Volume", ["Volume"])]:
        matched = _match_column(df.columns, cands)
        if matched is not None:
            df[col_name] = pd.to_numeric(df[matched], errors="coerce")
        elif col_name == "Volume":
            df[col_name] = 0
        else:
            df[col_name] = df["Close"]

    df["Date"] = pd.to_datetime(df[date_col], errors="coerce")
    if df["Date"].dt.tz is not None:
        df["Date"] = df["Date"].dt.tz_localize(None)

    initial_len = len(df)
    dup_count = int(df.duplicated(subset=["Date"]).sum())
    df = df.dropna(subset=["Date", "Adj Close"])
    df = df[df["Adj Close"] > 0]
    df = df.drop_duplicates(subset=["Date"], keep="last")
    df = df.sort_values("Date").reset_index(drop=True)

    dropped = initial_len - len(df)
    if dropped > 0:
        warnings_list.append(
            f"Membersihkan {dropped} baris tidak valid/duplikat tanggal/harga <= 0 sebelum simulasi."
        )

    if len(df) < min_rows:
        raise ValueError(
            f"Jumlah observasi valid hanya {len(df)} baris. Diperlukan minimal {min_rows} hari "
            f"perdagangan (~1 tahun) agar estimasi parameter GBM stabil."
        )

    if len(df) < 750:
        warnings_list.append(
            f"Rentang data berjumlah {len(df)} hari perdagangan (< 3 tahun / ~750 hari). "
            "Estimasi drift dan volatilitas lebih sensitif terhadap kondisi pasar jangka pendek."
        )

    split_idx = int(len(df) * train_ratio)
    if split_idx < 30 or (len(df) - split_idx) < min_test_rows:
        raise ValueError(
            f"Pembagian latih/uji tidak mencukupi (uji hanya {len(df) - split_idx} hari; minimal {min_test_rows} hari)."
        )

    df["Log_Return"] = np.log(df["Adj Close"] / df["Adj Close"].shift(1))
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()

    meta = {
        "source": source_label,
        "n_obs": len(df),
        "n_train": len(train),
        "n_test": len(test),
        "dup_count": dup_count,
        "missing_before_clean": dropped,
        "start_date": str(df["Date"].iloc[0].date()),
        "end_date": str(df["Date"].iloc[-1].date()),
    }
    return df, train, test, warnings_list, meta


def load_ko_default() -> pd.DataFrame:
    """Load the bundled Coca-Cola (KO) benchmark dataset."""
    if not DEFAULT_KO_PATH.exists():
        raise FileNotFoundError(f"Dataset default tidak ditemukan di {DEFAULT_KO_PATH}")
    return pd.read_csv(DEFAULT_KO_PATH)


def fetch_yahoo_stock(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Download historical daily stock data from Yahoo Finance via yfinance."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("Library 'yfinance' belum terpasang. Jalankan: pip install yfinance") from exc

    clean_ticker = ticker.strip().upper()
    if not clean_ticker:
        raise ValueError("Kode ticker saham tidak boleh kosong (contoh: KO, AAPL, BBCA.JK).")

    df = yf.download(
        clean_ticker,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )
    if df is None or df.empty:
        raise ValueError(
            f"Data untuk ticker '{clean_ticker}' pada rentang {start_date} s.d. {end_date} tidak ditemukan."
        )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    return df.reset_index()
