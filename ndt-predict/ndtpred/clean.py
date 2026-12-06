"""Turn long-format TCPInfo snapshots into validated per-test time series.

Input: one row per snapshot with the columns produced by sql/extract_snapshots.sql.
Output: dict test_id -> TestSeries, plus an exclusion-count table.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class TestSeries:
    test_id: str
    date: pd.Timestamp
    asn: int
    t: np.ndarray            # seconds since first snapshot's clock origin (server ElapsedTime)
    bytes_acked: np.ndarray  # cumulative
    bytes_retrans: np.ndarray  # cumulative (NaN if missing)
    rtt_ms: np.ndarray
    rttvar_ms: np.ndarray
    meta: dict = field(default_factory=dict)


@dataclass
class CleanConfig:
    min_snapshots: int = 20
    min_duration_s: float = 6.0
    max_null_frac: float = 0.10


def clean_snapshots(df: pd.DataFrame, cfg: CleanConfig = CleanConfig()):
    """Validate each test. Returns (tests, exclusions_df, spacing_df).

    Rules (each rejection is counted once, first failing rule wins):
      * too_few_snapshots       fewer than cfg.min_snapshots rows
      * missing_fields          > max_null_frac of rows lack time or BytesAcked
      * non_monotonic_time      ElapsedTime decreases
      * counter_reset           BytesAcked decreases
      * too_short               last snapshot earlier than cfg.min_duration_s
    Duplicate timestamps are collapsed (keep last). No interpolation happens here.
    """
    df = df.copy()
    df["time_us"] = df["tcp_elapsed_us"].where(df["tcp_elapsed_us"].notna(), df["app_elapsed_us"])
    reasons: dict[str, int] = {}
    tests: dict[str, TestSeries] = {}
    spacing = []

    def reject(r):
        reasons[r] = reasons.get(r, 0) + 1

    n_in = df["id"].nunique()
    for tid, g in df.sort_values(["id", "seq"]).groupby("id", sort=False):
        if len(g) < cfg.min_snapshots:
            reject("too_few_snapshots"); continue
        ok = g["time_us"].notna() & g["bytes_acked"].notna()
        if (~ok).mean() > cfg.max_null_frac:
            reject("missing_fields"); continue
        g = g[ok]
        t = g["time_us"].to_numpy(float) / 1e6
        b = g["bytes_acked"].to_numpy(float)
        if np.any(np.diff(t) < 0):
            reject("non_monotonic_time"); continue
        if np.any(np.diff(b) < 0):
            reject("counter_reset"); continue
        # collapse duplicate timestamps (keep last)
        keep = np.r_[np.diff(t) > 0, True]
        g, t, b = g[keep], t[keep], b[keep]
        if len(g) < cfg.min_snapshots:
            reject("too_few_snapshots"); continue
        if t[-1] < cfg.min_duration_s:
            reject("too_short"); continue
        r = g["bytes_retrans"].to_numpy(float)
        if np.all(np.isnan(r)):
            r = np.full_like(b, np.nan)
        else:
            r = pd.Series(r).ffill().fillna(0).to_numpy()
            r = np.maximum.accumulate(r)
        rtt = pd.Series(g["rtt_us"].to_numpy(float) / 1e3).ffill().to_numpy()
        rttvar = pd.Series(g["rttvar_us"].to_numpy(float) / 1e3).ffill().to_numpy()
        tests[tid] = TestSeries(
            test_id=tid, date=pd.Timestamp(g["date"].iloc[0]), asn=int(g["asn"].iloc[0]),
            t=t, bytes_acked=b, bytes_retrans=r, rtt_ms=rtt, rttvar_ms=rttvar,
            meta={"summary_mbps": float(g["summary_mbps"].iloc[0]) if "summary_mbps" in g else np.nan},
        )
        dt = np.diff(t)
        spacing.append(pd.DataFrame({"id": tid, "asn": int(g["asn"].iloc[0]), "dt_s": dt}))

    excl = pd.DataFrame(
        [{"reason": "input_tests", "count": n_in}]
        + [{"reason": k, "count": v} for k, v in sorted(reasons.items())]
        + [{"reason": "kept", "count": len(tests)}]
    )
    spacing_df = pd.concat(spacing, ignore_index=True) if spacing else pd.DataFrame(columns=["id", "asn", "dt_s"])
    return tests, excl, spacing_df
