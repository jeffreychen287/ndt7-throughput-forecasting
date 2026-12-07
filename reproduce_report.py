"""Rescore the frozen course report from its v1.0-report release asset."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
METHODS = ["persistence", "mean", "forest", "transformer"]


def balanced(frame, values):
    return values.groupby(frame.test_id).mean().mean()


def forecast_table(frame):
    rows = []
    for name in METHODS:
        error = (frame[name] - frame.target).abs()
        rows.append((name, balanced(frame, error), error.quantile(.9),
                     balanced(frame, error / frame["mean"].clip(lower=1))))
    return pd.DataFrame(rows, columns=["method", "mae", "p90", "scaled"])


def paired_intervals(frame, direction):
    """Resample whole dates, pairing candidate and baseline on each test."""
    scores = frame[METHODS].sub(frame.target, axis=0).abs()
    by_test = scores.groupby([frame.date, frame.test_id]).mean()
    totals = by_test.groupby(level=0).sum()
    counts = by_test.groupby(level=0).size().to_numpy()
    draws = np.random.default_rng(2025).integers(0, len(counts), (5000, len(counts)))
    baselines = ["mean"] if direction == "download" else ["mean", "persistence"]
    rows = []
    for model in ["forest", "transformer"]:
        for base in baselines:
            delta = (totals[base] - totals[model]).to_numpy()
            samples = delta[draws].sum(axis=1) / counts[draws].sum(axis=1)
            lo, hi = np.quantile(samples, [.025, .975])
            rows.append((model, base, delta.sum()/counts.sum(), lo, hi))
    return pd.DataFrame(rows, columns=["model", "baseline", "reduction", "lo", "hi"])


def feature_table(frame):
    rows = []
    for model in ["forest", "transformer"]:
        for mode in ["masked_rate", "rtt", "retrans", "both", "rate"]:
            errs = (frame[f"{mode}_{model}"] - frame.target).abs()
            for group, mask in [("all", frame.cv >= 0), ("low", frame.cv < .25), ("high", frame.cv >= .25)]:
                rows.append((model, mode, group, balanced(frame[mask], errs[mask])))
    return pd.DataFrame(rows, columns=["model", "input_set", "volatility", "mae"])


def stopping_table(frame):
    frame = frame.assign(split=np.where(frame.date.str[5:7] == "09", "development", "test"))
    assert frame.groupby("test_id").size().eq(9).all()
    assert frame.never.equals(frame.seconds_saved.eq(0))
    stats = frame.groupby(["split", "family", "setting"]).agg(
        tests=("test_id", "size"), seconds=("seconds_saved", "mean"),
        fraction=("fraction_saved", "mean"), mae=("ae", "mean"),
        relative=("relative_error", "mean"), p90=("relative_error", lambda x: x.quantile(.9)),
        never=("never", "sum")).reset_index()
    chosen = {}
    for family, group in stats.query("split == 'development'").groupby("family"):
        feasible = group[group.relative <= .05]
        idx = feasible.seconds.idxmax() if len(feasible) else group.relative.idxmin()
        chosen[family] = group.loc[idx, "setting"]
    stats["chosen"] = stats.family.map(chosen).eq(stats.setting)
    return stats


def departures(frame):
    ref = frame["mean"]
    delta = frame["last"] - ref
    groups = pd.cut(delta / ref.clip(lower=1), [-np.inf, -.2, .2, np.inf],
                    labels=["below", "near", "above"])
    values = pd.DataFrame(dict(last_offset=delta, future_offset=frame.target-ref,
                               smoothing_gain=(frame["last"]-frame.target).abs()-(ref-frame.target).abs(),
                               toward=((frame.target-frame["last"])*delta < 0).astype(float)))
    return values.groupby([groups, frame.test_id], observed=True).mean().groupby(level=0, observed=True).mean()


def trace_figure(download, out):
    info = json.loads((ROOT / "example/figure1.json").read_text())
    raw = pd.read_csv(ROOT / "example/figure1.csv")
    t, b = raw.elapsed_us.to_numpy()/1e6, raw.bytes_acked.to_numpy()
    anchor = info["forecast_elapsed_us"]/1e6
    i = np.flatnonzero(t == anchor).item()
    last = (b[i]-b[i-1]) * 8e-6 / (t[i]-t[i-1])
    mean = (b[i]-np.interp(anchor-1, t[:i+1], b[:i+1]))*8e-6
    target = (np.interp(anchor+1, t, b)-b[i])*8e-6
    row = download[(download.test_id == info["test_id"]) & (download.t_anchor == anchor)].iloc[0]
    np.testing.assert_allclose([last, mean, target], row[["last","mean","target"]].astype(float), rtol=2e-6)
    fig, ax = plt.subplots()
    ax.stairs(np.diff(b[:i+1])*8e-6/np.diff(t[:i+1]), t[:i+1], baseline=None,
              color="#a95b24", label=f"Latest interval ({last:.0f} Mbps)")
    ax.hlines(mean, anchor-1, anchor, color="#08766b", lw=3, label=f"Past mean ({mean:.0f} Mbps)")
    ax.hlines(target, anchor, anchor+1, color="#364c88", lw=3, label=f"Next mean ({target:.0f} Mbps)")
    ax.axvline(anchor, color="grey", ls="--")
    ax.set(xlim=(4, anchor+1.1), ylim=(400,800), xlabel="Elapsed time (s)", ylabel="Throughput (Mbps)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "figure1.png")
    plt.close(fig)


def run(bundle, out):
    expected_hash = (ROOT / "report-data.sha256").read_text().split()[0]
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != expected_hash:
        raise ValueError("Data checksum differs from the published v1.0-report asset")
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(bundle) as archive:
        def read(name):
            with archive.open(name + ".parquet") as f:
                return pd.read_parquet(f)
        down = read("downloads")
        for direction, frame in [("download", down), ("upload", read("uploads"))]:
            table = forecast_table(frame)
            ref = pd.read_csv(ROOT / "followup/transfer_scores.csv").query(
                "direction == @direction and axis == 'all'").iloc[0]
            np.testing.assert_allclose(table.mae, [ref[m+"_ae"] for m in METHODS], rtol=1e-6)
            assert (len(frame),frame.test_id.nunique()) == (ref.windows,ref.tests)
            print(direction, "MAE (Mbps)", dict(zip(table.method, table.mae.round(2))))
            table.to_csv(out / f"{direction}_scores.csv", index=False)
            intervals = paired_intervals(frame, direction)
            if direction == "download":
                saved = pd.read_csv(ROOT / "final/paired_day_intervals.csv").query("group == 'all'").set_index("model")
                expected = -saved.loc[intervals.model, ["delta_vs_mean", "hi", "lo"]].to_numpy()
            else:
                saved = pd.read_csv(ROOT / "followup/upload_paired.csv").set_index(["model", "baseline"])
                expected = saved.loc[list(zip(intervals.model, intervals.baseline)), ["reduction", "lo", "hi"]].to_numpy()
            np.testing.assert_allclose(intervals[["reduction", "lo", "hi"]], expected, atol=2e-5)
            intervals.to_csv(out / f"{direction}_bootstrap.csv", index=False)
        tcp = feature_table(read("tcp"))
        keys = ["model","input_set","volatility"]
        ref = pd.read_csv(ROOT / "followup/incremental.csv")
        np.testing.assert_allclose(tcp.sort_values(keys).mae, ref.sort_values(keys).mae, rtol=1e-6)
        tcp.to_csv(out / "table2.csv", index=False)
        thin = read("thinning")
        vals = thin[["full_last","full_mean","thin_last","thin_mean"]].sub(thin.target, axis=0).abs()
        thinning = balanced(thin, vals)
        np.testing.assert_allclose(thinning, pd.read_csv(ROOT / "followup/thinning.csv").set_index("method").loc[thinning.index,"mae"])
        thinning.to_csv(out / "thinning.csv", header=["mae"])
        policy = stopping_table(read("policies"))
    ref = pd.read_csv(ROOT / "followup/policies.csv")
    pd.testing.assert_frame_equal(policy, ref, check_dtype=False, rtol=1e-6)
    chosen = policy.query("split == 'test' and chosen")
    chosen.to_csv(out / "table3.csv", index=False)
    trace_figure(down, out)
    dep = departures(down)
    np.testing.assert_allclose(dep, pd.read_csv(ROOT / "followup/departures.csv")[dep.columns], rtol=1e-5)
    dep.to_csv(out / "departures.csv")
    ax = dep[["last_offset","future_offset"]].plot.bar(rot=0, color=["#a95b24","#08766b"])
    ax.set(xlabel="Latest rate relative to past mean", ylabel="Offset from past mean (Mbps)")
    ax.legend(["Latest interval","Following second"])
    ax.figure.tight_layout()
    ax.figure.savefig(out / "figure2.png")
    plt.close(ax.figure)
    fig, ax = plt.subplots()
    for family, g in policy.query("split == 'test'").groupby("family"):
        g = g.sort_values("seconds")
        ax.plot(g.seconds, 100*g.relative, ".-", label=family)
        selected = g[g.chosen]
        ax.scatter(selected.seconds, 100*selected.relative, facecolors="none", edgecolors="black", s=100)
    ax.set(xlabel="Seconds saved per test", ylabel="Mean relative error (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "figure3.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("report-data.zip"))
    parser.add_argument("--out", type=Path, default=Path("reproduced"))
    args = parser.parse_args()
    run(args.data, args.out)
