import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from db_client import read_query

OUTDIR = "/eda"
os.makedirs(OUTDIR, exist_ok=True)

print("Starting EDA...")

query = "SELECT * FROM dbo.WindowFeaturesExtended"
rows = read_query(query)
df = pd.DataFrame(rows)
print(f"Retrieved {len(df)} rows")

if df.empty:
    print("DataFrame is empty! Nothing to analyze.")
    exit(0)

# Convert datetimes
if "WindowStart" in df.columns:
    df["WindowStart"] = pd.to_datetime(df["WindowStart"], errors="coerce")
if "WindowEnd" in df.columns:
    df["WindowEnd"] = pd.to_datetime(df["WindowEnd"], errors="coerce")

numeric_cols = [
    "FlowCount", "Pps", "Bps", "EntropySrcIP", "EntropyDstIP", "TopUdpRatio", "SynRatio",
    "UdpPacketRatio", "TcpPacketRatio", "DistinctSrcPorts", "DistinctDstPorts",
    "FlagsSynCount", "FlagsAckCount", "FlagsRstCount",
    "RollingMeanBps", "RollingStdBps", "LogFlowCount", "LogBps", "LogPps"
]
numeric_cols = [c for c in numeric_cols if c in df.columns]

print("\nBasic statistics:")
print(df[numeric_cols].describe().transpose())

# Correlation heatmap
if len(numeric_cols) >= 2:
    corr = df[numeric_cols].corr()
    sns.set_theme(style="whitegrid", font_scale=1.0)
    plt.figure(figsize=(12, 9))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap of WindowFeaturesExtended")
    plt.tight_layout()
    out = os.path.join(OUTDIR, "correlation_heatmap_extended.png")
    plt.savefig(out)
    plt.close()
    print("Saved", out)

# Distributions
for col in numeric_cols:
    plt.figure(figsize=(6, 4))
    sns.histplot(df[col].dropna(), bins=50, kde=True)
    plt.title(f"Distribution of {col}")
    plt.tight_layout()
    fpath = os.path.join(OUTDIR, f"distribution_{col}.png")
    plt.savefig(fpath)
    plt.close()

print(f"Saved distributions to {OUTDIR}/distribution_*.png")

# Outliers IQR summary
print("\nOutlier summary (IQR):")
for col in numeric_cols:
    s = df[col].dropna()
    if s.empty:
        print(f"{col:20s} → skipped (all NaN)")
        continue
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = ((s < lower) | (s > upper)).sum()
    print(f"{col:20s} → {outliers:5d} outliers")

# Window durations
if "WindowStart" in df.columns and "WindowEnd" in df.columns:
    durations = pd.to_datetime(df["WindowEnd"]) - pd.to_datetime(df["WindowStart"])
    print("\nWindow duration (seconds):")
    print(durations.dt.total_seconds().describe())

print("\nEDA completed. All plots saved in", OUTDIR)