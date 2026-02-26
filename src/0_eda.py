# %%
import polars as pl
import seaborn as sns
import matplotlib.pyplot as plt
from icecream import ic
from pathlib import Path
from adjustText import adjust_text
import networkx as nx

# %% Path resolution
CWD = Path(__file__).resolve().parent if "__file__" in locals() else Path.cwd()
PRJ = CWD.parent if CWD.name == "src" else CWD
DATA_DIR = PRJ / "data"
MODELS_DIR = PRJ / "models"

# %% Load data
og_lf = pl.scan_csv(
    DATA_DIR / "workshop_km.csv",
    encoding="utf8-lossy",
    has_header=False,
    new_columns=["datetime", "q", "user", "text"],
    schema={
        "datetime": pl.Datetime,
        "q": pl.String,
        "user": pl.String,
        "text": pl.String,
    },
)
n_cols = len(og_lf.collect_schema().names())
n_rows = og_lf.select(pl.len()).collect().item()
ic(n_cols, n_rows)
og_lf.head().collect()

# %% EDA
# ---- EDA ----
lf = og_lf.select(
    pl.col("datetime")
    .str.to_datetime(
        "%a %b %d %H:%M:%S PDT %Y",
        time_zone="America/Los_Angeles",  # PDT time zone
    )
    .alias("ts")
)

# %% 1. Schema / nulls ========================================================
print(lf.collect_schema())

null_count = lf.select(pl.col("ts").null_count()).collect()
print("Nulls:", null_count)

# 2. Min / max / range
stats = lf.select(
    [
        pl.col("ts").min().alias("min"),
        pl.col("ts").max().alias("max"),
        (pl.col("ts").max() - pl.col("ts").min()).alias("range"),
        pl.col("ts").count().alias("non_null_count"),
    ]
).collect()
print(stats)

# 3. Extract components
components = lf.with_columns(
    [
        pl.col("ts").dt.year().alias("year"),
        pl.col("ts").dt.month().alias("month"),
        pl.col("ts").dt.weekday().alias("weekday"),  # 0=Mon
        pl.col("ts").dt.hour().alias("hour"),
    ]
).collect()
print(components)

# 4. Count by month
by_month = (
    lf.with_columns(pl.col("ts").dt.month().alias("month"))
    .group_by("month")
    .agg(pl.len().alias("count"))
    .sort("month")
    .collect()
)
print(by_month)

# 5. Gap between consecutive events
gaps = (
    lf.sort("ts")
    .with_columns((pl.col("ts") - pl.col("ts").shift(1)).alias("gap"))
    .collect()
)
print(gaps)

# %% Viz ========================================================
# Prepare data
df = (
    lf.with_columns(
        [
            pl.col("ts").dt.month().alias("month"),
            pl.col("ts").dt.weekday().alias("weekday"),  # 0=Mon
            pl.col("ts").dt.hour().alias("hour"),
        ]
    )
    .sort("ts")
    .with_columns(
        (pl.col("ts") - pl.col("ts").shift(1)).dt.total_seconds().alias("gap_seconds")
    )
    .collect()
)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. By month
sns.countplot(data=df, x="month", ax=axes[0, 0])
axes[0, 0].set_title("Count by Month")

# 2. By weekday
sns.countplot(data=df, x="weekday", ax=axes[0, 1])
axes[0, 1].set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
axes[0, 1].set_title("Count by Weekday")

# 3. By hour
sns.countplot(data=df, x="hour", ax=axes[1, 0])
axes[1, 0].set_title("Count by Hour")

# 4. Gap histogram
sns.histplot(
    data=df["gap_seconds"].drop_nulls(),
    ax=axes[1, 1],
    bins=50,
    log_scale=True,
)
axes[1, 1].set_title("Gap Histogram (seconds)")
axes[1, 1].set_xlabel("Seconds between events")

plt.tight_layout()
plt.show()

# %%
print(
    'Number of unique values in "q":',
    og_lf.select(pl.col("q").n_unique()).collect().item(),
)
print(
    'Number of unique values in "user":',
    og_lf.select(pl.col("user").n_unique()).collect().item(),
)

# %% Users ===============================================================
user_counts = og_lf.group_by("user").agg(pl.len().alias("activity")).collect()

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 1. Activity distribution (log scale — most users will be low activity)
sns.histplot(data=user_counts, x="activity", bins=50, log_scale=True, ax=axes[0])
axes[0].set_title("User Activity Distribution")

# 2. Top N most active users
top_n = user_counts.sort("activity", descending=True).head(20)
sns.barplot(data=top_n, x="activity", y="user", ax=axes[1])
axes[1].set_title("Top 20 Most Active Users")

# 3. CDF — what % of activity comes from top % of users (power law check)
sorted_counts = user_counts.sort("activity", descending=True)["activity"].to_numpy()
cdf = sorted_counts.cumsum() / sorted_counts.sum()
axes[2].plot(range(len(cdf)), cdf)
axes[2].set_xlabel("# Users")
axes[2].set_ylabel("Cumulative Activity Share")
axes[2].set_title("Activity CDF (Power Law?)")

plt.tight_layout()
plt.show()

# %% Mentions ============================================================
# Extract @mentions
mentions_lf = (
    og_lf.select(pl.col("text").str.extract_all(r"@\w+").alias("mentions"))
    .explode("mentions")
    .filter(pl.col("mentions").is_not_null())
    .with_columns(pl.col("mentions").str.to_lowercase())
)

mention_counts = (
    mentions_lf.group_by("mentions")
    .agg(pl.len().alias("count"))
    .sort("count", descending=True)
    .collect()
)

print(f"Unique mentions: {mention_counts.shape[0]}")
print(mention_counts.head(10))

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 1. Top 20 most mentioned
top20 = mention_counts.head(20)
sns.barplot(data=top20, x="count", y="mentions", ax=axes[0])
axes[0].set_title("Top 20 Most Mentioned")

# 2. Mention frequency distribution (log)
sns.histplot(data=mention_counts, x="count", bins=50, log_scale=True, ax=axes[1])
axes[1].set_title("Mention Frequency Distribution")

# 3. CDF
counts = mention_counts["count"].to_numpy()
sorted_counts = counts[::-1].cumsum() / counts.sum()
axes[2].plot(sorted_counts)
axes[2].set_xlabel("# Mentions (ranked)")
axes[2].set_ylabel("Cumulative Share")
axes[2].set_title("Mention CDF")

plt.tight_layout()
plt.show()

# %% Cross ref with users ===========================================================
# Who mentions the most (by user)
user_mention_counts = (
    og_lf.select(["user", "text"])
    .with_columns(pl.col("text").str.extract_all(r"@\w+").alias("mentions"))
    .with_columns(pl.col("mentions").list.len().alias("mention_count"))
    .group_by("user")
    .agg(pl.col("mention_count").sum().alias("total_mentions"))
    .sort("total_mentions", descending=True)
    .collect()
)
print(user_mention_counts.head(10))

# Build mention pairs
pairs = (
    og_lf.select(["user", "text"])
    .with_columns(pl.col("text").str.extract_all(r"@\w+").alias("mentions"))
    .explode("mentions")
    .filter(pl.col("mentions").is_not_null())
    .with_columns(
        pl.col("mentions").str.strip_chars("@").str.to_lowercase(),
        pl.col("user").str.to_lowercase(),
    )
    .filter(pl.col("user") != pl.col("mentions"))  # no self-mentions
    .group_by(["user", "mentions"])
    .agg(pl.len().alias("weight"))
    .filter(pl.col("weight") >= 15)  # at least 5 connections
    .collect()
)

print(f"Edges after filtering: {pairs.shape[0]}")

# Build graph
G = nx.from_pandas_edgelist(
    pairs,
    source="user",
    target="mentions",
    edge_attr="weight",
    create_using=nx.DiGraph(),
)

print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")

# Layout + draw
fig, ax = plt.subplots(figsize=(16, 16))

# Large graph layouts in networkx
# pos = nx.spring_layout(G, k=0.5, seed=42)  # Fruchterman-Reingold (similar feel)
pos = nx.kamada_kawai_layout(G)  # good for smaller graphs
# pos = nx.spectral_layout(G)                       # fast, less aesthetic

node_size = [G.degree(n) * 50 for n in G.nodes()]
edge_width = [G[u][v]["weight"] * 0.1 for u, v in G.edges()]

nx.draw_networkx_nodes(G, pos, node_size=node_size, alpha=0.7, ax=ax)
nx.draw_networkx_edges(G, pos, width=edge_width, alpha=0.3, arrows=True, ax=ax)
nx.draw_networkx_labels(G, pos, font_size=6, ax=ax)
# Use adjustText to avoid label overlaps
texts = [ax.text(pos[n][0], pos[n][1], n, fontsize=6) for n in G.nodes()]
adjust_text(texts, arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

ax.set_title("Who Mentions Whom (Kamada-Kawai)")
plt.tight_layout()
plt.show()
# %%
