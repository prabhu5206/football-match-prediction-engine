import pandas as pd

# Load Elo features
df = pd.read_csv("data/processed/elo_features.csv")

# Convert date column
df["date"] = pd.to_datetime(df["date"])

print("Dataset shape:", df.shape)

print("\nFirst 5 records:")
print(df.head())

print("\nElo difference statistics:")
print(df["elo_difference"].describe())

# Group matches by actual result
result_analysis = df.groupby("result")["elo_difference"].agg(
    ["count", "mean", "median", "std"]
)

print("\nElo Difference by Match Result:")
print(result_analysis)

# Create Elo difference categories
bins = [-float("inf"), -150, -75, 0, 75, 150, float("inf")]

labels = [
    "Below -150",
    "-150 to -75",
    "-75 to 0",
    "0 to 75",
    "75 to 150",
    "Above 150"
]

df["elo_group"] = pd.cut(
    df["elo_difference"],
    bins=bins,
    labels=labels
)

# Calculate outcome frequencies
elo_analysis = pd.crosstab(
    df["elo_group"],
    df["result"],
    normalize="index"
) * 100

print("\nOutcome percentages by Elo difference:")
print(elo_analysis.round(2))

import matplotlib.pyplot as plt

elo_analysis.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Match Outcomes by Elo Difference")
plt.xlabel("Home Team Elo Advantage")
plt.ylabel("Percentage of Matches")
plt.xticks(rotation=30)
plt.legend(title="Match Result")
plt.tight_layout()

plt.show()