import pandas as pd

# Load Elo features
df = pd.read_csv("data/processed/elo_features.csv")

df["date"] = pd.to_datetime(df["date"])

# Define chronological periods
train_end = "2020-06-30"
validation_end = "2022-06-30"
test_end = "2025-06-30"

# Split the dataset
train_df = df[df["date"] <= train_end].copy()

validation_df = df[
    (df["date"] > train_end)
    & (df["date"] <= validation_end)
].copy()

test_df = df[
    (df["date"] > validation_end)
    & (df["date"] <= test_end)
].copy()

# Display split information
datasets = {
    "Training": train_df,
    "Validation / Calibration": validation_df,
    "Final Testing": test_df
}

for name, data in datasets.items():
    print(f"\n{name}")
    print("-" * 35)
    print("Matches:", len(data))
    print("Start date:", data["date"].min())
    print("End date:", data["date"].max())

# Check that periods do not overlap
assert train_df["date"].max() < validation_df["date"].min()
assert validation_df["date"].max() < test_df["date"].min()

print("\nChronological split verified!")