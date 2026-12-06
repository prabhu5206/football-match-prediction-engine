import pandas as pd

# Load the dataset
matches = pd.read_csv("data/raw/matches.csv")
competitions = pd.read_csv("data/raw/competitions.csv")
teams = pd.read_csv("data/raw/teams.csv")

# 1. Dataset dimensions
print("\n--- DATASET SIZE ---")
print(f"Total matches: {matches.shape[0]}")
print(f"Total columns: {matches.shape[1]}")

# 2. Column names
print("\n--- COLUMNS ---")
print(matches.columns.tolist())

# 3. First five matches
print("\n--- FIRST FIVE MATCHES ---")
print(matches.head())

# 4. Missing values
print("\n--- MISSING VALUES ---")
print(matches.isnull().sum())

# 5. Competition distribution
print("\n--- TOP 15 COMPETITIONS ---")
print(matches["competition_name"].value_counts().head(15))

# 6. Date range
print("\n--- DATE RANGE ---")
print("Earliest match:", matches["date"].min())
print("Latest match:", matches["date"].max())

# 7. Dataset information
print("\n--- DATA TYPES ---")
print(matches.dtypes)