import pandas as pd

matches = pd.read_csv("data/raw/matches.csv")

# Filter English National League
nl = matches[
    matches["competition_name"] == "English National League"
].copy()

# Convert dates
nl["date"] = pd.to_datetime(nl["date"], errors="coerce")

# Find matches with missing dates
missing = nl[nl["date"].isna()]

print("--- MATCHES WITH MISSING DATES ---")

print(
    missing[
        ["match_id", "season", "home_team",
         "away_team", "home_goals", "away_goals"]
    ].to_string(index=False)
)

print("\n--- MISSING DATES BY SEASON ---")
print(missing["season"].value_counts())