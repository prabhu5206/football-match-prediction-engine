import pandas as pd

matches = pd.read_csv("data/raw/matches.csv")

# Filter English National League
nl = matches[
    matches["competition_name"] == "English National League"
].copy()

# Convert dates
nl["date"] = pd.to_datetime(nl["date"], errors="coerce")

print("--- NATIONAL LEAGUE DATA QUALITY ---")

# Missing dates
print("\nMissing dates:")
print(nl["date"].isna().sum())

# Duplicate match IDs
print("\nDuplicate match IDs:")
print(nl["match_id"].duplicated().sum())

# Duplicate fixtures on the same date
duplicate_fixtures = nl.duplicated(
    subset=["date", "home_team", "away_team"]
)

print("\nDuplicate date + fixture combinations:")
print(duplicate_fixtures.sum())

# Invalid scores
invalid_scores = nl[
    (nl["home_goals"] < 0) |
    (nl["away_goals"] < 0)
]

print("\nMatches with invalid scores:")
print(len(invalid_scores))

# Same team playing against itself
same_team = nl[nl["home_team"] == nl["away_team"]]

print("\nMatches where home and away teams are identical:")
print(len(same_team))

# Result distribution
nl["result"] = "Draw"
nl.loc[nl["home_goals"] > nl["away_goals"], "result"] = "Home Win"
nl.loc[nl["home_goals"] < nl["away_goals"], "result"] = "Away Win"

print("\n--- RESULT DISTRIBUTION ---")
print(nl["result"].value_counts())
print("\nResult percentages:")
print((nl["result"].value_counts(normalize=True) * 100).round(2))