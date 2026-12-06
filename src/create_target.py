import pandas as pd

matches = pd.read_csv(
    "data/raw/matches.csv",
    low_memory=False
)

# Filter National League
nl = matches[
    matches["competition_name"] == "English National League"
].copy()

# Remove matches without dates
nl["date"] = pd.to_datetime(nl["date"], errors="coerce")
nl = nl.dropna(subset=["date"])

# Create the target variable
nl["result"] = "D"

nl.loc[
    nl["home_goals"] > nl["away_goals"], "result"
] = "H"

nl.loc[
    nl["home_goals"] < nl["away_goals"], "result"
] = "A"

# Display results
print("--- TARGET VARIABLE ---")
print(nl[[
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "result"
]].head(10))

print("\n--- RESULT COUNTS ---")
print(nl["result"].value_counts())

print("\n--- TOTAL DATED MATCHES ---")
print(len(nl))
# Sort matches chronologically
nl = nl.sort_values("date").reset_index(drop=True)

# Save processed dataset
nl.to_csv(
    "data/processed/national_league.csv",
    index=False
)

print("\nProcessed dataset saved successfully!")
print("Total matches:", len(nl))
print("Date range:", nl["date"].min(), "to", nl["date"].max())