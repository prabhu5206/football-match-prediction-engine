
import pandas as pd

df = pd.read_csv("data/processed/elo_features.csv")

print("Total rows:", len(df))
print("Duplicate match IDs:", df["match_id"].duplicated().sum())
print("Missing values:", df.isnull().sum().sum())
print("Dates sorted:", df["date"].is_monotonic_increasing)

# Check that Elo difference is calculated correctly
difference_check = (
    df["elo_difference"]
    == df["home_elo"] - df["away_elo"]
).all()

print("Elo differences correct:", difference_check)

# Check that all first-day teams start at 1500
first_date = df["date"].min()
first_day = df[df["date"] == first_date]

initial_ratings_correct = (
    (first_day["home_elo"] == 1500)
    & (first_day["away_elo"] == 1500)
).all()

print("Initial ratings correct:", initial_ratings_correct)

# Check result labels
print("\nResult distribution:")
print(df["result"].value_counts())

# Check same-day ratings are consistent for each team
home = df[["date", "home_team", "home_elo"]].rename(
    columns={"home_team": "team", "home_elo": "elo"}
)

away = df[["date", "away_team", "away_elo"]].rename(
    columns={"away_team": "team", "away_elo": "elo"}
)

team_ratings = pd.concat([home, away])

daily_variation = (
    team_ratings.groupby(["date", "team"])["elo"].nunique().gt(1).sum()
)

print("\nInconsistent same-day team ratings:", daily_variation)
