import pandas as pd

# Load matches
matches = pd.read_csv("data/raw/matches.csv")

# Convert dates into proper datetime values
matches["date"] = pd.to_datetime(
    matches["date"], errors="coerce"
)

# Count matches in each competition and season
season_counts = (
    matches.groupby(["competition_name", "season"])
    .size()
    .reset_index(name="matches")
)

# Overall competition summary
summary = (
    matches.groupby("competition_name")
    .agg(
        total_matches=("match_id", "count"),
        first_match=("date", "min"),
        last_match=("date", "max"),
        unique_teams=("home_team", "nunique"),
        seasons=("season", "nunique")
    )
)

# Calculate typical matches per season
median_matches = (
    season_counts.groupby("competition_name")["matches"]
    .median()
    .rename("median_matches_per_season")
)

summary = summary.join(median_matches)

# Display the 15 largest competitions
print("\n--- COMPETITION COVERAGE ---")

print(
    summary.sort_values("total_matches", ascending=False)
    .head(15)
    .to_string()
)

# Inspect missing dates
print("\n--- MISSING DATE RECORDS ---")
print(matches[matches["date"].isna()][
    ["competition_name", "season", "home_team", "away_team"]
].head(10).to_string(index=False))

print("\nTotal missing dates:", matches["date"].isna().sum())

# Check duplicate match IDs
print("\n--- DUPLICATE MATCH IDs ---")
print(matches["match_id"].duplicated().sum())

print("\n--- NATIONAL LEAGUE SEASON COVERAGE ---")

national_league = season_counts[
    season_counts["competition_name"]
    == "English National League"
]

print(
    national_league.sort_values("season").to_string(index=False)
)
# Filter National League matches
nl = matches[
    matches["competition_name"] == "English National League"
].copy()

# Count unique teams across home and away columns
team_counts = (
    nl.groupby("season")
    .apply(
        lambda x: len(
            set(x["home_team"]) | set(x["away_team"])
        ),
        include_groups=False
    )
)

# Print season-wise statistics
print("\n--- TEAM COUNT BY SEASON ---")

print(
    pd.DataFrame({
        "matches": nl.groupby("season").size(),
        "unique_teams": team_counts
    }).to_string()
)
print("\n--- SEASON COMPLETENESS ---")

# Calculate matches and participating teams per season
season_stats = (
    nl.groupby("season")
    .agg(
        actual_matches=("match_id", "count"),
        teams=("home_team", "nunique")
    )
)

# Count teams from both home and away columns
season_stats["teams"] = nl.groupby("season").apply(
    lambda x: len(set(x["home_team"]) | set(x["away_team"])),
    include_groups=False
)

# Calculate expected matches
season_stats["expected_matches"] = (
    season_stats["teams"] * (season_stats["teams"] - 1)
)

# Calculate coverage percentage
season_stats["coverage_pct"] = (
    season_stats["actual_matches"]
    / season_stats["expected_matches"]
    * 100
).round(2)

print(season_stats.to_string())