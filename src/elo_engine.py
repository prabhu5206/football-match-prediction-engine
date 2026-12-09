
import pandas as pd

from elo import expected_home_score


def run_elo():
    # Load historical matches
    df = pd.read_csv("data/processed/national_league.csv")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "match_id"]).reset_index(drop=True)

    # Elo settings
    ratings = {}
    K = 20
    HOME_ADVANTAGE = 100

    # Store pre-match features
    match_features = []

    # Process matches date by date
    for date, daily_matches in df.groupby("date", sort=True):

        # Snapshot ratings before this date
        starting_ratings = ratings.copy()

        # Accumulate rating changes
        daily_updates = {}

        for _, match in daily_matches.iterrows():

            home = match["home_team"]
            away = match["away_team"]

            home_rating = starting_ratings.get(home, 1500)
            away_rating = starting_ratings.get(away, 1500)

            # Calculate expected home score before the match
            expected_home = expected_home_score(
                home_rating,
                away_rating,
                HOME_ADVANTAGE
            )

            # Save pre-match information
            match_features.append({
                "match_id": match["match_id"],
                "date": date,
                "home_team": home,
                "away_team": away,
                "home_elo": home_rating,
                "away_elo": away_rating,
                "elo_difference": home_rating - away_rating,
                "expected_home_score": expected_home,
                "result": match["result"]
            })

            # Determine actual home score
            if match["result"] == "H":
                actual_home = 1
            elif match["result"] == "D":
                actual_home = 0.5
            else:
                actual_home = 0

            # Calculate rating changes
            home_change = K * (actual_home - expected_home)
            away_change = -home_change

            # Accumulate changes for teams playing multiple matches
            daily_updates[home] = daily_updates.get(home, 0) + home_change
            daily_updates[away] = daily_updates.get(away, 0) + away_change

        # Update ratings after the entire date is processed
        for team, change in daily_updates.items():
            ratings[team] = starting_ratings.get(team, 1500) + change

    # Convert saved features into a DataFrame
    features_df = pd.DataFrame(match_features)

    # Save the pre-match feature dataset
    features_df.to_csv(
        "data/processed/elo_features.csv",
        index=False
    )

    print("Pre-match Elo feature generation completed!")
    print(f"Total matches: {len(features_df)}")
    print(f"Total teams: {len(ratings)}")

    print("\nFirst 5 pre-match records:")
    print(features_df.head().to_string(index=False))

    print("\nSaved to: data/processed/elo_features.csv")


if __name__ == "__main__":
    run_elo()
