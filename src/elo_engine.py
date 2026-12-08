
import pandas as pd

from elo import expected_home_score, update_rating


def run_elo():
    df = pd.read_csv("data/processed/national_league.csv")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    ratings = {}

    K = 20
    HOME_ADVANTAGE = 100

    for date, daily_matches in df.groupby("date", sort=True):

        # Store rating changes without applying them immediately
        
        daily_updates = {}

        # Snapshot ratings at the start of the date
        starting_ratings = ratings.copy()

        for _, match in daily_matches.iterrows():

            home = match["home_team"]
            away = match["away_team"]

            home_rating = starting_ratings.get(home, 1500)
            away_rating = starting_ratings.get(away, 1500)

            expected_home = expected_home_score(
                home_rating, away_rating, HOME_ADVANTAGE
            )

            if match["result"] == "H":
                actual_home = 1
            elif match["result"] == "D":
                actual_home = 0.5
            else:
                actual_home = 0

            home_change = K * (actual_home - expected_home)
            away_change = -home_change

            daily_updates[home] = daily_updates.get(home, 0) + home_change
            daily_updates[away] = daily_updates.get(away, 0) + away_change

        # Apply accumulated changes after all matches on this date
        for team, change in daily_updates.items():
            ratings[team] = starting_ratings.get(team, 1500) + change

    print("Elo engine completed!")
    print(f"Total teams: {len(ratings)}")

    print("\nTop 10 teams by Elo rating:")

    top_teams = sorted(
        ratings.items(),
        key=lambda x: x[1],
        reverse=True
    )

    for team, rating in top_teams[:10]:
        print(f"{team}: {rating:.2f}")


if __name__ == "__main__":
    run_elo()
