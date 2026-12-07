def expected_score(rating_a, rating_b):
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


def update_rating(rating, expected, actual, k=20):
    return rating + k * (actual - expected)

def expected_home_score(home_rating, away_rating, home_advantage=100):
    adjusted_home = home_rating + home_advantage

    return expected_score(adjusted_home, away_rating)

def update_match_ratings(home_rating, away_rating, home_result, k=20, home_advantage=100):
    expected_home = expected_home_score(
        home_rating, away_rating, home_advantage
    )

    home_new = update_rating(home_rating, expected_home, home_result, k)
    away_new = update_rating(away_rating, 1 - expected_home, 1 - home_result, k)

    return home_new, away_new

home_new, away_new = update_match_ratings(1500, 1500, 1)

print(home_new)
print(away_new)