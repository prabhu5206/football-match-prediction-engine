import math


def poisson_probability(goals, expected_goals):
    probability = (
        math.exp(-expected_goals)
        * expected_goals ** goals
        / math.factorial(goals)
    )

    return probability
def scoreline_matrix(home_xg, away_xg, max_goals=5):

    matrix = []

    for home_goals in range(max_goals + 1):

        row = []

        for away_goals in range(max_goals + 1):

            home_prob = poisson_probability(
                home_goals, home_xg
            )

            away_prob = poisson_probability(
                away_goals, away_xg
            )

            scoreline_prob = home_prob * away_prob

            row.append(scoreline_prob)

        matrix.append(row)

    return matrix
def match_outcome_probabilities(matrix):

    home_win = 0
    draw = 0
    away_win = 0

    for home_goals in range(len(matrix)):

        for away_goals in range(len(matrix[home_goals])):

            probability = matrix[home_goals][away_goals]

            if home_goals > away_goals:
                home_win += probability

            elif home_goals == away_goals:
                draw += probability

            else:
                away_win += probability

    return home_win, draw, away_win