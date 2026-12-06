# Football Match Prediction & Probability Calibration Engine

An end-to-end machine learning project to predict football match outcomes using historical match data, team strength ratings, statistical modelling, and probability calibration.

The goal is not just to predict whether a team wins, draws, or loses, but to estimate meaningful probabilities for all three outcomes and evaluate how reliable those probabilities are.

## Project Objectives

- Predict match outcomes: Home Win, Draw, and Away Win (1X2).
- Build an Elo rating system from scratch.
- Explore statistical goal-modelling approaches, including Poisson models.
- Compare machine learning models such as Logistic Regression and Random Forest.
- Evaluate predictions using Log Loss, Brier Score, and Ranked Probability Score.
- Investigate probability calibration and reliability diagrams.
- Use chronological validation to avoid future-data leakage.

## Dataset

**World Football Database: Historical Match Results**

- Author: Matt Crawford
- Source: [Hugging Face Dataset](https://huggingface.co/datasets/mattcrawford/world-football-match-results)
- License: CC BY 4.0
- Dataset DOI: [10.5281/zenodo.24420784](https://doi.org/10.5281/zenodo.24420784)

This project currently focuses on the **English National League**.

### Processed Dataset Snapshot

| Property | Value |
|---|---:|
| Competition | English National League |
| Seasons covered | 2005–06 to 2025–26 |
| Dated matches retained | 10,955 |
| Earliest retained match | 13 August 2005 |
| Latest retained match | 30 December 2025 |
| Missing-date records excluded | 8 |

The 2025–26 season is incomplete in this snapshot and will not be treated as a complete season.

Dataset attribution: Matt Crawford, World Football Database. Licensed under CC BY 4.0.

## Data Exploration & Preparation

The initial data investigation included:

- Inspecting dataset dimensions, columns, data types, and missing values.
- Analysing competition coverage and season-wise match counts.
- Examining the number of unique teams per season.
- Checking season completeness.
- Identifying missing match dates.
- Checking duplicate match IDs and duplicate fixtures.
- Validating match scores and home/away team consistency.
- Creating the target variable from full-time scores.

### Target Variable

The prediction target is derived from the final match score:

| Condition | Label |
|---|---|
| Home goals > Away goals | H — Home Win |
| Home goals = Away goals | D — Draw |
| Home goals < Away goals | A — Away Win |

### Processed Outcome Distribution

| Outcome | Matches |
|---|---:|
| Home Win | 4,727 |
| Away Win | 3,411 |
| Draw | 2,817 |
| **Total** | **10,955** |

## Planned Modelling Approaches

The following approaches are planned; they have not yet been implemented or evaluated.

1. Historical outcome-frequency baseline
2. Elo rating system
3. Poisson goal model
4. Logistic Regression
5. Random Forest

## Evaluation Strategy

Model evaluation will prioritise probability quality rather than accuracy alone.

Planned metrics:

- Log Loss
- Multiclass Brier Score
- Ranked Probability Score (RPS)
- Reliability diagrams
- Calibration analysis

Validation will follow chronological, walk-forward evaluation. Features will use only information available before each match.

## Project Structure

```text
football-prediction-engine/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── src/
│   ├── competition_analysis.py
│   ├── create_target.py
│   ├── inspect_data.py
│   ├── investigate_missing_dates.py
│   └── validate_matches.py
│
├── models/
├── reports/
├── app/
├── tests/
│
├── .gitignore
└── readme.MD
```

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Matplotlib
- Seaborn
- Streamlit
- Git and GitHub

## Current Progress

- [x] Python environment setup
- [x] Dataset acquisition
- [x] Initial exploratory data analysis
- [x] Competition selection
- [x] Season coverage analysis
- [x] Missing-date investigation
- [x] Match validation
- [x] Target variable creation
- [x] Initial GitHub publication
- [ ] Elo rating engine
- [ ] Poisson model
- [ ] Machine learning models
- [ ] Walk-forward evaluation
- [ ] Probability calibration
- [ ] Streamlit dashboard
- [ ] Final documentation and model report

## Project Philosophy

The focus is on building a reproducible and statistically sound prediction pipeline.

No model performance claims will be made before proper chronological testing. Probability estimates will be evaluated for both predictive quality and calibration.

---

**Status:** Data preparation completed. Modelling phase upcoming.
