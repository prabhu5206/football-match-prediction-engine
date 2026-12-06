# Football Match Prediction & Probability Calibration Engine

An end-to-end machine learning project for predicting football match outcomes using historical match data, team strength ratings, statistical modelling and probability calibration.

**Current status:** Data exploration and preprocessing completed. Elo rating engine is the next development milestone.

## 1. Project Overview

The objective is to develop a football match prediction system that estimates the probabilities of three possible outcomes:

- **H:** Home win
- **D:** Draw
- **A:** Away win

Rather than focusing only on prediction accuracy, the project aims to produce reliable probabilities and evaluate their quality using appropriate statistical metrics.

## 2. Dataset

**Dataset:** World Football Database – Historical Match Results  
**Author:** Matt Crawford  
**Source:** https://huggingface.co/datasets/mattcrawford/world-football-match-results  
**License:** CC BY 4.0  
**DOI:** 10.5281/zenodo.24420784

The original dataset contains historical football results across multiple competitions.

### Selected Competition

English National League

- Historical coverage: 2005–06 to 2025–26
- Original records: 10,963 matches
- Dated records retained: 10,955 matches
- Competitions selected: 1

Eight matches with missing dates were excluded from the initial chronological modelling dataset.

## 3. Exploratory Data Analysis

Initial analysis examined:

- Competition-wise match distribution
- Historical season coverage
- Number of participating teams per season
- Missing values
- Duplicate match identifiers
- Duplicate fixtures
- Invalid scores
- Match outcome distribution

### Season Coverage

Most National League seasons have the expected number of matches for their participating teams.

For a double round-robin format:

Expected matches = N × (N − 1)

where N represents the number of participating teams.

Two seasons showed incomplete match-count coverage:

- 2019–20: 451 of 552 expected matches (81.70%)
- 2025–26: 296 of 552 expected matches (53.62%)

The 2025–26 season will be excluded from the initial modelling experiment.

## 4. Initial Data Quality Findings

| Check | Result |
|---|---:|
| Duplicate match IDs | 0 |
| Duplicate date-fixture combinations | 0 |
| Invalid scores | 0 |
| Same-team fixtures | 0 |
| Missing National League dates | 8 |

## 5. Target Variable

A three-class target variable named `result` was created using full-time goals.

| Condition | Label |
|---|---|
| Home goals > Away goals | H |
| Home goals = Away goals | D |
| Home goals < Away goals | A |

### Initial Outcome Distribution

| Outcome | Matches |
|---|---:|
| Home wins | 4,727 |
| Away wins | 3,411 |
| Draws | 2,817 |
| Total | 10,955 |

Home wins account for approximately 43.16% of the dated matches.

This provides an initial majority-class baseline for later comparison.

## 6. Planned Modelling Approach

The following models and methods are planned:

1. Historical outcome-frequency baseline
2. Elo rating system implemented from scratch
3. Poisson goals model
4. Logistic Regression
5. Random Forest
6. Probability calibration

### Evaluation Metrics

- Accuracy
- Multiclass Log Loss
- Multiclass Brier Score
- Ranked Probability Score
- Reliability diagrams

### Validation Strategy

Chronological, expanding-window validation will be used to prevent future information from leaking into past predictions.

Calibration will be fitted using data separate from model training and final testing.

## 7. Project Structure

```text
football-prediction-engine/
│
├── data/
│   ├── raw/
│   └── processed/
│       └── national_league.csv
│
├── notebooks/
│
├── src/
│   ├── inspect_data.py
│   ├── competition_analysis.py
│   ├── validate_matches.py
│   ├── investigate_missing_dates.py
│   └── create_target.py
│
├── models/
├── reports/
├── app/
├── tests/
│
├── requirements.txt
└── README.md
```

## 8. Current Progress

- [x] Project environment setup
- [x] Dataset acquisition
- [x] Exploratory data analysis
- [x] Competition selection
- [x] Season coverage analysis
- [x] Data quality checks
- [x] Missing-date investigation
- [x] Target variable creation
- [x] Processed dataset saved
- [ ] Elo rating engine
- [ ] Poisson model
- [ ] Machine learning models
- [ ] Chronological model evaluation
- [ ] Probability calibration
- [ ] Streamlit dashboard
- [ ] Final documentation and testing

## 9. Technology Stack

- Python
- Pandas
- NumPy
- SciPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Git and GitHub

## 10. Reproducibility and Data Attribution

The original dataset is distributed under CC BY 4.0. Appropriate attribution must be retained when using or redistributing the dataset.

Attribution: Matt Crawford, World Football Database. DOI: 10.5281/zenodo.24420784.

Raw and processed datasets should not be committed to GitHub without first reviewing their licensing and repository-size implications. The project should document how to obtain the source data.

---

*This project is under active development. Model performance and prediction results will be added only after implementation and chronological evaluation.*