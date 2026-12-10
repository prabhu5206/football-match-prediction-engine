import numpy as np
from sklearn.metrics import log_loss, accuracy_score

import pandas as pd

# Load the Elo feature dataset
df = pd.read_csv("data/processed/elo_features.csv")

df["date"] = pd.to_datetime(df["date"])

# Define chronological training period
train_df = df[df["date"] <= "2020-06-30"].copy()

# Input feature (X)
X_train = train_df[["elo_difference"]]

# Target variable (y)
y_train = train_df["result"]

# Inspect the training data
print("X shape:", X_train.shape)
print("y shape:", y_train.shape)

print("\nInput features:")
print(X_train.head())

print("\nTarget labels:")
print(y_train.head())

print("\nTarget distribution:")
print(y_train.value_counts())


from sklearn.linear_model import LogisticRegression

# Create the model
model = LogisticRegression(
    max_iter=1000,
    solver="lbfgs"
)

# Train the model
model.fit(X_train, y_train)

print("\nModel training completed!")

print("\nLearned classes:")
print(model.classes_)

print("\nModel coefficients:")
print(model.coef_)

print("\nModel intercept:")
print(model.intercept_)


# Test different Elo differences
test_matches = pd.DataFrame({
    "elo_difference": [-200, -100, 0, 100, 200]
})

# Generate probabilities
probabilities = model.predict_proba(test_matches)

# Display predictions
probability_df = pd.DataFrame(
    probabilities,
    columns=model.classes_
)

probability_df.insert(
    0,
    "elo_difference",
    test_matches["elo_difference"]
)

print("\nPredicted Match Probabilities:")
print(probability_df.round(4).to_string(index=False))


# --------------------------------
# VALIDATION
# --------------------------------

# Load validation data
validation_df = pd.read_csv("data/processed/elo_features.csv")
validation_df["date"] = pd.to_datetime(validation_df["date"])

validation_df = validation_df[
    (validation_df["date"] > "2020-06-30")
    & (validation_df["date"] <= "2022-06-30")
].copy()

X_val = validation_df[["elo_difference"]]
y_val = validation_df["result"]

# Generate probabilities
y_prob = model.predict_proba(X_val)

# Predict most likely outcomes
y_pred = model.predict(X_val)

# Log Loss
model_log_loss = log_loss(
    y_val,
    y_prob,
    labels=model.classes_
)

# Multiclass Brier Score
y_onehot = pd.get_dummies(y_val).reindex(
    columns=model.classes_,
    fill_value=0
).to_numpy()

brier_score = np.mean(
    np.sum((y_prob - y_onehot) ** 2, axis=1)
)

# Accuracy
accuracy = accuracy_score(y_val, y_pred)

print("\nVALIDATION RESULTS")
print("-----------------------------")
print("Validation matches:", len(validation_df))
print("Log Loss:", round(model_log_loss, 4))
print("Brier Score:", round(brier_score, 4))
print("Accuracy:", round(accuracy * 100, 2), "%")


# --------------------------------
# HISTORICAL-FREQUENCY BASELINE
# --------------------------------

# Calculate outcome frequencies from training data only
train_priors = (
    y_train.value_counts(normalize=True)
    .reindex(model.classes_)
    .to_numpy()
)

# Assign the same probabilities to every validation match
baseline_probs = np.tile(
    train_priors,
    (len(y_val), 1)
)

# Baseline Log Loss
baseline_log_loss = log_loss(
    y_val,
    baseline_probs,
    labels=model.classes_
)

# Baseline Brier Score
baseline_brier = np.mean(
    np.sum((baseline_probs - y_onehot) ** 2, axis=1)
)

# Baseline Accuracy
baseline_class = model.classes_[np.argmax(train_priors)]

baseline_predictions = np.repeat(
    baseline_class,
    len(y_val)
)

baseline_accuracy = accuracy_score(
    y_val,
    baseline_predictions
)

print("\nBASELINE COMPARISON")
print("-----------------------------")
print("Baseline Log Loss:", round(baseline_log_loss, 4))
print("Model Log Loss:", round(model_log_loss, 4))

print("\nBaseline Brier Score:", round(baseline_brier, 4))
print("Model Brier Score:", round(brier_score, 4))

print("\nBaseline Accuracy:", round(baseline_accuracy * 100, 2), "%")
print("Model Accuracy:", round(accuracy * 100, 2), "%")
