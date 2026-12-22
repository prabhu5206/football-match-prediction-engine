
import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import label_binarize
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import log_loss
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/processed/elo_features.csv")
df["date"] = pd.to_datetime(df["date"])

# Chronological training split
train_df = df[df["date"] <= "2020-06-30"]

# Validation split
val_df = df[
    (df["date"] > "2020-06-30")
    & (df["date"] <= "2022-06-30")
]

# Prepare features and targets
X_train = train_df[["elo_difference"]]
y_train = train_df["result"]

X_val = val_df[["elo_difference"]]
y_val = val_df["result"]

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Generate probabilities
probabilities = model.predict_proba(X_val)

# Actual classes in model order
classes = model.classes_

# Plot calibration curves
plt.figure(figsize=(9, 7))

for i, outcome in enumerate(classes):

    # Convert actual outcomes into binary labels
    actual = (y_val == outcome).astype(int)

    # Predicted probability for this outcome
    predicted = probabilities[:, i]

    observed_frequency, mean_predicted = calibration_curve(
        actual,
        predicted,
        n_bins=10,
        strategy="uniform"
    )

    plt.plot(
        mean_predicted,
        observed_frequency,
        marker="o",
        label=f"{outcome} outcome"
    )

# Perfect calibration reference
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect calibration"
)

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Observed Frequency")
plt.title("Multiclass Probability Calibration")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("reports/reliability_diagram.png", dpi=300)

print("Calibration analysis completed!")
print("Saved to reports/reliability_diagram.png")


def calculate_ece(y_true, y_prob, n_bins=10):

    # Divide predictions into equal-sized groups
    bin_edges = np.quantile(
        y_prob,
        np.linspace(0, 1, n_bins + 1)
    )

    # Avoid duplicate boundaries
    bin_edges = np.unique(bin_edges)

    ece = 0
    total = len(y_prob)

    for i in range(len(bin_edges) - 1):

        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == len(bin_edges) - 2:
            mask = (y_prob >= lower) & (y_prob <= upper)
        else:
            mask = (y_prob >= lower) & (y_prob < upper)

        if mask.sum() == 0:
            continue

        confidence = y_prob[mask].mean()
        frequency = y_true[mask].mean()

        weight = mask.sum() / total

        ece += weight * abs(frequency - confidence)

    return ece


print("\nEXPECTED CALIBRATION ERROR")

for i, outcome in enumerate(classes):

    actual = (y_val == outcome).astype(int).to_numpy()

    predicted = probabilities[:, i]

    ece = calculate_ece(actual, predicted)

    print(f"{outcome} ECE: {ece:.4f}")
# Inspect chronological calibration split

calibration_fit_df = val_df[
    val_df["date"] <= "2021-06-30"
]

calibration_eval_df = val_df[
    val_df["date"] > "2021-06-30"
]

print("\nCALIBRATION DATA SPLIT")

print("Calibration fitting matches:", len(calibration_fit_df))
print("Calibration evaluation matches:", len(calibration_eval_df))

print(
    "Fit period:",
    calibration_fit_df["date"].min(),
    "to",
    calibration_fit_df["date"].max()
)

print(
    "Evaluation period:",
    calibration_eval_df["date"].min(),
    "to",
    calibration_eval_df["date"].max()
)
print("\nCALIBRATION FIT CLASS DISTRIBUTION")

print(calibration_fit_df["result"].value_counts())

print("\nCALIBRATION EVALUATION CLASS DISTRIBUTION")

print(calibration_eval_df["result"].value_counts())
# Prepare calibration fitting data

X_cal = calibration_fit_df[["elo_difference"]]
y_cal = calibration_fit_df["result"]

# Prepare calibration evaluation data

X_eval = calibration_eval_df[["elo_difference"]]
y_eval = calibration_eval_df["result"]

# Create isotonic calibrated model

sigmoid_model = CalibratedClassifierCV(
    estimator=FrozenEstimator(model),
    method="sigmoid"
)

# Fit calibrator using calibration fitting data

sigmoid_model.fit(X_cal, y_cal)

# Generate calibrated probabilities

sigmoid_probabilities = sigmoid_model.predict_proba(X_eval)

# Generate original model probabilities on the same evaluation data

original_probabilities = model.predict_proba(X_eval)

# Compare Log Loss

print("\nSIGMOID CALIBRATION RESULTS")

print(
    "Original Log Loss:",
    log_loss(y_eval, original_probabilities, labels=model.classes_)
)

print(
    "Sigmoid Log Loss:",
    log_loss(y_eval, sigmoid_probabilities, labels=model.classes_)
)
from sklearn.preprocessing import label_binarize

y_eval_binary = label_binarize(
    y_eval,
    classes=model.classes_
)

original_brier = np.mean(
    np.sum((original_probabilities - y_eval_binary) ** 2, axis=1)
)

calibrated_brier = np.mean(
    np.sum((sigmoid_probabilities - y_eval_binary) ** 2, axis=1)
)

print("\nBRIER SCORE COMPARISON")
print("Original:", original_brier)
print("Calibrated:", calibrated_brier)