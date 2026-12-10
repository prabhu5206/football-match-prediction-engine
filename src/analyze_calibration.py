
import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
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
