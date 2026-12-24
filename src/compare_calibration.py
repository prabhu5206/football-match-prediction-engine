
import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import log_loss, accuracy_score
from sklearn.preprocessing import label_binarize


# 1. Load dataset
df = pd.read_csv("data/processed/elo_features.csv")
df["date"] = pd.to_datetime(df["date"])


# 2. Chronological training split
train_df = df[df["date"] <= "2020-06-30"]

val_df = df[
    (df["date"] > "2020-06-30")
    & (df["date"] <= "2022-06-30")
]


# 3. Split validation into calibration fitting and evaluation
calibration_fit_df = val_df[
    val_df["date"] <= "2021-06-30"
]

calibration_eval_df = val_df[
    val_df["date"] > "2021-06-30"
]


# 4. Prepare training data
X_train = train_df[["elo_difference"]]
y_train = train_df["result"]

X_cal = calibration_fit_df[["elo_difference"]]
y_cal = calibration_fit_df["result"]

X_eval = calibration_eval_df[["elo_difference"]]
y_eval = calibration_eval_df["result"]


# 5. Train original Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


# 6. Generate original probabilities
original_probabilities = model.predict_proba(X_eval)


# 7. Store model predictions
predictions = {
    "Original": original_probabilities
}


# 8. Fit sigmoid and isotonic calibration
for method in ["sigmoid", "isotonic"]:

    calibrated_model = CalibratedClassifierCV(
        estimator=FrozenEstimator(model),
        method=method
    )

    calibrated_model.fit(X_cal, y_cal)

    calibrated_probabilities = calibrated_model.predict_proba(X_eval)

    predictions[method.capitalize()] = calibrated_probabilities


# 9. Convert actual outcomes to binary format
y_eval_binary = label_binarize(
    y_eval,
    classes=model.classes_
)


# 10. Define ECE calculation
def calculate_ece(y_true, y_prob, n_bins=10):

    bin_edges = np.quantile(
        y_prob,
        np.linspace(0, 1, n_bins + 1)
    )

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

        ece += (mask.sum() / total) * abs(frequency - confidence)

    return ece


# 11. Evaluate all models
results = []

for name, probabilities in predictions.items():

    loss = log_loss(
        y_eval,
        probabilities,
        labels=model.classes_
    )

    brier = np.mean(
        np.sum(
            (probabilities - y_eval_binary) ** 2,
            axis=1
        )
    )

    predicted_classes = model.classes_[np.argmax(probabilities, axis=1)]

    accuracy = accuracy_score(y_eval, predicted_classes)

    class_ece = []

    for i, outcome in enumerate(model.classes_):

        actual = (y_eval == outcome).astype(int).to_numpy()

        predicted = probabilities[:, i]

        class_ece.append(
            calculate_ece(actual, predicted)
        )

    mean_ece = np.mean(class_ece)

    results.append({
        "Model": name,
        "Log Loss": loss,
        "Brier Score": brier,
        "Accuracy": accuracy,
        "Mean Class ECE": mean_ece
    })


# 12. Display and save results
results_df = pd.DataFrame(results)

print("\nCALIBRATION MODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nResults saved to reports/model_comparison.csv")
print("\nPROBABILITY DISTRIBUTION")

for name, probabilities in predictions.items():

    print(f"\n{name}")

    print(
        "Minimum probability:",
        probabilities.min()
    )

    print(
        "Maximum probability:",
        probabilities.max()
    )

    print(
        "Average maximum confidence:",
        probabilities.max(axis=1).mean()
    )
    print("\nTRUE OUTCOME PROBABILITY DIAGNOSTIC")

class_to_idx = {
    label: idx
    for idx, label in enumerate(model.classes_)
}

for name, probabilities in predictions.items():

    true_class_probs = np.array([
        probabilities[i, class_to_idx[label]]
        for i, label in enumerate(y_eval)
    ])

    print(f"\n{name}")
    print("Actual outcomes assigned probability 0:",
          np.sum(true_class_probs == 0))

    print("Actual outcomes assigned probability below 1%:",
          np.sum(true_class_probs < 0.01))

    print("Lowest probability assigned to an actual outcome:",
          true_class_probs.min())

    worst_indices = np.argsort(true_class_probs)[:5]

    print("Five worst predictions:")

    for i in worst_indices:
        predicted = model.classes_[np.argmax(probabilities[i])]

        print(
            f"Actual: {y_eval.iloc[i]}, "
            f"Predicted: {predicted}, "
            f"Probability of actual outcome: {true_class_probs[i]:.6f}"
        )