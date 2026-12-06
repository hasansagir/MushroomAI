"""MushroomAI: reproduce the analysis in the accompanying notebook.
Dataset: Secondary Mushroom, UCI, DOI 10.24432/C5FP5Q (CC BY 4.0).
Code prepared with ChatGPT assistance. Academic use only; not food-safety advice.
Run from the directory containing secondary_data.csv.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

def display(value):
    print(value.to_string() if hasattr(value, "to_string") else value)

if not Path("secondary_data.csv").is_file():
    raise FileNotFoundError("Download secondary_data.csv as described in README.md")


# Data loading and exploratory checks

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

df = pd.read_csv("secondary_data.csv", sep=";")

print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df["class"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nScikit-learn version:", sklearn.__version__)

display(df.head())


# Class distribution

plt.figure(figsize=(7, 5))

counts = df["class"].value_counts()
counts = counts.reindex(["e", "p"])

plt.bar(
    ["Edible", "Poisonous / Unknown"],
    counts.values,
    color=["green", "red"]
)

for i, value in enumerate(counts.values):
    plt.text(i, value, str(value),
             ha="center", va="bottom")

plt.title("Mushroom Class Distribution")
plt.xlabel("Mushroom Class")
plt.ylabel("Number of Samples")
plt.ylim(0, 38000)
plt.tight_layout()
plt.savefig("class_distribution.png", dpi=300)
plt.close()


# Group-based holdout

from sklearn.model_selection import train_test_split

groups = df.index // 353
group_labels = df.groupby(groups)["class"].first()

train_groups, test_groups = train_test_split(
    group_labels.index,
    test_size=0.20,
    random_state=42,
    stratify=group_labels
)

X = df.drop(columns=["class"])
y = df["class"].map({"e": 0, "p": 1})

train_mask = groups.isin(train_groups)
test_mask = groups.isin(test_groups)

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]
y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("Training samples:", len(X_train))
print("Test samples:", len(X_test))
print("Training groups:", len(train_groups))
print("Test groups:", len(test_groups))


# Preprocessing and logistic regression

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate

# Check for identical features across groups
keys = pd.util.hash_pandas_object(X, index=False)
group_count = pd.Series(groups, index=X.index).groupby(keys).transform("nunique")
shared = group_count > 1

print("Cross-group duplicate samples:", shared.sum())

X_train = X_train.loc[~shared.loc[X_train.index]]
y_train = y_train.loc[X_train.index]
X_test = X_test.loc[~shared.loc[X_test.index]]
y_test = y_test.loc[X_test.index]

numeric = X_train.select_dtypes(include="number").columns
categorical = X_train.select_dtypes(exclude="number").columns

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="missing"
        )),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

lr_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000))
])

cv = StratifiedGroupKFold(
    n_splits=5, shuffle=True, random_state=42
)

scores = cross_validate(
    lr_model, X_train, y_train,
    groups=X_train.index // 353,
    cv=cv,
    scoring=["accuracy", "recall", "average_precision"]
)

print("LOGISTIC REGRESSION RESULTS")
print("Accuracy:", scores["test_accuracy"].mean())
print("Recall:", scores["test_recall"].mean())
print("Average Precision:", scores["test_average_precision"].mean())


# Baseline and decision tree

from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.base import clone

dt_model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

baseline = DummyClassifier(strategy="most_frequent")

models = {
    "Baseline": baseline,
    "Decision Tree": dt_model
}

for name, model in models.items():
    result = cross_validate(
        model, X_train, y_train,
        groups=X_train.index // 353,
        cv=cv,
        scoring=["accuracy", "recall", "average_precision"]
    )

    print("\n", name)
    print("Accuracy:", result["test_accuracy"].mean())
    print("Recall:", result["test_recall"].mean())
    print("Average Precision:", result["test_average_precision"].mean())



# Hyperparameter selection

from sklearn.model_selection import GridSearchCV

lr_search = GridSearchCV(
    lr_model,
    {"classifier__C": [0.01, 0.1, 1, 10]},
    cv=cv,
    scoring="average_precision"
)

dt_search = GridSearchCV(
    dt_model,
    {
        "classifier__max_depth": [3, 5, 10, None],
        "classifier__min_samples_leaf": [5, 20, 100]
    },
    cv=cv,
    scoring="average_precision"
)

for name, search in [
    ("Logistic Regression", lr_search),
    ("Decision Tree", dt_search)
]:
    search.fit(
        X_train, y_train,
        groups=X_train.index // 353
    )

    print("\n", name)
    print("Best parameters:", search.best_params_)
    print("Best AP:", search.best_score_)


# Threshold selection on training data

from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve

thresholds = {}

for name, model in [
    ("Logistic Regression", lr_search.best_estimator_),
    ("Decision Tree", dt_search.best_estimator_)
]:
    probs = cross_val_predict(
        model, X_train, y_train,
        groups=X_train.index // 353,
        cv=cv,
        method="predict_proba"
    )[:, 1]

    p, r, t = precision_recall_curve(y_train, probs)

    f2 = 5 * p[:-1] * r[:-1] / (
        4 * p[:-1] + r[:-1] + 1e-10
    )

    best = np.argmax(f2)
    thresholds[name] = float(t[best])

    print("\n", name)
    print("Best threshold:", round(t[best], 4))
    print("F2 Score:", round(f2[best], 4))
    print("Recall:", round(r[best], 4))
    print("Precision:", round(p[best], 4))



# Final held-out evaluation

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    average_precision_score
)

final_models = {
    "Baseline": baseline.fit(X_train, y_train),
    "Logistic Regression": lr_search.best_estimator_,
    "Decision Tree": dt_search.best_estimator_
}

results = []
predictions = {}

for name, model in final_models.items():
    prob = model.predict_proba(X_test)[:, 1]

    for mode, threshold in [
        ("Default", 0.5),
        ("Optimized", thresholds.get(name, 0.5))
    ]:
        pred = (prob >= threshold).astype(int)
        predictions[(name, mode)] = pred

        results.append({
            "Model": name,
            "Mode": mode,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(
                y_test, pred, zero_division=0
            ),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "F2": fbeta_score(y_test, pred, beta=2),
            "Average Precision": average_precision_score(
                y_test, prob
            )
        })

results_df = pd.DataFrame(results)

display(results_df.round(4))

results_df.to_csv("model_results.csv", index=False)



# Model comparison

comparison = results_df[
    results_df["Mode"] == "Default"
].set_index("Model")

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "Average Precision"
]

ax = (comparison[metrics] * 100).plot(
    kind="bar",
    figsize=(13, 7),
    width=0.8,
    colormap="viridis"
)

plt.title("MushroomAI - Model Performance Comparison")
plt.ylabel("Performance (%)")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 112)
plt.xticks(rotation=0)
plt.legend(loc="upper center", ncol=5)
plt.grid(axis="y", alpha=0.2)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f", fontsize=9)

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=300)
plt.close()



# Confusion matrices

from sklearn.metrics import confusion_matrix

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, name in zip(axes, final_models):
    pred = predictions[(name, "Default")]
    cm = confusion_matrix(y_test, pred)

    sns.heatmap(
        cm, annot=True, fmt="d",
        cmap="Blues", ax=ax,
        xticklabels=["Edible", "Poisonous/Unknown"],
        yticklabels=["Edible", "Poisonous/Unknown"]
    )

    ax.set_title(name)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.close()


# Precision–recall curves

from sklearn.metrics import PrecisionRecallDisplay

fig, ax = plt.subplots(figsize=(9, 6))

for name, model in final_models.items():
    prob = model.predict_proba(X_test)[:, 1]

    PrecisionRecallDisplay.from_predictions(
        y_test, prob,
        name=name, ax=ax
    )

ax.set_title("MushroomAI - Precision Recall Curve")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("precision_recall.png", dpi=300)
plt.close()



# Supplementary training statistics and feature importance

from sklearn.model_selection import cross_validate
import platform
import sys
import time

start = time.perf_counter()

# Cross-validation statistics
cv_rows = []

all_models = {
    "Baseline": baseline,
    "Logistic Regression": lr_model,
    "Decision Tree": dt_model,
    "Optimized Logistic Regression": lr_search.best_estimator_,
    "Optimized Decision Tree": dt_search.best_estimator_
}

for name, model in all_models.items():
    s = cross_validate(
        model, X_train, y_train,
        groups=X_train.index // 353,
        cv=cv,
        scoring=["accuracy", "recall", "average_precision"]
    )

    for metric in ["accuracy", "recall", "average_precision"]:
        values = s["test_" + metric]

        cv_rows.append({
            "Model": name,
            "Metric": metric,
            "Mean": values.mean(),
            "Std": values.std()
        })

cv_table = pd.DataFrame(cv_rows)
display(cv_table.round(4))
cv_table.to_csv("cv_statistics.csv", index=False)

# Feature importance
for name, model in [
    ("logistic_regression", lr_search.best_estimator_),
    ("decision_tree", dt_search.best_estimator_)
]:
    features = model.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    clf = model.named_steps["classifier"]

    values = (
        clf.coef_[0] if name == "logistic_regression"
        else clf.feature_importances_
    )

    importance = pd.DataFrame({
        "Feature": features,
        "Value": values,
        "Importance": np.abs(values)
    }).sort_values("Importance", ascending=False)

    print(name)
    display(importance.head(10))

    importance.to_csv(name + "_importance.csv", index=False)

# Training data statistics
X_train[numeric].describe().to_csv("numeric_statistics.csv")

pd.crosstab(
    X_train["cap-shape"], y_train,
    normalize="index"
).to_csv("feature_relationship.csv")

X_train[numeric].hist(figsize=(10, 6), bins=30)
plt.tight_layout()
plt.savefig("numeric_distributions.png", dpi=300)
plt.close()

# Environment information
with open("environment.txt", "w") as f:
    f.write("Python: " + sys.version + "\n")
    f.write("Pandas: " + pd.__version__ + "\n")
    f.write("NumPy: " + np.__version__ + "\n")
    f.write("Scikit-learn: " + sklearn.__version__ + "\n")
    f.write("Platform: " + platform.platform() + "\n")
    f.write("Additional analysis seconds: " +
            str(round(time.perf_counter() - start, 2)))

