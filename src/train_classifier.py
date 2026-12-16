
import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

import matplotlib.pyplot as plt


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "arxiv_classification_dataset.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD AND PREPARE DATA
# ==================================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

df = df.dropna(
    subset=["title", "abstract", "primary_category"]
).copy()

df["title"] = df["title"].astype(str).str.strip()
df["abstract"] = df["abstract"].astype(str).str.strip()

df = df[
    (df["title"] != "")
    & (df["abstract"] != "")
].reset_index(drop=True)

# Two feature representations
X_abstract = df["abstract"]

X_combined = (
    df["title"] + " " + df["abstract"]
)

y = df["primary_category"]

print("Dataset shape:", df.shape)
print("\nCategory distribution:")
print(y.value_counts())


# ==================================================
# 3. TRAIN / TEST SPLIT
# ==================================================

print("\nSplitting dataset...")

indices = np.arange(len(df))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y
)

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

print("Training samples:", len(train_indices))
print("Testing samples:", len(test_indices))


# ==================================================
# 4. DEFINE EXPERIMENTS
# ==================================================

experiments = {
    "Abstract Only": X_abstract,
    "Title + Abstract": X_combined
}


# ==================================================
# 5. DEFINE PIPELINE AND SEARCH PARAMETERS
# ==================================================

def create_pipeline():

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LinearSVC()
        )
    ])


param_grid = [
    {
        "tfidf__max_features": [20000, 40000],
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [2],
        "classifier": [LogisticRegression(
            max_iter=3000,
            class_weight="balanced"
        )],
        "classifier__C": [0.5, 1, 2]
    },
    {
        "tfidf__max_features": [20000, 40000],
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [2],
        "classifier": [LinearSVC(
            class_weight="balanced",
            random_state=42
        )],
        "classifier__C": [0.5, 1, 2]
    }
]


# ==================================================
# 6. CROSS-VALIDATION CONFIGURATION
# ==================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ==================================================
# 7. RUN EXPERIMENTS
# ==================================================

experiment_results = []
trained_models = {}

for experiment_name, X_data in experiments.items():

    print("\n" + "=" * 60)
    print("EXPERIMENT:", experiment_name)
    print("=" * 60)

    X_train = X_data.iloc[train_indices]
    X_test = X_data.iloc[test_indices]

    pipeline = create_pipeline()

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True
    )

    print("\nStarting hyperparameter tuning...")

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    print("\nBest parameters:")
    print(grid_search.best_params_)

    print(
        "\nBest cross-validation F1:",
        round(grid_search.best_score_, 4)
    )

    # Evaluate on untouched test data
    predictions = best_model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    print("\nTest accuracy:", round(accuracy, 4))
    print("Test macro F1:", round(macro_f1, 4))

    print("\nClassification report:")

    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    print(report)

    # Identify classifier name
    classifier_name = type(
        best_model.named_steps["classifier"]
    ).__name__

    experiment_results.append({
        "Experiment": experiment_name,
        "Classifier": classifier_name,
        "CV Macro F1": grid_search.best_score_,
        "Test Accuracy": accuracy,
        "Test Macro F1": macro_f1
    })

    trained_models[experiment_name] = {
        "model": best_model,
        "predictions": predictions,
        "best_params": grid_search.best_params_,
        "cv_score": grid_search.best_score_,
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }

    # Save detailed report
    report_dict = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    report_filename = (
        experiment_name.lower()
        .replace(" ", "_")
        .replace("+", "plus")
        + "_report.json"
    )

    with open(
        REPORT_DIR / report_filename,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report_dict, file, indent=4)


# ==================================================
# 8. COMPARE EXPERIMENTS
# ==================================================

print("\n" + "=" * 60)
print("EXPERIMENT COMPARISON")
print("=" * 60)

comparison = pd.DataFrame(experiment_results)

comparison = comparison.sort_values(
    by="CV Macro F1",
    ascending=False
)

print(comparison.to_string(index=False))

comparison.to_csv(
    REPORT_DIR / "optimized_model_comparison.csv",
    index=False
)


# ==================================================
# 9. SELECT FINAL MODEL
# ==================================================

# Select using cross-validation performance,
# not test-set accuracy.

best_experiment = max(
    trained_models,
    key=lambda name: trained_models[name]["cv_score"]
)

best_result = trained_models[best_experiment]

best_model = best_result["model"]
best_predictions = best_result["predictions"]

print("\n" + "=" * 60)
print("FINAL MODEL SELECTION")
print("=" * 60)

print("Selected experiment:", best_experiment)

print(
    "Cross-validation macro F1:",
    round(best_result["cv_score"], 4)
)

print(
    "Final test accuracy:",
    round(best_result["accuracy"], 4)
)

print(
    "Final test macro F1:",
    round(best_result["macro_f1"], 4)
)


# ==================================================
# 10. SAVE FINAL MODEL
# ==================================================

model_path = MODEL_DIR / "best_research_classifier.pkl"

joblib.dump(best_model, model_path)

print("\nFinal model saved:")
print(model_path)


# ==================================================
# 11. GENERATE CONFUSION MATRIX
# ==================================================

labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=labels
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

fig, ax = plt.subplots(figsize=(9, 7))

disp.plot(
    cmap="Blues",
    xticks_rotation=45,
    ax=ax,
    colorbar=False
)

plt.title(
    f"Confusion Matrix - {best_experiment}"
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "optimized_confusion_matrix.png",
    dpi=300
)

plt.close()


# ==================================================
# 12. ERROR ANALYSIS
# ==================================================

final_errors = pd.DataFrame({
    "paper_id": df.iloc[test_indices]["paper_id"].values,
    "title": df.iloc[test_indices]["title"].values,
    "abstract": df.iloc[test_indices]["abstract"].values,
    "actual_category": y_test.values,
    "predicted_category": best_predictions
})

final_errors = final_errors[
    final_errors["actual_category"]
    != final_errors["predicted_category"]
].copy()

final_errors.to_csv(
    REPORT_DIR / "optimized_misclassified_papers.csv",
    index=False,
    encoding="utf-8"
)

print("\nIncorrect predictions:", len(final_errors))

print("\nMost common classification mistakes:")

print(
    final_errors.groupby(
        ["actual_category", "predicted_category"]
    )
    .size()
    .sort_values(ascending=False)
    .head(15)
)


# ==================================================
# 13. SAVE MODEL METADATA
# ==================================================

metadata = {
    "experiment": best_experiment,
    "classifier": type(
        best_model.named_steps["classifier"]
    ).__name__,
    "cross_validation_macro_f1": float(
        best_result["cv_score"]
    ),
    "test_accuracy": float(
        best_result["accuracy"]
    ),
    "test_macro_f1": float(
        best_result["macro_f1"]
    ),
    "categories": labels,
    "best_parameters": {
        key: str(value)
        for key, value in best_result["best_params"].items()
    }
}

with open(
    MODEL_DIR / "model_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metadata, file, indent=4)


# ==================================================
# 14. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("OPTIMIZATION COMPLETED")
print("=" * 60)

print("\nBest experiment:", best_experiment)

print(
    "Final accuracy:",
    round(best_result["accuracy"], 4)
)

print("\nGenerated files:")
print("- models/best_research_classifier.pkl")
print("- models/model_metadata.json")
print("- reports/optimized_model_comparison.csv")
print("- reports/optimized_confusion_matrix.png")
print("- reports/optimized_misclassified_papers.csv")

print("\nTraining and evaluation completed successfully!")
