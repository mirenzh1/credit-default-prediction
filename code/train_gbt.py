import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import argparse
try:
    import shap
except ImportError:
    shap = None


def compute_classification_metrics(y_true, pred_probs, threshold=0.5, label=""):
    """
    Compute accuracy, F1-score, precision, recall, and show confusion matrix.
    threshold: probability cutoff for predicting default (class 1)
    """
    # Convert probabilities to hard predictions
    pred_labels = (pred_probs >= threshold).astype(int)

    acc = accuracy_score(y_true, pred_labels)
    f1 = f1_score(y_true, pred_labels)
    precision = precision_score(y_true, pred_labels)
    recall = recall_score(y_true, pred_labels)
    cm = confusion_matrix(y_true, pred_labels)

    print(f"\nMetrics for {label}:")
    print("  Accuracy :", round(acc, 4))
    print("  F1-score:", round(f1, 4))
    print("  Precision:", round(precision, 4))
    print("  Recall   :", round(recall, 4))
    print("  Confusion matrix:")
    print(cm)

    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "confusion_matrix": cm
    }

def plot_pr_curve(y_true, pred_probs, label="", title="Precision-Recall Curve"):
    """
    Plot Precision-Recall curve and print Average Precision (PR-AUC).
    """
    precision, recall, _ = precision_recall_curve(y_true, pred_probs)
    ap = average_precision_score(y_true, pred_probs)

    print(f"\nPR-AUC (Average Precision) for {label}: {ap:.4f}")

    plt.figure(figsize=(7, 6))
    plt.plot(recall, precision, label=f"{label} (AP = {ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    return ap

# --------------------------------------------------------
# Function 1: load datasets from processed CSV files
# --------------------------------------------------------
def load_data(train_path, val_path, test_path):
    """
    Load processed LendingClub datasets and split into X and y.
    Assumes the first column is the target y and the remaining columns are features.
    """
    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)
    test = pd.read_csv(test_path)

    y_train = train.iloc[:, 0]
    X_train = train.iloc[:, 1:]

    y_val = val.iloc[:, 0]
    X_val = val.iloc[:, 1:]

    y_test = test.iloc[:, 0]
    X_test = test.iloc[:, 1:]

    return X_train, y_train, X_val, y_val, X_test, y_test


# --------------------------------------------------------
# Function 2: hyperparameter tuning for GBT
# --------------------------------------------------------
def tune_gbt(X_train, y_train, X_val, y_val):
    """
    Perform a grid search over key hyperparameters
    for HistGradientBoostingClassifier.
    Select the model with the best validation AUC.
    """
    candidate_max_depth = [2, 3, 4]
    candidate_learning_rate = [0.05, 0.1]
    candidate_max_iter = [200, 300, 400]
    candidate_min_samples_leaf = [20, 50, 200]

    results = []
    best_auc = -1.0
    best_model = None
    best_params = None

    print("Tuning GBT hyperparameters:")
    for max_depth in candidate_max_depth:
        for learning_rate in candidate_learning_rate:
            for max_iter in candidate_max_iter:
                for min_samples_leaf in candidate_min_samples_leaf:
                    model = HistGradientBoostingClassifier(
                        max_depth=max_depth,
                        learning_rate=learning_rate,
                        max_iter=max_iter,
                        min_samples_leaf=min_samples_leaf,
                        random_state=42
                    )
                    model.fit(X_train, y_train)
                    val_pred = model.predict_proba(X_val)[:, 1]
                    val_auc = roc_auc_score(y_val, val_pred)

                    params = {
                        "max_depth": max_depth,
                        "learning_rate": learning_rate,
                        "max_iter": max_iter,
                        "min_samples_leaf": min_samples_leaf
                    }
                    results.append((params, val_auc))

                    print(
                        "  max_depth = {}, lr = {}, max_iter = {}, min_leaf = {} -> Val AUC = {:.4f}".format(
                            max_depth, learning_rate, max_iter, min_samples_leaf, val_auc
                        )
                    )

                    if val_auc > best_auc:
                        best_auc = val_auc
                        best_model = model
                        best_params = params

    print("\nSummary of GBT hyperparameter search:")
    for params, auc in results:
        print(f"  {params} -> AUC = {auc:.4f}")

    print(f"\nBest GBT params: {best_params}, best AUC = {best_auc:.4f}")
    return best_model, best_params, best_auc


# --------------------------------------------------------
# Function 3: evaluate model on a given dataset
# --------------------------------------------------------
def evaluate_model(model, X, y, dataset_name="Validation"):
    """
    Compute predicted probabilities and AUC on a given dataset.
    """
    preds = model.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, preds)
    print(f"{dataset_name} AUC: {auc:.4f}")
    return preds, auc


# --------------------------------------------------------
# Function 4: plot ROC curve
# --------------------------------------------------------
def plot_roc(y_true, pred_probs, title="ROC Curve (GBT)"):
    """
    Plot ROC curve for the given true labels and predicted probabilities.
    """
    fpr, tpr, _ = roc_curve(y_true, pred_probs)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label="GBT")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()


# --------------------------------------------------------
# Function 5: save predictions to CSV
# --------------------------------------------------------
def save_predictions(filename, y, pred):
    """
    Save true labels and predicted probabilities to a CSV file.
    """
    df = pd.DataFrame({
        "y": y,
        "pred": pred
    })
    df.to_csv(filename, index=False)
    print(f"Saved predictions to {filename}")


# --------------------------------------------------------
# Function 6: SHAP analysis for the fitted GBT model
# --------------------------------------------------------
def run_shap_analysis(model, X_background, prefix="gbt_shap", sample_size=2000):
    """Compute SHAP values on a small background sample and save summary plots."""
    if shap is None:
        print("shap not installed; skipping SHAP analysis.")
        return

    sample = X_background.sample(
        n=min(sample_size, len(X_background)), random_state=42
    )
    # Ensure numeric dtype for SHAP's tree explainer
    sample_numeric = sample.apply(pd.to_numeric, errors="coerce").astype(np.float64)
    sample_numeric = sample_numeric.fillna(0.0)

    # Suppress known RNG-seed FutureWarning from shap plotting
    import warnings
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        message="The NumPy global RNG was seeded",
    )

    shap_values = None
    try:
        # Use TreeExplainer with additivity check disabled (HistGBDT often trips it)
        explainer = shap.TreeExplainer(
            model, data=sample_numeric, feature_perturbation="interventional", check_additivity=False
        )
        shap_values = explainer(sample_numeric)
    except TypeError:
        # Older shap versions don't support check_additivity
        try:
            explainer = shap.TreeExplainer(
                model, data=sample_numeric, feature_perturbation="interventional"
            )
            shap_values = explainer(sample_numeric)
        except Exception as e:
            print(f"TreeExplainer failed ({e}); falling back to permutation explainer.")
    except Exception as e:
        print(f"TreeExplainer failed ({e}); falling back to permutation explainer.")

    if shap_values is None:
        explainer = shap.Explainer(
            model.predict_proba, sample_numeric, algorithm="permutation"
        )
        shap_values = explainer(sample_numeric)

    # Focus on positive class for binary classification
    try:
        shap_values = shap_values[..., 1]
    except Exception:
        pass

    # Ensure feature names are present
    if getattr(shap_values, "feature_names", None) is None:
        shap_values.feature_names = list(sample_numeric.columns)

    shap.summary_plot(shap_values, sample_numeric, show=False)
    plt.tight_layout()
    plt.savefig(f"{prefix}_summary.png", dpi=150)
    plt.close()

    shap.plots.bar(shap_values, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(f"{prefix}_bar.png", dpi=150)
    plt.close()

    print(f"Saved SHAP plots to {prefix}_summary.png and {prefix}_bar.png")


# --------------------------------------------------------
# Helper: train a single GBT with known best params (skip grid)
# --------------------------------------------------------
BEST_PARAMS = {
    "max_depth": 4,
    "learning_rate": 0.1,
    "max_iter": 400,
    "min_samples_leaf": 200,
    "random_state": 42,
}


def train_best_gbt(X_train, y_train, params=None):
    """Fit one GBT using pre-selected best hyperparameters."""
    params = params or BEST_PARAMS
    model = HistGradientBoostingClassifier(**params)
    model.fit(X_train, y_train)
    return model


# --------------------------------------------------------
# Main function
# --------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train GBT model with optional SHAP analysis.")
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Skip grid search and fit one model with known best params.",
    )
    parser.add_argument(
        "--shap-sample-size",
        type=int,
        default=2000,
        help="Rows to sample for SHAP explanation (default: 2000).",
    )
    args = parser.parse_args()

    # Step 1: load data
    X_train, y_train, X_val, y_val, X_test, y_test = load_data(
        "lc_train_processed.csv",
        "lc_val_processed.csv",
        "lc_test_processed.csv",
    )

    print("Shapes:")
    print("  Train:", X_train.shape)
    print("  Validation:", X_val.shape)
    print("  Test:", X_test.shape)

    # Step 2: choose training route
    if args.skip_tuning:
        print("Skipping grid search; fitting single model with preset best params.")
        best_model = train_best_gbt(X_train, y_train)
        best_params = BEST_PARAMS
        best_val_auc = None
    else:
        best_model, best_params, best_val_auc = tune_gbt(X_train, y_train, X_val, y_val)
        print("GBT tuning finished.")

    # Step 3: evaluate best model on validation and test sets
    val_pred, val_auc = evaluate_model(best_model, X_val, y_val, "Validation (best GBT)")
    test_pred, test_auc = evaluate_model(best_model, X_test, y_test, "Test (best GBT)")
        
    # Classification metrics
    compute_classification_metrics(
    y_val, val_pred, label="GBT - Validation"
    )
    compute_classification_metrics(
        y_test, test_pred, label="GBT - Test"
    )

    plot_pr_curve(
        y_val, val_pred,
        label="GBT",
        title="Validation Precision-Recall Curve - GBT",
    )

    # Step 4: plot ROC curve on validation set
    plot_roc(y_val, val_pred, title="Validation ROC Curve (Best GBT)")

    # Step 5: save predictions
    save_predictions("gbt_val_pred.csv", y_val, val_pred)
    save_predictions("gbt_test_pred.csv", y_test, test_pred)

    # Step 6: SHAP analysis on a validation sample to interpret the fitted model
    run_shap_analysis(best_model, X_val, prefix="gbt_shap_val", sample_size=args.shap_sample_size)


# --------------------------------------------------------
# Run main
# --------------------------------------------------------
if __name__ == "__main__":
    main()
