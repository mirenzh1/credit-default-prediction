import pandas as pd
import numpy as np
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


# --------------------------------------------------------
# Helper: classification metrics (accuracy, F1, etc.)
# --------------------------------------------------------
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
        "confusion_matrix": cm,
    }


# --------------------------------------------------------
# Helper: PR curve + PR-AUC (Average Precision)
# --------------------------------------------------------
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
# Function 1: load datasets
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
# Function 2: fit FICO baseline (bin-mean) on training data
# --------------------------------------------------------
def fit_fico_baseline(X_train, y_train, fico_col="fico_mid", n_bins=20):
    """
    Fit a univariate FICO baseline using quantile bins.
      1. Use qcut on training fico_mid to create quantile bins.
      2. For each bin, compute the mean default rate.
      3. Return:
         - bin_mean: mapping from Interval (bin) to default probability
         - global_mean: global default rate as fallback
         - bin_edges: IntervalIndex that will be reused for pd.cut at prediction time
    """
    if fico_col not in X_train.columns:
        raise ValueError(f"Column '{fico_col}' not found in training data")

    fico_train = X_train[fico_col]

    # Create quantile bins on training FICO values
    fico_bins = pd.qcut(fico_train, q=n_bins, duplicates="drop")

    # DataFrame with bin label and target
    df = pd.DataFrame({
        "bin": fico_bins,
        "y": y_train.values
    })

    # Compute mean default rate per bin
    # observed=False keeps behavior consistent with current pandas versions
    bin_mean = df.groupby("bin", observed=False)["y"].mean()

    # The actual IntervalIndex of bin edges
    bin_edges = fico_bins.cat.categories  # this is an IntervalIndex

    # Global mean default rate as fallback
    global_mean = y_train.mean()

    print("FICO bin baseline training:")
    print("  Number of bins used:", len(bin_mean))
    print("  Global default rate:", round(global_mean, 4))

    return bin_mean, global_mean, bin_edges


# --------------------------------------------------------
# Function 3: predict using FICO bin baseline
# --------------------------------------------------------
def predict_fico_baseline(X, bin_mean, global_mean, bin_edges, fico_col="fico_mid"):
    """
    Given features X and the trained bin_mean mapping, produce predicted probabilities.
      1. Bin the fico_mid values using the same IntervalIndex (bin_edges) from training.
      2. Map each bin to the corresponding default probability.
      3. For any values that fall outside the bin range, use the global_mean.
    """
    if fico_col not in X.columns:
        raise ValueError(f"Column '{fico_col}' not found in data")

    fico = X[fico_col]

    # Use the IntervalIndex of edges that we saved during training
    fico_binned = pd.cut(fico, bins=bin_edges, include_lowest=True)

    # Map each bin to its mean default rate
    preds = fico_binned.map(bin_mean)

    # Convert to numeric so we can safely fill NaN with a float
    preds = pd.to_numeric(preds, errors="coerce")

    # Values outside the training range become NaN, replace with global mean
    preds = preds.fillna(global_mean)

    return preds.values


# --------------------------------------------------------
# Function 4: fit Logistic(FICO) baseline
# --------------------------------------------------------
def fit_fico_logistic(X_train, y_train, fico_col="fico_mid"):
    """
    Fit a logistic regression model using ONLY the fico_mid column.
    Returns the trained model.
    """
    if fico_col not in X_train.columns:
        raise ValueError(f"Column '{fico_col}' not found in training data")

    # Use only fico_mid as a 2D array
    fico_train = X_train[[fico_col]]

    model = LogisticRegression(solver="lbfgs")
    model.fit(fico_train, y_train)

    print("Logistic(FICO) baseline fitted:")
    print("  Coefficient:", model.coef_[0][0])
    print("  Intercept:", model.intercept_[0])

    return model


# --------------------------------------------------------
# Function 5: predict using Logistic(FICO)
# --------------------------------------------------------
def predict_fico_logistic(model, X, fico_col="fico_mid"):
    """
    Predict default probability using the trained logistic regression model.
    """
    if fico_col not in X.columns:
        raise ValueError(f"Column '{fico_col}' not found in data")

    fico = X[[fico_col]]  # keep 2D for sklearn
    preds = model.predict_proba(fico)[:, 1]  # probability of class 1 (default)
    return preds


# --------------------------------------------------------
# Function 6: evaluate baseline (generic ROC AUC)
# --------------------------------------------------------
def evaluate_baseline(y_true, pred_probs, dataset_name="Validation", label=""):
    """
    Compute ROC AUC for a given set of predictions.
    """
    auc = roc_auc_score(y_true, pred_probs)
    if label:
        print(f"{dataset_name} ROC AUC ({label}): {auc:.4f}")
    else:
        print(f"{dataset_name} ROC AUC: {auc:.4f}")
    return auc


# --------------------------------------------------------
# Function 7: plot ROC curve (can overlay multiple curves)
# --------------------------------------------------------
def plot_roc_curves(y_true, pred_dict, title="ROC Curves"):
    """
    Plot ROC curves for one or more sets of predictions.

    pred_dict: dict[label -> pred_probs]
    """
    plt.figure(figsize=(7, 6))

    for label, pred_probs in pred_dict.items():
        fpr, tpr, _ = roc_curve(y_true, pred_probs)
        plt.plot(fpr, tpr, label=label)

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


# --------------------------------------------------------
# Function 8: save predictions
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
# Main
# --------------------------------------------------------
def main():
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

    # ----------------------------------------------------
    # FICO bin baseline
    # ----------------------------------------------------
    bin_mean, global_mean, bin_edges = fit_fico_baseline(
        X_train, y_train, fico_col="fico_mid", n_bins=20
    )
    val_pred_bin = predict_fico_baseline(
        X_val, bin_mean, global_mean, bin_edges, fico_col="fico_mid"
    )
    test_pred_bin = predict_fico_baseline(
        X_test, bin_mean, global_mean, bin_edges, fico_col="fico_mid"
    )

    # ROC AUC on validation and test
    val_auc_bin = evaluate_baseline(
        y_val, val_pred_bin, "Validation", label="FICO bin baseline"
    )
    test_auc_bin = evaluate_baseline(
        y_test, test_pred_bin, "Test", label="FICO bin baseline"
    )

    # Accuracy, F1, etc
    compute_classification_metrics(
        y_val, val_pred_bin, label="FICO bin baseline - Validation"
    )
    compute_classification_metrics(
        y_test, test_pred_bin, label="FICO bin baseline - Test"
    )

    # PR curve and PR-AUC on validation
    plot_pr_curve(
        y_val,
        val_pred_bin,
        label="FICO bin baseline",
        title="Validation Precision-Recall Curve - FICO bin baseline",
    )

    # ----------------------------------------------------
    # Logistic(FICO) baseline
    # ----------------------------------------------------
    fico_logit_model = fit_fico_logistic(
        X_train, y_train, fico_col="fico_mid"
    )

    val_pred_logit = predict_fico_logistic(
        fico_logit_model, X_val, fico_col="fico_mid"
    )
    test_pred_logit = predict_fico_logistic(
        fico_logit_model, X_test, fico_col="fico_mid"
    )

    val_auc_logit = evaluate_baseline(
        y_val, val_pred_logit, "Validation", label="Logistic(FICO)"
    )
    test_auc_logit = evaluate_baseline(
        y_test, test_pred_logit, "Test", label="Logistic(FICO)"
    )

    compute_classification_metrics(
        y_val, val_pred_logit, label="Logistic(FICO) - Validation"
    )
    compute_classification_metrics(
        y_test, test_pred_logit, label="Logistic(FICO) - Test"
    )

    # PR curve and PR-AUC on validation
    plot_pr_curve(
        y_val,
        val_pred_logit,
        label="Logistic(FICO)",
        title="Validation Precision-Recall Curve - Logistic(FICO)",
    )

    # (Optional) PR curve on test as well, if you want:
    # plot_pr_curve(
    #     y_test,
    #     test_pred_logit,
    #     label="Logistic(FICO) - Test",
    #     title="Test Precision-Recall Curve - Logistic(FICO)",
    # )

    # ----------------------------------------------------
    # Plot ROC curves on validation set (both baselines)
    # ----------------------------------------------------
    pred_dict_val = {
        "FICO bin baseline": val_pred_bin,
        "Logistic(FICO)": val_pred_logit,
    }
    plot_roc_curves(y_val, pred_dict_val, title="Validation ROC Curves (FICO baselines)")

    # ----------------------------------------------------
    # Save predictions
    # ----------------------------------------------------
    save_predictions("fico_bin_val_pred.csv", y_val, val_pred_bin)
    save_predictions("fico_bin_test_pred.csv", y_test, test_pred_bin)

    save_predictions("fico_logit_val_pred.csv", y_val, val_pred_logit)
    save_predictions("fico_logit_test_pred.csv", y_test, test_pred_logit)


if __name__ == "__main__":
    main()
