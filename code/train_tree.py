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
from sklearn.tree import DecisionTreeClassifier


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
# Function 2: hyperparameter tuning for Decision Tree
# --------------------------------------------------------
def tune_decision_tree(X_train, y_train, X_val, y_val):
    """
    Grid search for a DecisionTreeClassifier.
    We search a slightly wider range of max_depth and min_samples_leaf
    to see if a more complex tree significantly improves AUC.
    """
    candidate_criterion = ["gini", "entropy"]
    candidate_max_depth = [4, 6, 8, 10]
    candidate_min_samples_leaf = [10, 50, 200]
    candidate_class_weight = [None, "balanced"]

    results = []
    best_auc = -1.0
    best_model = None
    best_params = None

    print("Tuning Decision Tree hyperparameters:")
    for crit in candidate_criterion:
        for depth in candidate_max_depth:
            for min_leaf in candidate_min_samples_leaf:
                for cw in candidate_class_weight:
                    model = DecisionTreeClassifier(
                        criterion=crit,
                        max_depth=depth,
                        min_samples_leaf=min_leaf,
                        class_weight=cw,
                        random_state=42
                    )

                    model.fit(X_train, y_train)
                    val_pred = model.predict_proba(X_val)[:, 1]
                    val_auc = roc_auc_score(y_val, val_pred)

                    params = {
                        "criterion": crit,
                        "max_depth": depth,
                        "min_samples_leaf": min_leaf,
                        "class_weight": cw
                    }
                    results.append((params, val_auc))

                    print(
                        "  params = {}, -> Val AUC = {:.4f}".format(
                            params, val_auc
                        )
                    )

                    if val_auc > best_auc:
                        best_auc = val_auc
                        best_model = model
                        best_params = params

    print("\nSummary of Decision Tree hyperparameter search:")
    for params, auc in results:
        print(f"  {params} -> AUC = {auc:.4f}")

    print(f"\nBest Decision Tree params: {best_params}, best AUC = {best_auc:.4f}")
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
def plot_roc(y_true, pred_probs, title="ROC Curve (Decision Tree)"):
    """
    Plot ROC curve for the given true labels and predicted probabilities.
    """
    fpr, tpr, _ = roc_curve(y_true, pred_probs)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label="Decision Tree")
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
# Main function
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

    # Step 2: hyperparameter tuning for Decision Tree
    best_model, best_params, best_val_auc = tune_decision_tree(X_train, y_train, X_val, y_val)
    print("Decision Tree tuning finished.")

    # Step 3: evaluate best model on validation and test sets
    val_pred, val_auc = evaluate_model(best_model, X_val, y_val, "Validation (best Tree)")
    test_pred, test_auc = evaluate_model(best_model, X_test, y_test, "Test (best Tree)")
        
    # Classification metrics
    compute_classification_metrics(
    y_val, val_pred, label="DT - Validation"
    )
    compute_classification_metrics(
        y_test, test_pred, label="DT - Test"
    )

    plot_pr_curve(
        y_val, val_pred,
        label="DT",
        title="Validation Precision-Recall Curve - DT",
    )

    # Step 4: plot ROC curve on validation set
    plot_roc(y_val, val_pred, title="Validation ROC Curve (Best Decision Tree)")

    # Step 5: save predictions
    save_predictions("tree_val_pred.csv", y_val, val_pred)
    save_predictions("tree_test_pred.csv", y_test, test_pred)


# --------------------------------------------------------
# Run main
# --------------------------------------------------------
if __name__ == "__main__":
    main()