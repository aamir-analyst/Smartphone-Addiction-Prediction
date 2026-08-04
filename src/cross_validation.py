from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
)

from config.config import RANDOM_STATE
from src.train_model import get_model


# ==========================================================
# Cross Validation
# ==========================================================

def cross_validate_model(
    X,
    y,
    n_splits=5,
):

    print("=" * 70)
    print("CROSS VALIDATION")
    print("=" * 70)

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    accuracy_scores = []
    roc_auc_scores = []
    f1_scores = []

    for fold, (train_index, valid_index) in enumerate(
        cv.split(X, y),
        start=1,
    ):

        print(f"\nFold {fold}")

        # ======================================================
        # Split
        # ======================================================

        X_train = X[train_index]
        X_valid = X[valid_index]

        y_train = y.iloc[train_index]
        y_valid = y.iloc[valid_index]

        # ======================================================
        # Fresh Model
        # ======================================================

        model = get_model()

        model.fit(
            X_train,
            y_train,
        )

        # ======================================================
        # Prediction
        # ======================================================

        predictions = model.predict(
            X_valid
        )

        probabilities = model.predict_proba(
            X_valid
        )[:, 1]

        # ======================================================
        # Metrics
        # ======================================================

        accuracy = accuracy_score(
            y_valid,
            predictions,
        )

        roc_auc = roc_auc_score(
            y_valid,
            probabilities,
        )

        f1 = f1_score(
            y_valid,
            predictions,
        )

        accuracy_scores.append(
            accuracy
        )

        roc_auc_scores.append(
            roc_auc
        )

        f1_scores.append(
            f1
        )

        print(f"Accuracy : {accuracy:.4f}")
        print(f"ROC-AUC  : {roc_auc:.4f}")
        print(f"F1 Score : {f1:.4f}")

    print("\n" + "=" * 70)
    print("CROSS VALIDATION SUMMARY")
    print("=" * 70)

    print(
        f"Mean Accuracy : {sum(accuracy_scores)/len(accuracy_scores):.4f}"
    )

    print(
        f"Mean ROC-AUC  : {sum(roc_auc_scores)/len(roc_auc_scores):.4f}"
    )

    print(
        f"Mean F1 Score : {sum(f1_scores)/len(f1_scores):.4f}"
    )

    print("=" * 70)