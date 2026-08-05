import numpy as np

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
)

from config.config import (
    RANDOM_STATE,
    CV_FOLDS,
    REPORT_DIR,
)

from src.logger import logger
from src.train_model import get_model
from src.utils import (
    print_header,
    save_text,
)


# ==========================================================
# Cross Validation
# ==========================================================

def cross_validate_model(
    X,
    y,
):

    print_header(
        "CROSS VALIDATION"
    )

    try:

        cv = StratifiedKFold(

            n_splits=CV_FOLDS,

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

            logger.info(f"Fold {fold}")

            X_train = X[train_index]
            X_valid = X[valid_index]

            y_train = y.iloc[train_index]
            y_valid = y.iloc[valid_index]

            model = get_model()

            model.fit(
                X_train,
                y_train,
            )

            predictions = model.predict(
                X_valid,
            )

            probabilities = model.predict_proba(
                X_valid,
            )[:, 1]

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
                accuracy,
            )

            roc_auc_scores.append(
                roc_auc,
            )

            f1_scores.append(
                f1,
            )

            logger.info(
                f"Accuracy : {accuracy:.5f}"
            )

            logger.info(
                f"ROC-AUC  : {roc_auc:.5f}"
            )

            logger.info(
                f"F1 Score : {f1:.5f}"
            )

        mean_accuracy = np.mean(
            accuracy_scores,
        )

        mean_auc = np.mean(
            roc_auc_scores,
        )

        mean_f1 = np.mean(
            f1_scores,
        )

        logger.info("=" * 70)

        logger.info("CROSS VALIDATION SUMMARY")

        logger.info("=" * 70)

        logger.info(
            f"Mean Accuracy : {mean_accuracy:.5f}"
        )

        logger.info(
            f"Mean ROC-AUC  : {mean_auc:.5f}"
        )

        logger.info(
            f"Mean F1 Score : {mean_f1:.5f}"
        )

        report = ""

        report += "=" * 70 + "\n"

        report += "CROSS VALIDATION REPORT\n"

        report += "=" * 70 + "\n\n"

        report += f"Mean Accuracy : {mean_accuracy:.5f}\n"

        report += f"Mean ROC-AUC  : {mean_auc:.5f}\n"

        report += f"Mean F1 Score : {mean_f1:.5f}\n"

        save_text(
            report,
            f"{REPORT_DIR}/cross_validation.txt",
        )

        logger.info(
            "Cross Validation Report Saved"
        )

        return {

            "accuracy": mean_accuracy,

            "roc_auc": mean_auc,

            "f1_score": mean_f1,

        }

    except Exception as e:

        logger.exception(
            f"Cross Validation Failed : {e}"
        )

        raise