import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from config.config import (
    REPORT_DIR,
    EVALUATION_REPORT_FILE,
)

from src.logger import logger

from src.utils import (
    create_directory,
    save_text,
    print_header,
)

from src.visualization import (
    plot_confusion_matrix,
    plot_roc_curve,
)


# ==========================================================
# Create Directory
# ==========================================================

create_directory(
    REPORT_DIR,
)


# ==========================================================
# Evaluate Model
# ==========================================================

def evaluate_model(
    model,
    X_valid,
    y_valid,
):

    print_header(
        "MODEL EVALUATION",
    )

    try:

        # ==================================================
        # Prediction
        # ==================================================

        predictions = model.predict(
            X_valid,
        )

        probabilities = model.predict_proba(
            X_valid,
        )[:, 1]

        # ==================================================
        # Metrics
        # ==================================================

        accuracy = accuracy_score(
            y_valid,
            predictions,
        )

        precision = precision_score(
            y_valid,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_valid,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_valid,
            predictions,
            zero_division=0,
        )

        roc_auc = roc_auc_score(
            y_valid,
            probabilities,
        )

        logger.info(
            f"Accuracy  : {accuracy:.5f}"
        )

        logger.info(
            f"Precision : {precision:.5f}"
        )

        logger.info(
            f"Recall    : {recall:.5f}"
        )

        logger.info(
            f"F1 Score  : {f1:.5f}"
        )

        logger.info(
            f"ROC-AUC   : {roc_auc:.5f}"
        )

        # ==================================================
        # Classification Report
        # ==================================================

        report = classification_report(
            y_valid,
            predictions,
            zero_division=0,
        )

        logger.info(
            "\n" + report
        )

        # ==================================================
        # Confusion Matrix
        # ==================================================

        cm = confusion_matrix(
            y_valid,
            predictions,
        )

        plot_confusion_matrix(
            cm,
            "confusion_matrix.png",
        )

        logger.info(
            "Confusion Matrix Saved"
        )

        # ==================================================
        # ROC Curve
        # ==================================================

        plot_roc_curve(
            y_valid,
            probabilities,
            "roc_curve.png",
        )

        logger.info(
            "ROC Curve Saved"
        )

        # ==================================================
        # Save Report
        # ==================================================

        report_text = ""

        report_text += "=" * 70 + "\n"
        report_text += "MODEL EVALUATION REPORT\n"
        report_text += "=" * 70 + "\n\n"

        report_text += (
            f"Accuracy  : {accuracy:.5f}\n"
        )

        report_text += (
            f"Precision : {precision:.5f}\n"
        )

        report_text += (
            f"Recall    : {recall:.5f}\n"
        )

        report_text += (
            f"F1 Score  : {f1:.5f}\n"
        )

        report_text += (
            f"ROC-AUC   : {roc_auc:.5f}\n\n"
        )

        report_text += "Classification Report\n\n"

        report_text += report

        report_path = os.path.join(

            REPORT_DIR,

            EVALUATION_REPORT_FILE,

        )

        save_text(

            report_text,

            report_path,

        )

        logger.info(
            "Evaluation Report Saved"
        )

        logger.info(
            "Model Evaluation Completed Successfully"
        )

        # ==================================================
        # Return Metrics
        # ==================================================

        return {

            "accuracy": accuracy,

            "precision": precision,

            "recall": recall,

            "f1_score": f1,

            "roc_auc": roc_auc,

        }

    except Exception as e:

        logger.exception(
            f"Model Evaluation Failed : {e}"
        )

        raise