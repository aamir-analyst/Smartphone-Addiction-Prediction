import os

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

from src.logger import logger


# ==========================================================
# Output Directories
# ==========================================================

PLOT_DIR = "outputs/plots"
REPORT_DIR = "outputs/reports"

os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================================
# Evaluate Model
# ==========================================================

def evaluate_model(
    model,
    X_valid,
    y_valid,
):

    logger.info("=" * 70)
    logger.info("MODEL EVALUATION")
    logger.info("=" * 70)

    predictions = model.predict(X_valid)

    probabilities = model.predict_proba(
        X_valid
    )[:, 1]

    accuracy = accuracy_score(
        y_valid,
        predictions,
    )

    precision = precision_score(
        y_valid,
        predictions,
    )

    recall = recall_score(
        y_valid,
        predictions,
    )

    f1 = f1_score(
        y_valid,
        predictions,
    )

    roc_auc = roc_auc_score(
        y_valid,
        probabilities,
    )

    cm = confusion_matrix(
        y_valid,
        predictions,
    )

    report = classification_report(
        y_valid,
        predictions,
    )

    logger.info(f"Accuracy  : {accuracy:.5f}")
    logger.info(f"Precision : {precision:.5f}")
    logger.info(f"Recall    : {recall:.5f}")
    logger.info(f"F1 Score  : {f1:.5f}")
    logger.info(f"ROC-AUC   : {roc_auc:.5f}")

    print()
    print(report)

    # ======================================================
    # Confusion Matrix
    # ======================================================

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
    )

    disp.plot()

    plt.tight_layout()

    plt.savefig(
        f"{PLOT_DIR}/confusion_matrix.png",
        dpi=300,
    )

    plt.show()
    plt.close()

    # ======================================================
    # ROC Curve
    # ======================================================

    RocCurveDisplay.from_predictions(
        y_valid,
        probabilities,
    )

    plt.tight_layout()

    plt.savefig(
        f"{PLOT_DIR}/roc_curve.png",
        dpi=300,
    )

    plt.show()
    plt.close()

    # ======================================================
    # Precision Recall Curve
    # ======================================================

    PrecisionRecallDisplay.from_predictions(
        y_valid,
        probabilities,
    )

    plt.tight_layout()

    plt.savefig(
        f"{PLOT_DIR}/precision_recall_curve.png",
        dpi=300,
    )

    plt.show()
    plt.close()

    # ======================================================
    # Save Report
    # ======================================================

    with open(
        f"{REPORT_DIR}/evaluation_report.txt",
        "w",
        encoding="utf-8",
    ) as f:

        f.write("=" * 70 + "\n")
        f.write("MODEL EVALUATION REPORT\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"Accuracy  : {accuracy:.5f}\n")
        f.write(f"Precision : {precision:.5f}\n")
        f.write(f"Recall    : {recall:.5f}\n")
        f.write(f"F1 Score  : {f1:.5f}\n")
        f.write(f"ROC-AUC   : {roc_auc:.5f}\n\n")

        f.write("Classification Report\n\n")
        f.write(report)

    logger.info("Evaluation Report Saved")