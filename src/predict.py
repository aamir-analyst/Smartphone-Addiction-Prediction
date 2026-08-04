import os

import pandas as pd

from src.logger import logger


# ==========================================================
# Output Directory
# ==========================================================

SUBMISSION_DIR = "outputs/submissions"
REPORT_DIR = "outputs/reports"

os.makedirs(SUBMISSION_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================================
# Generate Submission
# ==========================================================

def make_submission(
    model,
    X_test,
    submission,
):

    logger.info("=" * 70)
    logger.info("GENERATING SUBMISSION")
    logger.info("=" * 70)

    # ------------------------------------------------------
    # Prediction
    # ------------------------------------------------------

    predictions = model.predict(X_test)

    submission["addicted_label"] = predictions

    # ------------------------------------------------------
    # Validation
    # ------------------------------------------------------

    duplicate_ids = submission["id"].duplicated().sum()

    missing_predictions = submission[
        "addicted_label"
    ].isnull().sum()

    prediction_distribution = (
        submission["addicted_label"]
        .value_counts()
        .sort_index()
    )

    logger.info(
        f"Duplicate IDs : {duplicate_ids}"
    )

    logger.info(
        f"Missing Predictions : {missing_predictions}"
    )

    logger.info("Prediction Distribution")

    logger.info(
        f"\n{prediction_distribution}"
    )

    # ------------------------------------------------------
    # Save Submission
    # ------------------------------------------------------

    submission_path = (
        f"{SUBMISSION_DIR}/submission.csv"
    )

    submission.to_csv(
        submission_path,
        index=False,
    )

    logger.info(
        f"Submission Saved : {submission_path}"
    )

    # ------------------------------------------------------
    # Save Report
    # ------------------------------------------------------

    report_path = (
        f"{REPORT_DIR}/submission_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as f:

        f.write("=" * 70 + "\n")
        f.write("SUBMISSION REPORT\n")
        f.write("=" * 70 + "\n\n")

        f.write(
            f"Rows : {len(submission)}\n"
        )

        f.write(
            f"Duplicate IDs : {duplicate_ids}\n"
        )

        f.write(
            f"Missing Predictions : {missing_predictions}\n\n"
        )

        f.write("Prediction Distribution\n\n")

        f.write(
            prediction_distribution.to_string()
        )

    logger.info(
        "Submission Report Saved"
    )