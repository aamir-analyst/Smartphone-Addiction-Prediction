import os

from config.config import (
    SUBMISSION_DIR,
    REPORT_DIR,
    SUBMISSION_FILE,
    SUBMISSION_REPORT_FILE,
)

from src.logger import logger

from src.utils import (
    create_directory,
    save_dataframe,
    save_text,
    print_header,
)


# ==========================================================
# Create Directories
# ==========================================================

create_directory(
    SUBMISSION_DIR,
)

create_directory(
    REPORT_DIR,
)


# ==========================================================
# Generate Submission
# ==========================================================

def make_submission(
    model,
    X_test,
    submission,
):

    print_header(
        "GENERATING SUBMISSION",
    )

    try:

        # ==================================================
        # Prediction
        # ==================================================

        predictions = model.predict(
            X_test,
        )

        submission = submission.copy()

        submission["addicted_label"] = predictions

        # ==================================================
        # Validation
        # ==================================================

        duplicate_ids = submission[
            "id"
        ].duplicated().sum()

        missing_predictions = submission[
            "addicted_label"
        ].isnull().sum()

        prediction_distribution = (

            submission["addicted_label"]

            .value_counts()

            .sort_index()

        )

        logger.info(
            f"Rows : {len(submission)}"
        )

        logger.info(
            f"Duplicate IDs : {duplicate_ids}"
        )

        logger.info(
            f"Missing Predictions : {missing_predictions}"
        )

        logger.info(
            "\nPrediction Distribution\n"
        )

        logger.info(
            f"\n{prediction_distribution}"
        )

        # ==================================================
        # Save Submission
        # ==================================================

        submission_path = os.path.join(

            SUBMISSION_DIR,

            SUBMISSION_FILE,

        )

        save_dataframe(

            submission,

            submission_path,

        )

        logger.info(
            f"Submission Saved : {submission_path}"
        )

        # ==================================================
        # Report
        # ==================================================

        report = ""

        report += "=" * 70 + "\n"

        report += "SUBMISSION REPORT\n"

        report += "=" * 70 + "\n\n"

        report += (
            f"Rows : {len(submission)}\n"
        )

        report += (
            f"Duplicate IDs : {duplicate_ids}\n"
        )

        report += (
            f"Missing Predictions : {missing_predictions}\n\n"
        )

        report += (
            "Prediction Distribution\n\n"
        )

        report += prediction_distribution.to_string()

        report_path = os.path.join(

            REPORT_DIR,

            SUBMISSION_REPORT_FILE,

        )

        save_text(

            report,

            report_path,

        )

        logger.info(
            "Submission Report Saved"
        )

        logger.info(
            "Submission Generated Successfully"
        )

        return submission

    except Exception as e:

        logger.exception(
            f"Submission Generation Failed : {e}"
        )

        raise