import os

import numpy as np

from sklearn.model_selection import learning_curve

from config.config import (
    REPORT_DIR,
    LEARNING_CURVE_REPORT,
    LEARNING_CURVE_PLOT,
    RANDOM_STATE,
    CV_FOLDS,
    N_JOBS,
)

from src.logger import logger

from src.train_model import get_model

from src.utils import (
    create_directory,
    save_text,
    print_header,
)

from src.visualization import (
    plot_learning_curve,
)


# ==========================================================
# Create Report Directory
# ==========================================================

create_directory(
    REPORT_DIR,
)


# ==========================================================
# Learning Curve
# ==========================================================

def generate_learning_curve(
    X_train,
    y_train,
):

    print_header(
        "LEARNING CURVE",
    )

    logger.info(
        "Generating Learning Curve..."
    )

    try:

        # ==================================================
        # Get Fresh Model
        # ==================================================

        model = get_model()

        # ==================================================
        # Generate Learning Curve
        # ==================================================

        train_sizes, train_scores, validation_scores = learning_curve(

            estimator=model,

            X=X_train,

            y=y_train,

            cv=CV_FOLDS,

            scoring="roc_auc",

            train_sizes=np.linspace(
                0.1,
                1.0,
                10,
            ),

            shuffle=True,

            random_state=RANDOM_STATE,

            n_jobs=N_JOBS,

        )

        # ==================================================
        # Mean Scores
        # ==================================================

        train_mean = train_scores.mean(
            axis=1,
        )

        validation_mean = validation_scores.mean(
            axis=1,
        )

        # ==================================================
        # Plot
        # ==================================================

        plot_learning_curve(

            train_sizes,

            train_mean,

            validation_mean,

            LEARNING_CURVE_PLOT,

        )

        logger.info(
            "Learning Curve Plot Saved"
        )

        # ==================================================
        # Report
        # ==================================================

        report = ""

        report += "=" * 70 + "\n"
        report += "LEARNING CURVE REPORT\n"
        report += "=" * 70 + "\n\n"

        for i in range(len(train_sizes)):

            report += (
                f"Training Size        : {train_sizes[i]}\n"
            )

            report += (
                f"Training ROC-AUC     : {train_mean[i]:.5f}\n"
            )

            report += (
                f"Validation ROC-AUC   : {validation_mean[i]:.5f}\n\n"
            )

        report_path = os.path.join(

            REPORT_DIR,

            LEARNING_CURVE_REPORT,

        )

        save_text(

            report,

            report_path,

        )

        logger.info(
            "Learning Curve Report Saved"
        )

        logger.info(
            "Learning Curve Completed Successfully"
        )

        return {

            "train_sizes": train_sizes,

            "train_scores": train_mean,

            "validation_scores": validation_mean,

        }

    except Exception as e:

        logger.exception(
            f"Learning Curve Failed : {e}"
        )

        raise