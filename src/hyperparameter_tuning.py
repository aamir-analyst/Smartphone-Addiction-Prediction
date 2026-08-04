import os
import time

from sklearn.model_selection import RandomizedSearchCV

from config.config import RANDOM_STATE
from src.train_model import get_model
from src.logger import logger


# ==========================================================
# Report Directory
# ==========================================================

REPORT_DIR = "outputs/reports"

os.makedirs(
    REPORT_DIR,
    exist_ok=True,
)


# ==========================================================
# Hyperparameter Tuning
# ==========================================================

def tune_model(
    X_train,
    y_train,
):

    logger.info("=" * 70)
    logger.info("HYPERPARAMETER TUNING")
    logger.info("=" * 70)

    start_time = time.time()

    model = get_model()

    param_grid = {

        "iterations": [
            300,
            500,
            700,
        ],

        "depth": [
            4,
            6,
            8,
            10,
        ],

        "learning_rate": [
            0.01,
            0.03,
            0.05,
            0.1,
        ],

        "l2_leaf_reg": [
            1,
            3,
            5,
            7,
            9,
        ],

    }

    search = RandomizedSearchCV(

        estimator=model,

        param_distributions=param_grid,

        n_iter=20,

        scoring="roc_auc",

        cv=5,

        random_state=RANDOM_STATE,

        verbose=2,

        n_jobs=-1,

    )

    search.fit(
        X_train,
        y_train,
    )

    end_time = time.time()

    execution_time = round(
        end_time - start_time,
        2,
    )

    logger.info("Best Parameters")

    logger.info(
        search.best_params_
    )

    logger.info(
        f"Best ROC-AUC : {search.best_score_:.5f}"
    )

    logger.info(
        f"Tuning Time : {execution_time} sec"
    )

    with open(
        f"{REPORT_DIR}/tuning_report.txt",
        "w",
        encoding="utf-8",
    ) as f:

        f.write("=" * 70 + "\n")
        f.write("HYPERPARAMETER TUNING REPORT\n")
        f.write("=" * 70 + "\n\n")

        f.write("Best Parameters\n\n")

        f.write(
            str(
                search.best_params_
            )
        )

        f.write("\n\n")

        f.write(
            f"Best ROC-AUC : {search.best_score_:.5f}\n"
        )

        f.write(
            f"Tuning Time : {execution_time} sec\n"
        )

    logger.info(
        "Tuning Report Saved"
    )

    return search.best_estimator_