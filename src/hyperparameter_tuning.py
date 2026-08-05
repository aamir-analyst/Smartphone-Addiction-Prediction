import os
import time

from sklearn.model_selection import RandomizedSearchCV

from config.config import (
    RANDOM_STATE,
    REPORT_DIR,
    TUNING_ITERATIONS,
    TUNING_CV,
    TUNING_SCORING,
    TUNING_REPORT_FILE,
    N_JOBS,
    CATBOOST_VERBOSE,
)

from src.logger import logger

from src.train_model import get_model

from src.utils import (
    create_directory,
    print_header,
    save_text,
)


# ==========================================================
# Create Report Directory
# ==========================================================

create_directory(
    REPORT_DIR,
)


# ==========================================================
# Hyperparameter Tuning
# ==========================================================

def tune_model(
    X_train,
    y_train,
):

    print_header(
        "HYPERPARAMETER TUNING",
    )

    start_time = time.time()

    try:

        model = get_model()

        # ==================================================
        # Parameter Grid
        # ==================================================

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

                0.10,

            ],

            "l2_leaf_reg": [

                1,

                3,

                5,

                7,

                9,

            ],

            "verbose": [

                CATBOOST_VERBOSE,

            ],

        }

        # ==================================================
        # Randomized Search
        # ==================================================

        search = RandomizedSearchCV(

            estimator=model,

            param_distributions=param_grid,

            n_iter=TUNING_ITERATIONS,

            cv=TUNING_CV,

            scoring=TUNING_SCORING,

            random_state=RANDOM_STATE,

            n_jobs=N_JOBS,

            verbose=2,

            refit=True,

        )

        logger.info(
            "Running Randomized Search..."
        )

        search.fit(

            X_train,

            y_train,

        )

        execution_time = round(

            time.time() - start_time,

            2,

        )

        # ==================================================
        # Best Result
        # ==================================================

        print_header(
            "BEST PARAMETERS",
        )

        logger.info(
            search.best_params_
        )

        logger.info(
            f"Best ROC-AUC : {search.best_score_:.5f}"
        )

        logger.info(
            f"Tuning Time : {execution_time} sec"
        )

        # ==================================================
        # Report
        # ==================================================

        report = ""

        report += "=" * 70 + "\n"

        report += "HYPERPARAMETER TUNING REPORT\n"

        report += "=" * 70 + "\n\n"

        report += "Best Parameters\n\n"

        for key, value in search.best_params_.items():

            report += f"{key} : {value}\n"

        report += "\n"

        report += (

            f"Best ROC-AUC : "

            f"{search.best_score_:.5f}\n"

        )

        report += (

            f"Tuning Time : "

            f"{execution_time} sec\n"

        )

        report_path = os.path.join(

            REPORT_DIR,

            TUNING_REPORT_FILE,

        )

        save_text(

            report,

            report_path,

        )

        logger.info(
            "Hyperparameter Tuning Completed"
        )

        return search.best_estimator_

    except Exception as e:

        logger.exception(

            f"Hyperparameter Tuning Failed : {e}"

        )

        raise