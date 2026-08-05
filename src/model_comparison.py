import os
import time

import pandas as pd

from sklearn.base import clone

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from config.config import (
    REPORT_DIR,
    MODEL_COMPARISON_FILE,
    MODEL_COMPARISON_PLOT,
)

from src.logger import logger

from src.train_model import MODELS

from src.utils import (
    create_directory,
    save_dataframe,
    print_header,
)

from src.visualization import (
    plot_bar_chart,
)


# ==========================================================
# Create Directory
# ==========================================================

create_directory(
    REPORT_DIR,
)


# ==========================================================
# Compare Models
# ==========================================================

def compare_models(
    X_train,
    X_valid,
    y_train,
    y_valid,
):

    print_header(
        "MODEL COMPARISON",
    )

    results = []

    for model_name, base_model in MODELS.items():

        try:

            logger.info(
                f"Training {model_name}..."
            )

            model = clone(
                base_model,
            )

            start_time = time.time()

            model.fit(
                X_train,
                y_train,
            )

            training_time = round(
                time.time() - start_time,
                2,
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
                f"Accuracy : {accuracy:.5f}"
            )

            logger.info(
                f"Precision: {precision:.5f}"
            )

            logger.info(
                f"Recall   : {recall:.5f}"
            )

            logger.info(
                f"F1 Score : {f1:.5f}"
            )

            logger.info(
                f"ROC-AUC  : {roc_auc:.5f}"
            )

            logger.info(
                f"Training Time : {training_time} sec"
            )

            logger.info(
                "-" * 70
            )

            results.append(

                {

                    "Model": model_name,

                    "Accuracy": accuracy,

                    "Precision": precision,

                    "Recall": recall,

                    "F1 Score": f1,

                    "ROC-AUC": roc_auc,

                    "Training Time": training_time,

                }

            )

        except Exception as e:

            logger.exception(
                f"{model_name} Failed : {e}"
            )

    # ======================================================
    # No Successful Models
    # ======================================================

    if len(results) == 0:

        raise RuntimeError(
            "No model trained successfully."
        )

    # ======================================================
    # Results DataFrame
    # ======================================================

    results = pd.DataFrame(
        results,
    )

    results = results.sort_values(
        by="ROC-AUC",
        ascending=False,
    ).reset_index(
        drop=True,
    )

    # ======================================================
    # Save CSV
    # ======================================================

    csv_path = os.path.join(

        REPORT_DIR,

        MODEL_COMPARISON_FILE,

    )

    save_dataframe(

        results,

        csv_path,

    )

    logger.info(
        f"Comparison Report Saved : {csv_path}"
    )

    # ======================================================
    # Plot
    # ======================================================

    plot_bar_chart(

        x=results["Model"],

        y=results["ROC-AUC"],

        title="Model Comparison (ROC-AUC)",

        xlabel="Models",

        ylabel="ROC-AUC",

        filename=MODEL_COMPARISON_PLOT,

    )

    logger.info(
        "Comparison Plot Saved"
    )

    # ======================================================
    # Best Model
    # ======================================================

    print_header(
        "BEST MODEL",
    )

    logger.info(

        f"Model : {results.iloc[0]['Model']}"

    )

    logger.info(

        f"ROC-AUC : {results.iloc[0]['ROC-AUC']:.5f}"

    )

    logger.info(

        f"Accuracy : {results.iloc[0]['Accuracy']:.5f}"

    )

    logger.info(

        f"F1 Score : {results.iloc[0]['F1 Score']:.5f}"

    )

    return results