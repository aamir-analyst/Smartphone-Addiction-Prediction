import time

from config.config import (
    ENABLE_HYPERPARAMETER_TUNING,
    MODEL_FILE,
    PREPROCESSOR_FILE,
)

from src.logger import logger

from src.utils import (
    print_header,
)

from src.data_loader import load_data
from src.eda import run_complete_eda
from src.feature_engineering import create_features
from src.split_data import split_data
from src.preprocessing import preprocess_data
from src.cross_validation import cross_validate_model
from src.learning_curve import generate_learning_curve
from src.model_comparison import compare_models
from src.hyperparameter_tuning import tune_model
from src.train_model import train_model
from src.evaluate import evaluate_model
from src.feature_importance import plot_feature_importance
from src.predict import make_submission

from src.model_saver import (
    save_model,
    save_preprocessor,
)


# ==========================================================
# Main
# ==========================================================

def main():

    start_time = time.time()

    print_header(
        "SMARTPHONE ADDICTION PREDICTION",
    )

    try:

        # ==================================================
        # Load Dataset
        # ==================================================

        logger.info("Loading Dataset...")

        train, test, submission = load_data()

        logger.info("Dataset Loaded Successfully")

        # ==================================================
        # EDA
        # ==================================================

        logger.info("Running EDA...")

        run_complete_eda(
            train,
            test,
            submission,
        )

        logger.info("EDA Completed")

        # ==================================================
        # Features
        # ==================================================

        logger.info("Preparing Features & Target...")

        X = train.drop(
            columns=[
                "id",
                "addicted_label",
            ]
        )

        y = train["addicted_label"]

        X_test = test.drop(
            columns=[
                "id",
            ]
        )

        logger.info(
            "Features Prepared Successfully"
        )

        # ==================================================
        # Feature Engineering
        # ==================================================

        logger.info(
            "Running Feature Engineering..."
        )

        X = create_features(X)

        X_test = create_features(X_test)

        logger.info(
            "Feature Engineering Completed"
        )

        # ==================================================
        # Split
        # ==================================================

        logger.info(
            "Splitting Dataset..."
        )

        X_train, X_valid, y_train, y_valid = split_data(
            X,
            y,
        )

        logger.info(
            "Dataset Split Completed"
        )

        # ==================================================
        # Preprocessing
        # ==================================================

        logger.info(
            "Running Preprocessing..."
        )

        (
            X_train,
            X_valid,
            X_test,
            preprocessor,
        ) = preprocess_data(
            X_train,
            X_valid,
            X_test,
        )

        logger.info(
            "Preprocessing Completed"
        )

        # ==================================================
        # Cross Validation
        # ==================================================

        logger.info(
            "Running Cross Validation..."
        )

        cross_validate_model(
            X_train,
            y_train,
        )

        logger.info(
            "Cross Validation Completed"
        )

        # ==================================================
        # Learning Curve
        # ==================================================

        logger.info(
            "Generating Learning Curve..."
        )

        generate_learning_curve(
            X_train,
            y_train,
        )

        logger.info(
            "Learning Curve Completed"
        )

        # ==================================================
        # Model Comparison
        # ==================================================

        logger.info(
            "Running Model Comparison..."
        )

        compare_models(
            X_train,
            X_valid,
            y_train,
            y_valid,
        )

        logger.info(
            "Model Comparison Completed"
        )

        # ==================================================
        # Model Training
        # ==================================================

        logger.info(
            "Training Final Model..."
        )

        if ENABLE_HYPERPARAMETER_TUNING:

            logger.info(
                "Hyperparameter Tuning Enabled"
            )

            model = tune_model(
                X_train,
                y_train,
            )

        else:

            logger.info(
                "Hyperparameter Tuning Disabled"
            )

            model = train_model(
                X_train,
                y_train,
            )

        logger.info(
            "Final Model Ready"
        )

        # ==================================================
        # Save Model
        # ==================================================

        logger.info(
            "Saving Model..."
        )

        save_model(
            model,
            MODEL_FILE,
        )

        save_preprocessor(
            preprocessor,
            PREPROCESSOR_FILE,
        )

        logger.info(
            "Model Saved Successfully"
        )

        # ==================================================
        # Evaluation
        # ==================================================

        logger.info(
            "Evaluating Model..."
        )

        evaluate_model(
            model,
            X_valid,
            y_valid,
        )

        logger.info(
            "Evaluation Completed"
        )

        # ==================================================
        # Feature Importance
        # ==================================================

        logger.info(
            "Generating Feature Importance..."
        )

        try:

            feature_names = (
                preprocessor.get_feature_names_out()
            )

            plot_feature_importance(
                model,
                feature_names,
            )

        except Exception as e:

            logger.warning(
                f"Feature Importance Skipped : {e}"
            )

        logger.info(
            "Feature Importance Completed"
        )

        # ==================================================
        # Submission
        # ==================================================

        logger.info(
            "Generating Submission..."
        )

        make_submission(
            model,
            X_test,
            submission,
        )

        logger.info(
            "Submission Generated Successfully"
        )

        print_header(
            "PROJECT COMPLETED SUCCESSFULLY",
        )

    except Exception as e:

        logger.exception(
            f"Project Failed : {e}"
        )

        raise

    finally:

        execution_time = round(
            time.time() - start_time,
            2,
        )

        logger.info(
            f"Execution Time : {execution_time} sec"
        )


# ==========================================================
# Entry Point
# ==========================================================

if __name__ == "__main__":

    main()