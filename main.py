import time

from src.logger import logger
from src.cross_validation import cross_validate_model
from src.data_loader import load_data
from src.eda import run_complete_eda
from src.hyperparameter_tuning import tune_model
from src.feature_engineering import create_features
from src.split_data import split_data
from src.preprocessing import preprocess_data
from src.train_model import train_model
from src.evaluate import evaluate_model
from src.feature_importance import plot_feature_importance
from src.predict import make_submission
from src.model_saver import (
    save_model,
    save_preprocessor,
)


def main():

    start_time = time.time()

    logger.info("=" * 70)
    logger.info("SMARTPHONE ADDICTION PREDICTION")
    logger.info("=" * 70)

    try:

        # ==========================================================
        # Load Dataset
        # ==========================================================

        logger.info("Loading Dataset...")

        train, test, submission = load_data()

        logger.info("Dataset Loaded Successfully")

        # ==========================================================
        # Exploratory Data Analysis
        # ==========================================================

        logger.info("Running EDA...")

        run_complete_eda(
            train,
            test,
            submission,
        )

        logger.info("EDA Completed")

        # ==========================================================
        # Features & Target
        # ==========================================================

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

        logger.info("Features Prepared Successfully")

        # ==========================================================
        # Feature Engineering
        # ==========================================================

        logger.info("Creating Features...")

        X = create_features(X)
        X_test = create_features(X_test)

        logger.info("Feature Engineering Completed")

        # ==========================================================
        # Train Validation Split
        # ==========================================================

        logger.info("Splitting Dataset...")

        X_train, X_valid, y_train, y_valid = split_data(
            X,
            y,
        )

        logger.info("Dataset Split Completed")

        # ==========================================================
        # Data Preprocessing
        # ==========================================================

        logger.info("Running Preprocessing...")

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

        logger.info("Preprocessing Completed")



        # ==========================================================
        # Cross Validation
        # ==========================================================

        logger.info("Running Cross Validation...")

        cross_validate_model(
    
    X_train,
    y_train,
)

        logger.info("Cross Validation Completed")


        logger.info("Running Hyperparameter Tuning...")

        model = tune_model(
    X_train,
    y_train,
)

        logger.info("Hyperparameter Tuning Completed")


        # ==========================================================
        # Model Training
        # ==========================================================

        logger.info("Training Model...")

        model = train_model(
            X_train,
            y_train,
        )

        logger.info("Model Training Completed")

        # ==========================================================
        # Save Model
        # ==========================================================

        logger.info("Saving Model...")

        save_model(
            model,
            "catboost_model.pkl",
        )

        save_preprocessor(
            preprocessor,
            "preprocessor.pkl",
        )

        logger.info("Model Saved Successfully")

        # ==========================================================
        # Model Evaluation
        # ==========================================================

        logger.info("Evaluating Model...")

        evaluate_model(
            model,
            X_valid,
            y_valid,
        )

        logger.info("Evaluation Completed")

        # ==========================================================
        # Feature Importance
        # ==========================================================

        logger.info("Generating Feature Importance...")

        try:

            feature_names = preprocessor.get_feature_names_out()

            plot_feature_importance(
                model,
                feature_names,
            )

            logger.info("Feature Importance Saved")

        except Exception as e:

            logger.warning(
                f"Feature Importance Skipped: {e}"
            )

        # ==========================================================
        # Generate Submission
        # ==========================================================

        logger.info("Generating Submission...")

        make_submission(
            model,
            X_test,
            submission,
        )

        logger.info("Submission Saved Successfully")

    except Exception as e:

        logger.exception(
            f"Project Failed: {e}"
        )

    end_time = time.time()

    execution_time = round(
        end_time - start_time,
        2,
    )

    logger.info("=" * 70)
    logger.info("PROJECT COMPLETED SUCCESSFULLY")
    logger.info(f"Execution Time : {execution_time} sec")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()