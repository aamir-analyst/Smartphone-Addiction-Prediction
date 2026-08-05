from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.logger import logger
from src.utils import print_header


# ==========================================================
# Preprocessing
# ==========================================================

def preprocess_data(
    X_train,
    X_valid,
    X_test,
):

    print_header("PREPROCESSING")

    try:

        # ==================================================
        # Mean Imputation
        # ==================================================

        mean_columns = [

            "age",
            "daily_screen_time_hours",
            "work_study_hours",
            "sleep_hours",
            "notifications_per_day",
            "app_opens_per_day",
            "weekend_screen_time",

            # Engineered Features

            "entertainment_hours",
            "productive_hours",
            "weekend_difference",
            "social_ratio",
            "gaming_ratio",
            "notification_ratio",
            "sleep_deficit",
            "screen_time_ratio",
            "productivity_ratio",
            "entertainment_ratio",
            "sleep_efficiency",
            "notifications_per_hour",
            "app_opens_per_hour",
            "screen_usage_percent",
            "sleep_ratio_24",
            "work_ratio_24",
            "entertainment_ratio_24",
            "digital_balance",
            "weekend_growth",
            "opens_per_notification",
            "notification_density",

        ]

        # ==================================================
        # Median Imputation
        # ==================================================

        median_columns = [

            "social_media_hours",
            "gaming_hours",

        ]

        # ==================================================
        # Categorical
        # ==================================================

        categorical_columns = [

            "gender",
            "stress_level",
            "academic_work_impact",

        ]

        # ==================================================
        # Pipelines
        # ==================================================

        mean_pipeline = Pipeline(

            steps=[

                (
                    "imputer",
                    SimpleImputer(
                        strategy="mean",
                    ),
                )

            ]

        )

        median_pipeline = Pipeline(

            steps=[

                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                    ),
                )

            ]

        )

        categorical_pipeline = Pipeline(

            steps=[

                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent",
                    ),
                ),

                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                    ),
                ),

            ]

        )

        # ==================================================
        # Column Transformer
        # ==================================================

        preprocessor = ColumnTransformer(

            transformers=[

                (
                    "mean",
                    mean_pipeline,
                    mean_columns,
                ),

                (
                    "median",
                    median_pipeline,
                    median_columns,
                ),

                (
                    "categorical",
                    categorical_pipeline,
                    categorical_columns,
                ),

            ]

        )

        # ==================================================
        # Fit / Transform
        # ==================================================

        X_train = preprocessor.fit_transform(
            X_train,
        )

        X_valid = preprocessor.transform(
            X_valid,
        )

        X_test = preprocessor.transform(
            X_test,
        )

        logger.info(
            "Preprocessing Completed Successfully"
        )

        return (

            X_train,

            X_valid,

            X_test,

            preprocessor,

        )

    except Exception as e:

        logger.exception(
            f"Preprocessing Failed : {e}"
        )

        raise