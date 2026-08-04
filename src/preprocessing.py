from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def preprocess_data(
    X_train,
    X_valid,
    X_test,
):

    # =====================================
    # Mean Imputation Columns
    # =====================================

    mean_columns = [

        "age",

        "daily_screen_time_hours",

        "work_study_hours",

        "sleep_hours",

        "notifications_per_day",

        "app_opens_per_day",

        "weekend_screen_time",

        # -------- Feature Engineering --------

        "entertainment_hours",

        "productive_hours",

        "weekend_difference",

        "social_ratio",

        "gaming_ratio",

        "notification_ratio",

        "sleep_deficit",

        "screen_time_ratio",

    ]

    # =====================================
    # Median Imputation Columns
    # =====================================

    median_columns = [

        "social_media_hours",

        "gaming_hours",

    ]

    # =====================================
    # Categorical Columns
    # =====================================

    categorical_columns = [

        "gender",

        "stress_level",

        "academic_work_impact",

    ]

    # =====================================
    # Mean Pipeline
    # =====================================

    mean_pipeline = Pipeline(

        steps=[

            (
                "imputer",
                SimpleImputer(
                    strategy="mean",
                ),
            ),

        ]

    )

    # =====================================
    # Median Pipeline
    # =====================================

    median_pipeline = Pipeline(

        steps=[

            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                ),
            ),

        ]

    )

    # =====================================
    # Categorical Pipeline
    # =====================================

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

    # =====================================
    # Column Transformer
    # =====================================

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

    # =====================================
    # Train
    # =====================================

    X_train = preprocessor.fit_transform(
        X_train
    )

    # =====================================
    # Validation
    # =====================================

    X_valid = preprocessor.transform(
        X_valid
    )

    # =====================================
    # Test
    # =====================================

    X_test = preprocessor.transform(
        X_test
    )

    return (
        X_train,
        X_valid,
        X_test,
        preprocessor,
    )