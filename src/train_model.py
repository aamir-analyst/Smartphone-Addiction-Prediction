from sklearn.base import clone

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
)

from catboost import CatBoostClassifier

from config.config import (
    MODEL_NAME,
    AVAILABLE_MODELS,
    RANDOM_STATE,
    N_JOBS,
    CATBOOST_ITERATIONS,
    CATBOOST_DEPTH,
    CATBOOST_LEARNING_RATE,
    CATBOOST_LOSS_FUNCTION,
    CATBOOST_EVAL_METRIC,
    CATBOOST_VERBOSE,
)

from src.logger import logger
from src.utils import print_header


# ==========================================================
# Models
# ==========================================================

MODELS = {

    "logistic_regression": LogisticRegression(
        random_state=RANDOM_STATE,
        max_iter=3000,
    ),

    "decision_tree": DecisionTreeClassifier(
        random_state=RANDOM_STATE,
        max_depth=10,
    ),

    "random_forest": RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_estimators=300,
        max_depth=15,
        n_jobs=N_JOBS,
    ),

    "extra_trees": ExtraTreesClassifier(
        random_state=RANDOM_STATE,
        n_estimators=300,
        max_depth=15,
        n_jobs=N_JOBS,
    ),

    "catboost": CatBoostClassifier(
        random_state=RANDOM_STATE,
        iterations=CATBOOST_ITERATIONS,
        depth=CATBOOST_DEPTH,
        learning_rate=CATBOOST_LEARNING_RATE,
        loss_function=CATBOOST_LOSS_FUNCTION,
        eval_metric=CATBOOST_EVAL_METRIC,
        verbose=CATBOOST_VERBOSE,
        thread_count=N_JOBS,
    ),
}


# ==========================================================
# Get Fresh Model
# ==========================================================

def get_model():

    if MODEL_NAME not in AVAILABLE_MODELS:

        raise ValueError(
            f"Invalid MODEL_NAME: {MODEL_NAME}\n"
            f"Available Models: {AVAILABLE_MODELS}"
        )

    logger.info(
        f"Selected Model : {MODEL_NAME}"
    )

    return clone(
        MODELS[MODEL_NAME]
    )


# ==========================================================
# Train Model
# ==========================================================

def train_model(
    X_train,
    y_train,
):

    print_header(
        "MODEL TRAINING"
    )

    try:

        model = get_model()

        logger.info(
            "Training Started..."
        )

        model.fit(
            X_train,
            y_train,
        )

        logger.info(
            "Model Training Completed Successfully"
        )

        return model

    except Exception as e:

        logger.exception(
            f"Model Training Failed : {e}"
        )

        raise