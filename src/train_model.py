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
    RANDOM_STATE,
)


# ==========================================================
# Models
# ==========================================================

MODELS = {

    "logistic_regression": LogisticRegression(
        random_state=RANDOM_STATE,
        max_iter=1000,
    ),

    "decision_tree": DecisionTreeClassifier(
        random_state=RANDOM_STATE,
        max_depth=10,
    ),

    "random_forest": RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_estimators=300,
        max_depth=15,
        n_jobs=-1,
    ),

    "extra_trees": ExtraTreesClassifier(
        random_state=RANDOM_STATE,
        n_estimators=300,
        max_depth=15,
        n_jobs=-1,
    ),

    "catboost": CatBoostClassifier(
        random_state=RANDOM_STATE,
        iterations=500,
        learning_rate=0.05,
        depth=8,
        loss_function="Logloss",
        eval_metric="AUC",
        verbose=0,
    ),

}


# ==========================================================
# Get Fresh Model
# ==========================================================

def get_model():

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

    model = get_model()

    model.fit(
        X_train,
        y_train,
    )

    return model