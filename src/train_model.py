from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from config.config import (
    MODEL_NAME,
    RANDOM_STATE,
)


MODELS = {

    "logistic_regression": LogisticRegression(
        random_state=RANDOM_STATE,
        max_iter=1000,
    ),

    "random_forest": RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_estimators=300,
    ),

}


def train_model(
    X_train,
    y_train,
):

    model = MODELS[MODEL_NAME]

    model.fit(
        X_train,
        y_train,
    )

    return model