from sklearn.model_selection import train_test_split

from config.config import (
    TEST_SIZE,
    RANDOM_STATE,
)


def split_data(X, y):

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    return (
        X_train,
        X_valid,
        y_train,
        y_valid,
    )