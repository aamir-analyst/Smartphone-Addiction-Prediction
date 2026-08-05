from sklearn.model_selection import train_test_split

from config.config import (
    TEST_SIZE,
    RANDOM_STATE,
)

from src.logger import logger

from src.utils import (
    print_header,
)


# ==========================================================
# Train / Validation Split
# ==========================================================

def split_data(
    X,
    y,
):

    print_header(
        "TRAIN VALIDATION SPLIT"
    )

    try:

        X_train, X_valid, y_train, y_valid = train_test_split(

            X,

            y,

            test_size=TEST_SIZE,

            random_state=RANDOM_STATE,

            stratify=y,

        )

        logger.info(
            f"Train Shape      : {X_train.shape}"
        )

        logger.info(
            f"Validation Shape : {X_valid.shape}"
        )

        logger.info(
            f"Train Target     : {y_train.shape}"
        )

        logger.info(
            f"Validation Target: {y_valid.shape}"
        )

        logger.info(
            "Dataset Split Successfully"
        )

        return (

            X_train,

            X_valid,

            y_train,

            y_valid,

        )

    except Exception as e:

        logger.exception(
            f"Dataset Split Failed : {e}"
        )

        raise