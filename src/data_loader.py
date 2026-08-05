import pandas as pd

from config.config import (
    TRAIN_DATA_PATH,
    TEST_DATA_PATH,
    SUBMISSION_DATA_PATH,
)

from src.logger import logger

from src.utils import (
    print_header,
    dataframe_info,
    file_exists,
)


# ==========================================================
# Load Dataset
# ==========================================================

def load_data():

    print_header(
        "LOADING DATASET",
    )

    try:

        # ==================================================
        # Check Files
        # ==================================================

        for filepath in (

            TRAIN_DATA_PATH,

            TEST_DATA_PATH,

            SUBMISSION_DATA_PATH,

        ):

            if not file_exists(filepath):

                raise FileNotFoundError(

                    f"File Not Found : {filepath}"

                )

        # ==================================================
        # Read CSV
        # ==================================================

        train = pd.read_csv(
            TRAIN_DATA_PATH,
        )

        test = pd.read_csv(
            TEST_DATA_PATH,
        )

        submission = pd.read_csv(
            SUBMISSION_DATA_PATH,
        )

        # ==================================================
        # Information
        # ==================================================

        dataframe_info(
            train,
            "Train Dataset",
        )

        dataframe_info(
            test,
            "Test Dataset",
        )

        dataframe_info(
            submission,
            "Submission Dataset",
        )

        logger.info(
            "Dataset Loaded Successfully"
        )

        return (

            train,

            test,

            submission,

        )

    except Exception as e:

        logger.exception(
            f"Dataset Loading Failed : {e}"
        )

        raise