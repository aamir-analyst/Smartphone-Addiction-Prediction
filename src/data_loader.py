import pandas as pd

from config.config import (
    TRAIN_PATH,
    TEST_PATH,
    SUBMISSION_PATH,
)


def load_data():

    train = pd.read_csv(TRAIN_PATH)

    test = pd.read_csv(TEST_PATH)

    submission = pd.read_csv(SUBMISSION_PATH)

    return train, test, submission