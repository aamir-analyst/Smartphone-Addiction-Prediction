import pandas as pd

from config.config import (
    SUBMISSION_DIR,
)


def make_submission(
    model,
    X_test,
    submission,
):

    submission["addicted_label"] = model.predict_proba(
        X_test,
    )[:, 1]

    path = (
        f"{SUBMISSION_DIR}/submission.csv"
    )

    submission.to_csv(
        path,
        index=False,
    )

    print()

    print("Submission Saved")

    print(path)