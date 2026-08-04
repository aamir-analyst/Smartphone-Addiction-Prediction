from src.data_loader import load_data
from src.evaluate import evaluate_model
from src.predict import make_submission
from src.preprocessing import preprocess_data
from src.split_data import split_data
from src.train_model import train_model


def main():

    # Load Data
    train, test, submission = load_data()

    # Features & Target
    X = train.drop(
        columns=[
            "id",
            "addicted_label",
        ]
    )

    y = train["addicted_label"]

    X_test = test.drop(
        columns=[
            "id",
        ]
    )

    # Split
    (
        X_train,
        X_valid,
        y_train,
        y_valid,
    ) = split_data(
        X,
        y,
    )

    # Preprocess
    (
        X_train,
        X_valid,
        X_test,
        preprocessor,
    ) = preprocess_data(
        X_train,
        X_valid,
        X_test,
    )

    # Train
    model = train_model(
        X_train,
        y_train,
    )

    # Evaluate
    evaluate_model(
        model,
        X_valid,
        y_valid,
    )

    # Submission
    make_submission(
        model,
        X_test,
        submission,
    )


if __name__ == "__main__":
    main()