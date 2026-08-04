from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


def evaluate_model(
    model,
    X_valid,
    y_valid,
):

    predictions = model.predict(X_valid)

    probabilities = model.predict_proba(
        X_valid,
    )[:, 1]

    print("=" * 50)
    print("MODEL EVALUATION")
    print("=" * 50)

    print()

    print("Accuracy")
    print(accuracy_score(
        y_valid,
        predictions,
    ))

    print()

    print("ROC AUC")
    print(roc_auc_score(
        y_valid,
        probabilities,
    ))

    print()

    print("Confusion Matrix")
    print(confusion_matrix(
        y_valid,
        predictions,
    ))

    print()

    print(classification_report(
        y_valid,
        predictions,
    ))