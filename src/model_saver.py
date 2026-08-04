import os
import joblib


# ==========================================================
# Create Models Folder
# ==========================================================

MODEL_DIR = "models"

os.makedirs(
    MODEL_DIR,
    exist_ok=True,
)


# ==========================================================
# Save Model
# ==========================================================

def save_model(
    model,
    filename="model.pkl",
):

    path = os.path.join(
        MODEL_DIR,
        filename,
    )

    joblib.dump(
        model,
        path,
    )

    print()

    print("=" * 70)
    print("MODEL SAVED")
    print("=" * 70)
    print(path)


# ==========================================================
# Load Model
# ==========================================================

def load_model(
    filename="model.pkl",
):

    path = os.path.join(
        MODEL_DIR,
        filename,
    )

    model = joblib.load(
        path,
    )

    print()

    print("=" * 70)
    print("MODEL LOADED")
    print("=" * 70)
    print(path)

    return model


# ==========================================================
# Save Preprocessor
# ==========================================================

def save_preprocessor(
    preprocessor,
    filename="preprocessor.pkl",
):

    path = os.path.join(
        MODEL_DIR,
        filename,
    )

    joblib.dump(
        preprocessor,
        path,
    )

    print()

    print("=" * 70)
    print("PREPROCESSOR SAVED")
    print("=" * 70)
    print(path)


# ==========================================================
# Load Preprocessor
# ==========================================================

def load_preprocessor(
    filename="preprocessor.pkl",
):

    path = os.path.join(
        MODEL_DIR,
        filename,
    )

    preprocessor = joblib.load(
        path,
    )

    print()

    print("=" * 70)
    print("PREPROCESSOR LOADED")
    print("=" * 70)
    print(path)

    return preprocessor