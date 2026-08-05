import os
import joblib

from config.config import (
    MODEL_DIR,
)

from src.logger import logger

from src.utils import (
    create_directory,
    print_header,
    file_exists,
)


# ==========================================================
# Create Model Directory
# ==========================================================

create_directory(
    MODEL_DIR,
)


# ==========================================================
# Save Model
# ==========================================================

def save_model(
    model,
    model_name,
):

    print_header(
        "MODEL SAVED",
    )

    try:

        model_path = os.path.join(

            MODEL_DIR,

            model_name,

        )

        joblib.dump(

            model,

            model_path,

        )

        logger.info(
            f"Model Path : {model_path}"
        )

        logger.info(
            "Model Saved Successfully"
        )

        return model_path

    except Exception as e:

        logger.exception(
            f"Model Saving Failed : {e}"
        )

        raise


# ==========================================================
# Save Preprocessor
# ==========================================================

def save_preprocessor(
    preprocessor,
    preprocessor_name,
):

    print_header(
        "PREPROCESSOR SAVED",
    )

    try:

        preprocessor_path = os.path.join(

            MODEL_DIR,

            preprocessor_name,

        )

        joblib.dump(

            preprocessor,

            preprocessor_path,

        )

        logger.info(
            f"Preprocessor Path : {preprocessor_path}"
        )

        logger.info(
            "Preprocessor Saved Successfully"
        )

        return preprocessor_path

    except Exception as e:

        logger.exception(
            f"Preprocessor Saving Failed : {e}"
        )

        raise


# ==========================================================
# Load Model
# ==========================================================

def load_model(
    model_name,
):

    print_header(
        "LOAD MODEL",
    )

    try:

        model_path = os.path.join(

            MODEL_DIR,

            model_name,

        )

        if not file_exists(
            model_path,
        ):

            raise FileNotFoundError(

                f"Model Not Found : {model_path}"

            )

        logger.info(
            f"Loading Model : {model_path}"
        )

        model = joblib.load(
            model_path,
        )

        logger.info(
            "Model Loaded Successfully"
        )

        return model

    except Exception as e:

        logger.exception(
            f"Model Loading Failed : {e}"
        )

        raise


# ==========================================================
# Load Preprocessor
# ==========================================================

def load_preprocessor(
    preprocessor_name,
):

    print_header(
        "LOAD PREPROCESSOR",
    )

    try:

        preprocessor_path = os.path.join(

            MODEL_DIR,

            preprocessor_name,

        )

        if not file_exists(
            preprocessor_path,
        ):

            raise FileNotFoundError(

                f"Preprocessor Not Found : {preprocessor_path}"

            )

        logger.info(
            f"Loading Preprocessor : {preprocessor_path}"
        )

        preprocessor = joblib.load(
            preprocessor_path,
        )

        logger.info(
            "Preprocessor Loaded Successfully"
        )

        return preprocessor

    except Exception as e:

        logger.exception(
            f"Preprocessor Loading Failed : {e}"
        )

        raise