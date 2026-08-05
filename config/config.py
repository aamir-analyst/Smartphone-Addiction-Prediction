# ==========================================================
# PROJECT INFORMATION
# ==========================================================

PROJECT_NAME = "Smartphone Addiction Prediction"

VERSION = "1.0.0"

AUTHOR = "Aamir"

PROJECT_DESCRIPTION = (
    "Machine Learning pipeline for smartphone addiction prediction"
)

LICENSE = "MIT"


# ==========================================================
# DATA PATHS
# ==========================================================

DATA_DIR = "data"

TRAIN_DATA_PATH = f"{DATA_DIR}/train.csv"

TEST_DATA_PATH = f"{DATA_DIR}/test.csv"

SUBMISSION_DATA_PATH = f"{DATA_DIR}/sample_submission.csv"


# ==========================================================
# RANDOM SEED
# ==========================================================

RANDOM_STATE = 42


# ==========================================================
# TRAIN / VALIDATION SPLIT
# ==========================================================

TEST_SIZE = 0.20


# ==========================================================
# PIPELINE FLAGS
# ==========================================================

ENABLE_EDA = True

ENABLE_CROSS_VALIDATION = True

ENABLE_LEARNING_CURVE = True

ENABLE_MODEL_COMPARISON = True

ENABLE_HYPERPARAMETER_TUNING = False

ENABLE_FEATURE_IMPORTANCE = True

ENABLE_SUBMISSION = True


# ==========================================================
# MODEL SELECTION
# ==========================================================

MODEL_NAME = "catboost"

AVAILABLE_MODELS = (

    "logistic_regression",

    "decision_tree",

    "random_forest",

    "extra_trees",

    "catboost",

)


# ==========================================================
# CATBOOST PARAMETERS
# ==========================================================

CATBOOST_ITERATIONS = 500

CATBOOST_DEPTH = 8

CATBOOST_LEARNING_RATE = 0.05

CATBOOST_LOSS_FUNCTION = "Logloss"

CATBOOST_EVAL_METRIC = "AUC"

CATBOOST_VERBOSE = 0

CATBOOST_RANDOM_STRENGTH = 1

CATBOOST_EARLY_STOPPING_ROUNDS = 50


# ==========================================================
# PARALLEL PROCESSING
# ==========================================================

N_JOBS = -1


# ==========================================================
# CROSS VALIDATION
# ==========================================================

CV_FOLDS = 5


# ==========================================================
# HYPERPARAMETER TUNING
# ==========================================================

TUNING_ITERATIONS = 5

TUNING_CV = 3

TUNING_SCORING = "roc_auc"


# ==========================================================
# LOGGING
# ==========================================================

LOG_LEVEL = "INFO"


# ==========================================================
# OUTPUT DIRECTORIES
# ==========================================================

OUTPUT_DIR = "outputs"

MODEL_DIR = "models"

PLOT_DIR = f"{OUTPUT_DIR}/plots"

REPORT_DIR = f"{OUTPUT_DIR}/reports"

SUBMISSION_DIR = f"{OUTPUT_DIR}/submissions"

LOG_DIR = "logs"


# ==========================================================
# PLOT SETTINGS
# ==========================================================

SAVE_PLOTS = True

PLOT_DPI = 300


# ==========================================================
# FILE NAMES
# ==========================================================

MODEL_FILE = "catboost_model.pkl"

PREPROCESSOR_FILE = "preprocessor.pkl"

LOG_FILE = "project.log"

FEATURE_IMPORTANCE_FILE = "feature_importance.csv"

EVALUATION_REPORT_FILE = "evaluation_report.txt"

TUNING_REPORT_FILE = "tuning_report.txt"

SUBMISSION_FILE = "submission.csv"

SUBMISSION_REPORT_FILE = "submission_report.txt"

MODEL_COMPARISON_FILE = "model_comparison.csv"

MODEL_COMPARISON_PLOT = "model_comparison.png"

LEARNING_CURVE_PLOT = "learning_curve.png"

LEARNING_CURVE_REPORT = "learning_curve.txt"