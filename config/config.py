# ==========================================================
# DATA PATHS
# ==========================================================

TRAIN_DATA_PATH = "data/train.csv"

TEST_DATA_PATH = "data/test.csv"

SUBMISSION_DATA_PATH = "data/sample_submission.csv"


# ==========================================================
# RANDOM SEED
# ==========================================================

RANDOM_STATE = 42


# ==========================================================
# TRAIN / VALIDATION SPLIT
# ==========================================================

TEST_SIZE = 0.20


# ==========================================================
# MODEL SELECTION
# ==========================================================

MODEL_NAME = "catboost"

# Available Models:
# logistic_regression
# decision_tree
# random_forest
# extra_trees
# catboost


# ==========================================================
# CATBOOST PARAMETERS
# ==========================================================

CATBOOST_ITERATIONS = 500

CATBOOST_DEPTH = 8

CATBOOST_LEARNING_RATE = 0.05

CATBOOST_LOSS_FUNCTION = "Logloss"

CATBOOST_EVAL_METRIC = "AUC"

CATBOOST_VERBOSE = 0


# ==========================================================
# CROSS VALIDATION
# ==========================================================

CV_FOLDS = 5


# ==========================================================
# HYPERPARAMETER TUNING
# ==========================================================

ENABLE_HYPERPARAMETER_TUNING = False

TUNING_ITERATIONS = 5

TUNING_CV = 3

TUNING_SCORING = "roc_auc"


# ==========================================================
# OUTPUT DIRECTORIES
# ==========================================================

MODEL_DIR = "models"

PLOT_DIR = "outputs/plots"

REPORT_DIR = "outputs/reports"

SUBMISSION_DIR = "outputs/submissions"

LOG_DIR = "logs"


# ==========================================================
# FILE NAMES
# ==========================================================

MODEL_FILE = "catboost_model.pkl"

PREPROCESSOR_FILE = "preprocessor.pkl"

SUBMISSION_FILE = "submission.csv"

FEATURE_IMPORTANCE_FILE = "feature_importance.csv"

EVALUATION_REPORT_FILE = "evaluation_report.txt"

TUNING_REPORT_FILE = "tuning_report.txt"

SUBMISSION_REPORT_FILE = "submission_report.txt"