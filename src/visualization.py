import os

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

from config.config import (
    PLOT_DIR,
)

from src.logger import logger

from src.utils import (
    create_directory,
)


# ==========================================================
# Create Plot Directory
# ==========================================================

create_directory(
    PLOT_DIR,
)

DEFAULT_FIGSIZE = (10, 6)


# ==========================================================
# Save Plot
# ==========================================================

def save_plot(
    filename,
):

    try:

        filepath = os.path.join(

            PLOT_DIR,

            filename,

        )

        plt.tight_layout()

        plt.savefig(

            filepath,

            dpi=300,

            bbox_inches="tight",

        )

        plt.close("all")

        logger.info(
            f"Plot Saved : {filepath}"
        )

    except Exception as e:

        logger.exception(
            f"Saving Plot Failed : {e}"
        )

        raise


# ==========================================================
# Bar Chart
# ==========================================================

def plot_bar_chart(
    x,
    y,
    title,
    xlabel,
    ylabel,
    filename,
):

    try:

        plt.figure(
            figsize=DEFAULT_FIGSIZE,
        )

        plt.bar(
            x,
            y,
        )

        plt.title(title)

        plt.xlabel(xlabel)

        plt.ylabel(ylabel)

        plt.xticks(rotation=20)

        save_plot(filename)

    except Exception as e:

        logger.exception(
            f"Bar Chart Failed : {e}"
        )

        raise


# ==========================================================
# Horizontal Bar Chart
# ==========================================================

def plot_horizontal_bar_chart(
    x,
    y,
    title,
    xlabel,
    ylabel,
    filename,
):

    try:

        plt.figure(
            figsize=(10, 8),
        )

        plt.barh(
            y,
            x,
        )

        plt.gca().invert_yaxis()

        plt.title(title)

        plt.xlabel(xlabel)

        plt.ylabel(ylabel)

        save_plot(filename)

    except Exception as e:

        logger.exception(
            f"Horizontal Bar Chart Failed : {e}"
        )

        raise


# ==========================================================
# Line Chart
# ==========================================================

def plot_line_chart(
    x,
    y,
    title,
    xlabel,
    ylabel,
    filename,
):

    try:

        plt.figure(
            figsize=DEFAULT_FIGSIZE,
        )

        plt.plot(
            x,
            y,
            marker="o",
        )

        plt.title(title)

        plt.xlabel(xlabel)

        plt.ylabel(ylabel)

        plt.grid(True)

        save_plot(filename)

    except Exception as e:

        logger.exception(
            f"Line Chart Failed : {e}"
        )

        raise


# ==========================================================
# Histogram
# ==========================================================

def plot_histogram(
    data,
    title,
    xlabel,
    filename,
    bins=30,
):

    try:

        plt.figure(
            figsize=(8, 5),
        )

        plt.hist(
            data,
            bins=bins,
        )

        plt.title(title)

        plt.xlabel(xlabel)

        plt.ylabel("Frequency")

        save_plot(filename)

    except Exception as e:

        logger.exception(
            f"Histogram Failed : {e}"
        )

        raise


# ==========================================================
# Box Plot
# ==========================================================

def plot_boxplot(
    data,
    title,
    ylabel,
    filename,
):

    try:

        plt.figure(
            figsize=(6, 5),
        )

        plt.boxplot(
            data,
        )

        plt.title(title)

        plt.ylabel(ylabel)

        save_plot(filename)

    except Exception as e:

        logger.exception(
            f"Box Plot Failed : {e}"
        )

        raise


# ==========================================================
# Heatmap
# ==========================================================

def plot_heatmap(
    dataframe,
    title,
    filename,
):

    try:

        plt.figure(
            figsize=(12, 8),
        )

        sns.heatmap(

            dataframe,

            annot=True,

            cmap="coolwarm",

            fmt=".2f",

        )

        plt.title(title)

        save_plot(filename)

    except Exception as e:

        logger.exception(
            f"Heatmap Failed : {e}"
        )

        raise


# ==========================================================
# Confusion Matrix
# ==========================================================

def plot_confusion_matrix(
    confusion_matrix,
    filename,
):

    try:

        disp = ConfusionMatrixDisplay(

            confusion_matrix=confusion_matrix,

        )

        disp.plot()

        save_plot(filename)

    except Exception as e:

        logger.exception(
            f"Confusion Matrix Failed : {e}"
        )

        raise


# ==========================================================
# ROC Curve
# ==========================================================

def plot_roc_curve(
    y_true,
    probabilities,
    filename,
):

    try:

        RocCurveDisplay.from_predictions(

            y_true,

            probabilities,

        )

        save_plot(filename)

    except Exception as e:

        logger.exception(
            f"ROC Curve Failed : {e}"
        )

        raise


# ==========================================================
# Learning Curve
# ==========================================================

def plot_learning_curve(
    train_sizes,
    train_scores,
    validation_scores,
    filename,
):

    try:

        plt.figure(
            figsize=DEFAULT_FIGSIZE,
        )

        plt.plot(

            train_sizes,

            train_scores,

            marker="o",

            label="Training",

        )

        plt.plot(

            train_sizes,

            validation_scores,

            marker="o",

            label="Validation",

        )

        plt.xlabel(
            "Training Examples",
        )

        plt.ylabel(
            "ROC-AUC",
        )

        plt.title(
            "Learning Curve",
        )

        plt.legend()

        plt.grid(True)

        save_plot(filename)

    except Exception as e:

        logger.exception(
            f"Learning Curve Plot Failed : {e}"
        )

        raise