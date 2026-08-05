import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config.config import (
    REPORT_DIR,
)

from src.logger import logger

from src.utils import (
    create_directory,
    save_text,
    print_header,
)

# ==========================================================
# Create Report Directory
# ==========================================================

create_directory(
    REPORT_DIR,
)

# ==========================================================
# Dataset Overview
# ==========================================================

def dataset_overview(
    train,
    test,
    submission,
):

    print_header(
        "DATASET OVERVIEW",
    )

    logger.info(
        f"Train Shape      : {train.shape}"
    )

    logger.info(
        f"Test Shape       : {test.shape}"
    )

    logger.info(
        f"Submission Shape : {submission.shape}"
    )

    logger.info("\nColumns")

    logger.info(
        train.columns.tolist()
    )

    logger.info("\nData Types")

    logger.info(
        train.dtypes
    )

    # ==========================================================
# Missing Value Analysis
# ==========================================================

def missing_value_analysis(
    train,
    test,
):

    print_header(
        "MISSING VALUE ANALYSIS",
    )

    train_missing = (

        train.isnull().mean()

        * 100

    ).sort_values(
        ascending=False,
    )

    test_missing = (

        test.isnull().mean()

        * 100

    ).sort_values(
        ascending=False,
    )

    logger.info(
        "\nTrain Missing Values (%)"
    )

    logger.info(
        train_missing
    )

    logger.info(
        "\nTest Missing Values (%)"
    )

    logger.info(
        test_missing
    )

    # ==========================================================
# Duplicate Analysis
# ==========================================================

def duplicate_analysis(
    train,
    test,
):

    print_header(
        "DUPLICATE ANALYSIS",
    )

    logger.info(
        f"Train Duplicates : {train.duplicated().sum()}"
    )

    logger.info(
        f"Test Duplicates  : {test.duplicated().sum()}"
    )

    # ==========================================================
# Target Analysis
# ==========================================================

def target_analysis(
    train,
):

    print_header(
        "TARGET ANALYSIS",
    )

    value_counts = train[
        "addicted_label"
    ].value_counts()

    percentage = train[
        "addicted_label"
    ].value_counts(
        normalize=True,
    ) * 100

    logger.info("\nValue Counts")

    logger.info(
        value_counts
    )

    logger.info("\nPercentage")

    logger.info(
        percentage
    )

    plt.figure(
        figsize=(6,5),
    )

    value_counts.plot(
        kind="bar",
    )

    plt.title(
        "Target Distribution",
    )

    plt.xlabel(
        "Addicted Label",
    )

    plt.ylabel(
        "Count",
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/plots/target_distribution.png",
        dpi=300,
    )

    plt.close()

    # ==========================================================
# Numerical Statistics
# ==========================================================

def numerical_statistics(
    train,
):

    print_header(
        "NUMERICAL STATISTICS",
    )

    numerical_columns = train.select_dtypes(
        include="number",
    )

    logger.info(
        "\n%s",
        numerical_columns.describe().T,
    )

    # ==========================================================
# Correlation With Target
# ==========================================================

def correlation_with_target(
    train,
):

    print_header(
        "CORRELATION WITH TARGET",
    )

    correlation = train.corr(
        numeric_only=True,
    )["addicted_label"].sort_values(
        ascending=False,
    )

    logger.info(
        "\n%s",
        correlation,
    )

    # ==========================================================
# Correlation Heatmap
# ==========================================================

def correlation_heatmap(
    train,
):

    logger.info(
        "Generating Correlation Heatmap..."
    )

    correlation = train.corr(
        numeric_only=True,
    )

    plt.figure(
        figsize=(12, 8),
    )

    sns.heatmap(

        correlation,

        annot=True,

        cmap="coolwarm",

        fmt=".2f",

    )

    plt.title(
        "Correlation Heatmap",
    )

    plt.tight_layout()

    plt.savefig(

        "outputs/plots/correlation_heatmap.png",

        dpi=300,

    )

    plt.close()

    logger.info(
        "Correlation Heatmap Saved"
    )

    # ==========================================================
# Histogram Analysis
# ==========================================================

def histogram_analysis(
    train,
):

    logger.info(
        "Generating Histograms..."
    )

    numerical_columns = train.select_dtypes(
        include="number",
    ).columns.drop(
        "addicted_label",
    )

    for column in numerical_columns:

        plt.figure(
            figsize=(7, 5),
        )

        train[column].hist(
            bins=30,
        )

        plt.title(
            f"{column} Distribution",
        )

        plt.xlabel(
            column,
        )

        plt.ylabel(
            "Frequency",
        )

        plt.tight_layout()

        plt.savefig(

            f"outputs/plots/hist_{column}.png",

            dpi=300,

        )

        plt.close()

    logger.info(
        "Histogram Analysis Completed"
    )

    # ==========================================================
# Boxplot Analysis
# ==========================================================

def boxplot_analysis(
    train,
):

    logger.info(
        "Generating Boxplots..."
    )

    numerical_columns = train.select_dtypes(
        include="number",
    ).columns.drop(
        "addicted_label",
    )

    for column in numerical_columns:

        plt.figure(
            figsize=(7, 5),
        )

        train.boxplot(
            column=column,
        )

        plt.title(
            f"{column} Boxplot",
        )

        plt.tight_layout()

        plt.savefig(

            f"outputs/plots/boxplot_{column}.png",

            dpi=300,

        )

        plt.close()

    logger.info(
        "Boxplot Analysis Completed"
    )

    # ==========================================================
# Target vs Numerical
# ==========================================================

def target_vs_numerical(
    train,
):

    logger.info(
        "Generating Target vs Numerical Plots..."
    )

    numerical_columns = train.select_dtypes(
        include="number",
    ).columns.drop(
        [
            "id",
            "addicted_label",
        ],
        errors="ignore",
    )

    for column in numerical_columns:

        plt.figure(
            figsize=(7, 5),
        )

        train.boxplot(
            column=column,
            by="addicted_label",
        )

        plt.title(
            f"{column} vs Target"
        )

        plt.suptitle("")

        plt.tight_layout()

        plt.savefig(
            f"outputs/plots/target_vs_{column}.png",
            dpi=300,
        )

        plt.close()

    logger.info(
        "Target vs Numerical Completed"
    )

    # ==========================================================
# Target vs Categorical
# ==========================================================

def target_vs_categorical(
    train,
):

    logger.info(
        "Generating Target vs Categorical..."
    )

    categorical_columns = train.select_dtypes(
        include="object",
    ).columns

    for column in categorical_columns:

        plt.figure(
            figsize=(8, 5),
        )

        pd.crosstab(
            train[column],
            train["addicted_label"],
        ).plot(
            kind="bar",
        )

        plt.title(
            f"{column} vs Target"
        )

        plt.xlabel(column)

        plt.ylabel("Count")

        plt.tight_layout()

        plt.savefig(
            f"outputs/plots/{column}_target.png",
            dpi=300,
        )

        plt.close("all")

    logger.info(
        "Target vs Categorical Completed"
    )

    # ==========================================================
# Outlier Analysis
# ==========================================================

def outlier_analysis(
    train,
):

    print_header(
        "OUTLIER ANALYSIS",
    )

    numerical_columns = train.select_dtypes(
        include="number",
    ).columns.drop(
        [
            "id",
            "addicted_label",
        ],
        errors="ignore",
    )

    for column in numerical_columns:

        q1 = train[column].quantile(0.25)

        q3 = train[column].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr

        upper = q3 + 1.5 * iqr

        outliers = train[
            (train[column] < lower)
            |
            (train[column] > upper)
        ]

        logger.info(
            f"{column:30}: {len(outliers)}"
        )

        # ==========================================================
# Skewness Analysis
# ==========================================================

def skewness_analysis(
    train,
):

    print_header(
        "SKEWNESS ANALYSIS",
    )

    numerical_columns = train.select_dtypes(
        include="number",
    ).columns.drop(
        [
            "id",
            "addicted_label",
        ],
        errors="ignore",
    )

    logger.info(
        "\n%s",
        train[
            numerical_columns
        ].skew().sort_values(
            ascending=False,
        ),
    )

    # ==========================================================
# Generate EDA Report
# ==========================================================

def generate_eda_report():

    report = ""

    report += "=" * 70 + "\n"
    report += "EDA COMPLETED SUCCESSFULLY\n"
    report += "=" * 70 + "\n"

    report += "\nGenerated Sections\n"

    report += "- Dataset Overview\n"
    report += "- Missing Value Analysis\n"
    report += "- Duplicate Analysis\n"
    report += "- Target Analysis\n"
    report += "- Numerical Statistics\n"
    report += "- Correlation Analysis\n"
    report += "- Histogram Analysis\n"
    report += "- Boxplot Analysis\n"
    report += "- Target vs Numerical\n"
    report += "- Target vs Categorical\n"
    report += "- Outlier Analysis\n"
    report += "- Skewness Analysis\n"

    report_path = os.path.join(
        REPORT_DIR,
        "eda_report.txt",
    )

    save_text(
        report,
        report_path,
    )

    logger.info(
        f"EDA Report Saved : {report_path}"
    )

# ==========================================================
# Run Complete EDA
# ==========================================================

def run_complete_eda(
    train,
    test,
    submission,
):

    dataset_overview(
        train,
        test,
        submission,
    )

    missing_value_analysis(
        train,
        test,
    )

    duplicate_analysis(
        train,
        test,
    )

    target_analysis(
        train,
    )

    numerical_statistics(
        train,
    )

    correlation_with_target(
        train,
    )

    correlation_heatmap(
        train,
    )

    histogram_analysis(
        train,
    )

    boxplot_analysis(
        train,
    )

    target_vs_numerical(
        train,
    )

    target_vs_categorical(
        train,
    )

    outlier_analysis(
        train,
    )

    skewness_analysis(
        train,
    )

    generate_eda_report()