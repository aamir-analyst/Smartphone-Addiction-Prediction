import os
import matplotlib.pyplot as plt

# ==========================================================
# Create Output Folder
# ==========================================================


PLOT_DIR = "outputs/plots"
REPORT_DIR = "outputs/reports"

os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ==========================================================
# Dataset Overview
# ==========================================================

def dataset_overview(train, test, submission):

    print("=" * 70)
    print("DATASET OVERVIEW")
    print("=" * 70)

    print(f"\nTrain Shape      : {train.shape}")
    print(f"Test Shape       : {test.shape}")
    print(f"Submission Shape : {submission.shape}")

    print("\nColumns")
    print(train.columns.tolist())

    print("\nData Types")
    print(train.dtypes)


# ==========================================================
# Missing Value Analysis
# ==========================================================

def missing_value_analysis(train, test):

    print("=" * 70)
    print("MISSING VALUE ANALYSIS")
    print("=" * 70)

    train_missing = (
        train.isnull().sum() / len(train)
    ) * 100

    test_missing = (
        test.isnull().sum() / len(test)
    ) * 100

    print("\nTrain Missing Values (%)")
    print(train_missing.sort_values(ascending=False))

    print("\nTest Missing Values (%)")
    print(test_missing.sort_values(ascending=False))


# ==========================================================
# Duplicate Analysis
# ==========================================================

def duplicate_analysis(train, test):

    print("=" * 70)
    print("DUPLICATE ANALYSIS")
    print("=" * 70)

    print(f"\nTrain Duplicates : {train.duplicated().sum()}")
    print(f"Test Duplicates  : {test.duplicated().sum()}")


# ==========================================================
# Target Variable Analysis
# ==========================================================

def target_analysis(train):

    print("=" * 70)
    print("TARGET ANALYSIS")
    print("=" * 70)

    print("\nValue Counts")

    print(
        train["addicted_label"].value_counts()
    )

    print("\nPercentage")

    print(
        train["addicted_label"]
        .value_counts(normalize=True)
        * 100
    )

    plt.figure(figsize=(6,5))

    train["addicted_label"].value_counts().plot(
        kind="bar"
    )

    plt.title("Target Distribution")

    plt.xlabel("Addicted Label")

    plt.ylabel("Count")

    plt.tight_layout()

    plt.savefig(
        f"{PLOT_DIR}/target_distribution.png"
    )

    plt.show()
    plt.close()

# ==========================================================
# Numerical Statistics
# ==========================================================

def numerical_statistics(train):

    print("=" * 70)
    print("NUMERICAL STATISTICS")
    print("=" * 70)

    numerical_columns = train.select_dtypes(
        include="number"
    ).columns

    numerical_columns = numerical_columns.drop(
        "addicted_label"
    )

    print()

    print(
        train[numerical_columns]
        .describe()
        .T
    )


# ==========================================================
# Histogram Analysis
# ==========================================================

def histogram_analysis(train):

    numerical_columns = train.select_dtypes(
        include="number"
    ).columns

    numerical_columns = numerical_columns.drop(
        "addicted_label"
    )

    train[numerical_columns].hist(

        figsize=(18,12),

        bins=30,

    )

    plt.tight_layout()

    plt.savefig(
        f"{PLOT_DIR}/histograms.png"
    )

    plt.show()
    plt.close("all")

    # ==========================================================
# Boxplot Analysis
# ==========================================================

def boxplot_analysis(train):

    numerical_columns = train.select_dtypes(
        include="number"
    ).columns.drop("addicted_label")

    train[numerical_columns].plot(
        kind="box",
        subplots=True,
        layout=(4,3),
        figsize=(18,12)
    )

    plt.tight_layout()

    plt.savefig(
        f"{PLOT_DIR}/boxplots.png"
    )

    plt.show()
    plt.close()


    # ==========================================================
# Correlation Heatmap
# ==========================================================

def correlation_heatmap(train):

    corr = train.corr(numeric_only=True)

    plt.figure(figsize=(10,8))

    plt.imshow(
        corr,
        cmap="coolwarm",
        aspect="auto"
    )

    plt.xticks(
        range(len(corr.columns)),
        corr.columns,
        rotation=90
    )

    plt.yticks(
        range(len(corr.columns)),
        corr.columns
    )

    plt.colorbar()

    plt.title("Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(
        f"{PLOT_DIR}/correlation_heatmap.png"
    )

    plt.show()
    plt.close()


    # ==========================================================
# Correlation With Target
# ==========================================================

def correlation_with_target(train):

    print("="*70)
    print("CORRELATION WITH TARGET")
    print("="*70)

    corr = train.corr(
        numeric_only=True
    )["addicted_label"].sort_values(
        ascending=False
    )

    print(corr)



    # ==========================================================
# Categorical Analysis
# ==========================================================

def categorical_analysis(train):

    categorical_columns = train.select_dtypes(
        include="object"
    ).columns

    for column in categorical_columns:

        plt.figure(figsize=(6,4))

        train[column].value_counts().plot(
            kind="bar"
        )

        plt.title(column)

        plt.tight_layout()

        plt.savefig(
            f"{PLOT_DIR}/{column}.png"
        )

        plt.show()
        plt.close()


 # ==========================================================
# Target vs Numerical
# ==========================================================

def target_vs_numerical(train):

    numerical_columns = train.select_dtypes(
        include="number"
    ).columns.drop(
        ["id", "addicted_label"]
    )

    for column in numerical_columns:

        ax = train.boxplot(
            column=column,
            by="addicted_label",
            figsize=(7,5)
        )

        ax.set_title(f"{column} vs Target")

        plt.suptitle("")

        plt.xlabel("Addicted Label")

        plt.ylabel(column)

        plt.tight_layout()

        plt.savefig(
            f"{PLOT_DIR}/target_vs_{column}.png"
        )

        plt.show()

        plt.close()


# ==========================================================
# Target vs Categorical
# ==========================================================

def target_vs_categorical(train):

    categorical_columns = train.select_dtypes(
        include="object"
    ).columns

    for column in categorical_columns:

        table = train.groupby(
            [column,"addicted_label"]
        ).size().unstack(fill_value=0)

        table.plot(
            kind="bar",
            figsize=(7,5)
        )

        plt.title(
            f"{column} vs Target"
        )

        plt.tight_layout()

        plt.savefig(
            f"{PLOT_DIR}/target_vs_{column}.png"
        )

        plt.show()
        plt.close()

# ==========================================================
# Outlier Analysis (IQR Method)
# ==========================================================

def outlier_analysis(train):

    print("=" * 70)
    print("OUTLIER ANALYSIS")
    print("=" * 70)

    numerical_columns = train.select_dtypes(
        include="number"
    ).columns.drop(["id", "addicted_label"])

    for column in numerical_columns:

        q1 = train[column].quantile(0.25)
        q3 = train[column].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - (1.5 * iqr)
        upper = q3 + (1.5 * iqr)

        outliers = train[
            (train[column] < lower) |
            (train[column] > upper)
        ]

        print(f"{column:30} : {len(outliers)}")



       # ==========================================================
# Skewness Analysis
# ==========================================================

def skewness_analysis(train):

    print("=" * 70)
    print("SKEWNESS ANALYSIS")
    print("=" * 70)

    numerical_columns = train.select_dtypes(
        include="number"
    ).columns.drop(["id", "addicted_label"])

    skew = train[numerical_columns].skew()

    print(skew.sort_values(
        ascending=False
    ))



     # ==========================================================
# Missing Value Plot
# ==========================================================

def missing_value_plot(train):

    missing = (
        train.isnull().sum()
        / len(train)
    ) * 100

    plt.figure(figsize=(10,5))

    missing.sort_values(
        ascending=False
    ).plot(
        kind="bar"
    )

    plt.ylabel("Missing %")

    plt.title("Missing Values")

    plt.tight_layout()

    plt.savefig(
        f"{PLOT_DIR}/missing_values.png"
    )

    plt.show()
    plt.close()



    # ==========================================================
# Generate EDA Report
# ==========================================================

def generate_eda_report(
    train,
    test,
):

    report_path = (
        f"{REPORT_DIR}/eda_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write("=" * 70 + "\n")
        f.write("EDA REPORT\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"Train Shape : {train.shape}\n")
        f.write(f"Test Shape : {test.shape}\n\n")

        f.write("Missing Values (%)\n")

        f.write(
            str(
                (
                    train.isnull().sum()
                    / len(train)
                ) * 100
            )
        )

        f.write("\n\n")

        f.write("Duplicates\n")

        f.write(
            str(
                train.duplicated().sum()
            )
        )

    print()

    print(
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

    histogram_analysis(
        train,
    )

    boxplot_analysis(
        train,
    )

    correlation_heatmap(
        train,
    )

    correlation_with_target(
        train,
    )

    categorical_analysis(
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

    missing_value_plot(
        train,
    )

    generate_eda_report(
        train,
        test,
    )




