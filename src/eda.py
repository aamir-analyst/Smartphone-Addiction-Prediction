import matplotlib.pyplot as plt


def dataset_info(df, name):
    print(f"\n{'=' * 50}")
    print(f"{name}")
    print(f"{'=' * 50}")

    print("\nShape:")
    print(df.shape)

    print("\nInfo:")
    print(df.info())

    print("\nDescribe:")
    print(df.describe())


def missing_values(df, name):
    print(f"\n{name} Missing Values")
    print(df.isnull().sum())

    print("\nMissing Percentage")
    print((df.isnull().mean() * 100).round(2))


def duplicate_values(df, name):
    print(f"\n{name} Duplicate Rows:")
    print(df.duplicated().sum())


def target_distribution(train):
    print("\nTarget Distribution")
    print(train["addicted_label"].value_counts())

    print("\nTarget Percentage")
    print(train["addicted_label"].value_counts(normalize=True) * 100)

    train["addicted_label"].value_counts().plot(kind="bar")

    plt.title("Target Distribution")
    plt.xlabel("Addicted Label")
    plt.ylabel("Count")

    plt.show()


def histogram(df):

    numerical_columns = df.select_dtypes(include="number").columns

    df[numerical_columns].hist(
        figsize=(15, 10),
        bins=30
    )

    plt.tight_layout()

    plt.show()


def boxplot(df):

    numerical_columns = df.select_dtypes(include="number").columns

    df[numerical_columns].plot(
        kind="box",
        subplots=True,
        layout=(4, 3),
        figsize=(15, 12)
    )

    plt.tight_layout()

    plt.show()