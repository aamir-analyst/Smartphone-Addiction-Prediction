import os

import pandas as pd
import matplotlib.pyplot as plt


# ==========================================================
# Output Directories
# ==========================================================

PLOT_DIR = "outputs/plots"
REPORT_DIR = "outputs/reports"

os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================================
# Feature Importance
# ==========================================================

def plot_feature_importance(
    model,
    feature_names,
):

    print("=" * 70)
    print("FEATURE IMPORTANCE")
    print("=" * 70)

    # ------------------------------------------------------
    # Check Model Support
    # ------------------------------------------------------

    if not hasattr(model, "feature_importances_"):

        print("Current model does not support feature importance.")

        return

    # ------------------------------------------------------
    # Create DataFrame
    # ------------------------------------------------------

    importance = pd.DataFrame({

        "Feature": feature_names,

        "Importance": model.feature_importances_,

    })

    # ------------------------------------------------------
    # Sort Features
    # ------------------------------------------------------

    importance = importance.sort_values(

        by="Importance",

        ascending=False,

    ).reset_index(drop=True)

    # ------------------------------------------------------
    # Print Table
    # ------------------------------------------------------

    print(importance)

    # ------------------------------------------------------
    # Save CSV
    # ------------------------------------------------------

    importance.to_csv(

        f"{REPORT_DIR}/feature_importance.csv",

        index=False,

    )

    # ------------------------------------------------------
    # Plot Top 20 Features
    # ------------------------------------------------------

    top_features = importance.head(20)

    plt.figure(figsize=(10, 8))

    plt.barh(

        top_features["Feature"],

        top_features["Importance"],

    )

    plt.gca().invert_yaxis()

    plt.title("Top 20 Feature Importance")

    plt.xlabel("Importance")

    plt.ylabel("Feature")

    plt.tight_layout()

    plt.savefig(

        f"{PLOT_DIR}/feature_importance.png",

        dpi=300,

    )

    plt.show()

    # ------------------------------------------------------
    # Success Message
    # ------------------------------------------------------

    print()

    print("=" * 70)
    print("Feature Importance Saved Successfully")
    print("=" * 70)

    print(f"CSV  : {REPORT_DIR}/feature_importance.csv")
    print(f"Plot : {PLOT_DIR}/feature_importance.png")