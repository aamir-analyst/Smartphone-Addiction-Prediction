import os

import pandas as pd

from config.config import (
    REPORT_DIR,
    FEATURE_IMPORTANCE_FILE,
)

from src.logger import logger

from src.utils import (
    create_directory,
    save_dataframe,
    print_header,
)

from src.visualization import (
    plot_horizontal_bar_chart,
)


# ==========================================================
# Create Directory
# ==========================================================

create_directory(
    REPORT_DIR,
)


# ==========================================================
# Feature Importance
# ==========================================================

def plot_feature_importance(
    model,
    feature_names,
):

    print_header(
        "FEATURE IMPORTANCE",
    )

    try:

        # ==================================================
        # Check Feature Importance Support
        # ==================================================

        if not hasattr(
            model,
            "feature_importances_",
        ):

            logger.warning(
                "Selected model does not support feature importance."
            )

            return None

        # ==================================================
        # Create DataFrame
        # ==================================================

        importance = pd.DataFrame(

            {

                "Feature": feature_names,

                "Importance": model.feature_importances_,

            }

        )

        importance = importance.sort_values(

            by="Importance",

            ascending=False,

        ).reset_index(

            drop=True,

        )

        logger.info(
            "\n%s",
            importance,
        )

        # ==================================================
        # Save CSV
        # ==================================================

        csv_path = os.path.join(

            REPORT_DIR,

            FEATURE_IMPORTANCE_FILE,

        )

        save_dataframe(

            importance,

            csv_path,

        )

        logger.info(
            f"Feature Importance CSV Saved : {csv_path}"
        )

        # ==================================================
        # Plot
        # ==================================================

        plot_horizontal_bar_chart(

            x=importance["Importance"],

            y=importance["Feature"],

            title="Feature Importance",

            xlabel="Importance",

            ylabel="Features",

            filename="feature_importance.png",

        )

        logger.info(
            "Feature Importance Plot Saved"
        )

        logger.info(
            "Feature Importance Completed Successfully"
        )

        return importance

    except Exception as e:

        logger.exception(
            f"Feature Importance Failed : {e}"
        )

        raise