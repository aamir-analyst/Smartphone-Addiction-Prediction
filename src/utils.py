import os
import time
from functools import wraps

import pandas as pd

from src.logger import logger


# ==========================================================
# Create Directory
# ==========================================================

def create_directory(path):

    if path:

        os.makedirs(
            path,
            exist_ok=True,
        )

    return path


# ==========================================================
# Create Multiple Directories
# ==========================================================

def create_directories(*paths):

    for path in paths:

        create_directory(path)


# ==========================================================
# Check File Exists
# ==========================================================

def file_exists(filepath):

    return os.path.exists(filepath)


# ==========================================================
# Save DataFrame
# ==========================================================

def save_dataframe(
    dataframe,
    filepath,
):

    create_directory(
        os.path.dirname(filepath)
    )

    dataframe.to_csv(
        filepath,
        index=False,
    )

    logger.info(
        f"DataFrame Saved : {filepath}"
    )


# ==========================================================
# Save Text Report
# ==========================================================

def save_text(
    text,
    filepath,
):

    create_directory(
        os.path.dirname(filepath)
    )

    with open(
        filepath,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(text)

    logger.info(
        f"Report Saved : {filepath}"
    )


# ==========================================================
# Header
# ==========================================================

def print_header(title):

    logger.info("=" * 70)

    logger.info(title.upper())

    logger.info("=" * 70)


# ==========================================================
# Footer
# ==========================================================

def print_footer():

    logger.info("=" * 70)


# ==========================================================
# Separator
# ==========================================================

def separator():

    logger.info("-" * 70)


# ==========================================================
# Execution Time
# ==========================================================

def execution_time(start_time):

    return round(
        time.time() - start_time,
        2,
    )


# ==========================================================
# Timer Decorator
# ==========================================================

def timer(func):

    @wraps(func)

    def wrapper(
        *args,
        **kwargs,
    ):

        start = time.time()

        result = func(
            *args,
            **kwargs,
        )

        elapsed = round(
            time.time() - start,
            2,
        )

        logger.info(
            f"{func.__name__} completed in {elapsed} sec"
        )

        return result

    return wrapper


# ==========================================================
# Safe Divide
# ==========================================================

def safe_divide(
    numerator,
    denominator,
):

    try:

        if denominator in (
            0,
            None,
        ):

            return 0

        return numerator / denominator

    except Exception:

        return 0


# ==========================================================
# Percentage
# ==========================================================

def percentage(
    value,
    total,
):

    return round(

        safe_divide(
            value * 100,
            total,
        ),

        2,

    )


# ==========================================================
# Timestamp
# ==========================================================

def get_timestamp():

    return time.strftime(
        "%Y-%m-%d %H:%M:%S"
    )


# ==========================================================
# Current Time
# ==========================================================

def current_time():

    return time.strftime(
        "%H:%M:%S"
    )


# ==========================================================
# DataFrame Info
# ==========================================================

def dataframe_info(
    dataframe,
    name="DataFrame",
):

    print_header(name)

    logger.info(
        f"Shape : {dataframe.shape}"
    )

    logger.info(
        f"Columns : {len(dataframe.columns)}"
    )

    logger.info(
        f"Missing Values : {dataframe.isnull().sum().sum()}"
    )

    logger.info(
        f"Duplicate Rows : {dataframe.duplicated().sum()}"
    )

    logger.info(
        f"Memory Usage : {memory_usage(dataframe)} MB"
    )

    print_footer()


# ==========================================================
# Memory Usage
# ==========================================================

def memory_usage(
    dataframe,
    unit="MB",
):

    memory = dataframe.memory_usage(
        deep=True,
    ).sum()

    if unit.upper() == "KB":

        return round(
            memory / 1024,
            2,
        )

    return round(
        memory / (1024 ** 2),
        2,
    )


# ==========================================================
# DataFrame Summary
# ==========================================================

def dataframe_summary(
    dataframe,
):

    return pd.DataFrame(

        {

            "Data Type": dataframe.dtypes,

            "Missing Values": dataframe.isnull().sum(),

            "Unique Values": dataframe.nunique(),

            "Memory (Bytes)": dataframe.memory_usage(
                deep=True,
            ),

        }

    )