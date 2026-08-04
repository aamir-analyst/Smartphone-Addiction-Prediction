import numpy as np


# ==========================================================
# Feature Engineering
# ==========================================================

def create_features(X):

    # Original dataframe ko modify na kare
    X = X.copy()

    # ======================================================
    # Entertainment Hours
    # ======================================================

    X["entertainment_hours"] = (
        X["social_media_hours"] +
        X["gaming_hours"]
    )

    # ======================================================
    # Productive Hours
    # ======================================================

    X["productive_hours"] = (
        X["sleep_hours"] +
        X["work_study_hours"]
    )

    # ======================================================
    # Weekend Difference
    # ======================================================

    X["weekend_difference"] = (
        X["weekend_screen_time"] -
        X["daily_screen_time_hours"]
    )

    # ======================================================
    # Social Media Ratio
    # ======================================================

    X["social_ratio"] = (
        X["social_media_hours"] /
        (X["daily_screen_time_hours"] + 1)
    )

    # ======================================================
    # Gaming Ratio
    # ======================================================

    X["gaming_ratio"] = (
        X["gaming_hours"] /
        (X["daily_screen_time_hours"] + 1)
    )

    # ======================================================
    # Notification Ratio
    # ======================================================

    X["notification_ratio"] = (
        X["notifications_per_day"] /
        (X["app_opens_per_day"] + 1)
    )

    # ======================================================
    # Sleep Deficit
    # ======================================================

    X["sleep_deficit"] = (
        24 -
        X["sleep_hours"]
    )

    # ======================================================
    # Screen Time Ratio
    # ======================================================

    X["screen_time_ratio"] = (
        X["weekend_screen_time"] /
        (X["daily_screen_time_hours"] + 1)
    )

    # ======================================================
    # Productivity Ratio
    # ======================================================

    X["productivity_ratio"] = (
        X["work_study_hours"] /
        (X["daily_screen_time_hours"] + 1)
    )

    # ======================================================
    # Entertainment Ratio
    # ======================================================

    X["entertainment_ratio"] = (
        X["entertainment_hours"] /
        (X["daily_screen_time_hours"] + 1)
    )

    # ======================================================
    # Sleep Efficiency
    # ======================================================

    X["sleep_efficiency"] = (
        X["sleep_hours"] /
        (X["daily_screen_time_hours"] + 1)
    )

    # ======================================================
    # Notification Per Hour
    # ======================================================

    X["notifications_per_hour"] = (
        X["notifications_per_day"] /
        (X["daily_screen_time_hours"] + 1)
    )

    # ======================================================
    # App Opens Per Hour
    # ======================================================

    X["app_opens_per_hour"] = (
        X["app_opens_per_day"] /
        (X["daily_screen_time_hours"] + 1)
    )

    return X