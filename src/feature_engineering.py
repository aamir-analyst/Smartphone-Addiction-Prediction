import numpy as np


def create_features(X):

    # Original dataframe ko modify na karne ke liye
    X = X.copy()

    # ==========================================
    # Entertainment Hours
    # Social Media + Gaming
    # ==========================================

    X["entertainment_hours"] = (
        X["social_media_hours"] +
        X["gaming_hours"]
    )

    # ==========================================
    # Productive Hours
    # Sleep + Work/Study
    # ==========================================

    X["productive_hours"] = (
        X["sleep_hours"] +
        X["work_study_hours"]
    )

    # ==========================================
    # Weekend Screen Time Difference
    # ==========================================

    X["weekend_difference"] = (
        X["weekend_screen_time"] -
        X["daily_screen_time_hours"]
    )

    # ==========================================
    # Social Media Ratio
    # ==========================================

    X["social_ratio"] = (
        X["social_media_hours"] /
        (X["daily_screen_time_hours"] + 1)
    )

    # ==========================================
    # Gaming Ratio
    # ==========================================

    X["gaming_ratio"] = (
        X["gaming_hours"] /
        (X["daily_screen_time_hours"] + 1)
    )

    # ==========================================
    # Notification Ratio
    # ==========================================

    X["notification_ratio"] = (
        X["notifications_per_day"] /
        (X["app_opens_per_day"] + 1)
    )

    # ==========================================
    # Sleep Deficit
    # ==========================================

    X["sleep_deficit"] = (
        24 -
        X["sleep_hours"]
    )

    # ==========================================
    # Total Screen Time Ratio
    # ==========================================

    X["screen_time_ratio"] = (
        X["weekend_screen_time"] /
        (X["daily_screen_time_hours"] + 1)
    )

    return X