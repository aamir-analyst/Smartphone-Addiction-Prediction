from src.utils import safe_divide


# ==========================================================
# Feature Engineering
# ==========================================================

def create_features(X):

    # ======================================================
    # Copy Data
    # ======================================================

    X = X.copy()

    # ======================================================
    # Base Variables
    # ======================================================

    TOTAL_HOURS = 24

    daily_screen = X["daily_screen_time_hours"]

    social = X["social_media_hours"]

    gaming = X["gaming_hours"]

    work = X["work_study_hours"]

    sleep = X["sleep_hours"]

    weekend = X["weekend_screen_time"]

    notifications = X["notifications_per_day"]

    app_opens = X["app_opens_per_day"]

    # ======================================================
    # Basic Features
    # ======================================================

    X["entertainment_hours"] = social + gaming

    X["productive_hours"] = sleep + work

    X["weekend_difference"] = weekend - daily_screen

    X["sleep_deficit"] = TOTAL_HOURS - sleep

    # ======================================================
    # Ratio Features
    # ======================================================

    X["social_ratio"] = safe_divide(
        social,
        daily_screen,
    )

    X["gaming_ratio"] = safe_divide(
        gaming,
        daily_screen,
    )

    X["productivity_ratio"] = safe_divide(
        work,
        daily_screen,
    )

    X["screen_time_ratio"] = safe_divide(
        weekend,
        daily_screen,
    )

    X["notification_ratio"] = safe_divide(
        notifications,
        app_opens,
    )

    X["sleep_efficiency"] = safe_divide(
        sleep,
        daily_screen,
    )

    X["entertainment_ratio"] = safe_divide(
        X["entertainment_hours"],
        daily_screen,
    )

    # ======================================================
    # Per Hour Features
    # ======================================================

    X["notifications_per_hour"] = safe_divide(
        notifications,
        daily_screen,
    )

    X["app_opens_per_hour"] = safe_divide(
        app_opens,
        daily_screen,
    )

    # ======================================================
    # Daily Percentage Features
    # ======================================================

    X["screen_usage_percent"] = safe_divide(
        daily_screen,
        TOTAL_HOURS,
    )

    X["sleep_ratio_24"] = safe_divide(
        sleep,
        TOTAL_HOURS,
    )

    X["work_ratio_24"] = safe_divide(
        work,
        TOTAL_HOURS,
    )

    X["entertainment_ratio_24"] = safe_divide(
        X["entertainment_hours"],
        TOTAL_HOURS,
    )

    # ======================================================
    # Behaviour Features
    # ======================================================

    X["digital_balance"] = safe_divide(
        X["productive_hours"],
        X["entertainment_hours"],
    )

    X["weekend_growth"] = safe_divide(
        weekend,
        daily_screen,
    )

    X["opens_per_notification"] = safe_divide(
        app_opens,
        notifications,
    )

    X["notification_density"] = safe_divide(
        notifications,
        TOTAL_HOURS,
    )

    return X