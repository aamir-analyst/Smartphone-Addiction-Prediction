import os
import logging

from config.config import (
    LOG_DIR,
    LOG_FILE,
    LOG_LEVEL,
)


# ==========================================================
# Create Log Directory
# ==========================================================

os.makedirs(
    LOG_DIR,
    exist_ok=True,
)


# ==========================================================
# Logger
# ==========================================================

logger = logging.getLogger(
    "SmartphoneAddiction",
)

logger.handlers.clear()

logger.propagate = False

logger.setLevel(
    getattr(
        logging,
        LOG_LEVEL.upper(),
    )
)


# ==========================================================
# Formatter
# ==========================================================

formatter = logging.Formatter(

    "%(asctime)s | %(levelname)s | %(message)s"

)


# ==========================================================
# File Handler
# ==========================================================

file_handler = logging.FileHandler(

    os.path.join(
        LOG_DIR,
        LOG_FILE,
    ),

    mode="a",

    encoding="utf-8",

)

file_handler.setFormatter(
    formatter,
)

file_handler.setLevel(
    getattr(
        logging,
        LOG_LEVEL.upper(),
    )
)


# ==========================================================
# Console Handler
# ==========================================================

console_handler = logging.StreamHandler()

console_handler.setFormatter(
    formatter,
)

console_handler.setLevel(
    getattr(
        logging,
        LOG_LEVEL.upper(),
    )
)


# ==========================================================
# Add Handlers
# ==========================================================

logger.addHandler(
    file_handler,
)

logger.addHandler(
    console_handler,
)