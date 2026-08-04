import logging
import os


# ==========================================================
# Create Logs Folder
# ==========================================================

LOG_DIR = "logs"

os.makedirs(LOG_DIR, exist_ok=True)


# ==========================================================
# Logger Configuration
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            f"{LOG_DIR}/project.log"
        ),
        logging.StreamHandler()
    ]
)


logger = logging.getLogger(__name__)