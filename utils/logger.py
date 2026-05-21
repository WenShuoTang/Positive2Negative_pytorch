import os
import logging



def build_logger(log_dir):
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger("P2N")

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    )

    file_handler = logging.FileHandler(
        os.path.join(log_dir, "train.log")
    )

    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)

    return logger