"""Download the pretrained BEATs checkpoint."""

import os

from data.download_data import download_and_extract

BEATS_URL = "https://seafile.cloud.uni-hannover.de/f/aa2e6f0e57094a1ea338/?dl=1"
BEATS_NAME = "BEATs_iter3.pt"
PRETRAINED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pretrained_models")


def download_beats(pretrained_dir=PRETRAINED_DIR):
    """Download the BEATs checkpoint unless it already exists.

    Args:
        pretrained_dir (str): Directory for the checkpoint.

    Returns:
        str: Path of ``BEATs_iter3.pt``.
    """
    path_beats = os.path.join(pretrained_dir, BEATS_NAME)
    if not os.path.exists(path_beats):
        download_and_extract(BEATS_URL, pretrained_dir)
    return path_beats


if __name__ == "__main__":
    print(download_beats())
