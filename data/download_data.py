"""Download and extract the DCASE2024 Task 2 development dataset."""

import os
import zipfile

import requests
from tqdm import tqdm

DATA_ROOT = os.path.dirname(os.path.abspath(__file__))
DEVELOP_URL = "https://seafile.cloud.uni-hannover.de/f/451c8bf1f0074684a442/?dl=1"
DEVELOP_MACHINES = ["bearing", "fan", "gearbox", "slider", "ToyCar", "ToyTrain", "valve"]


def extract_zip(path_zip, path_output, remove=True):
    """Extract a ZIP archive.

    Args:
        path_zip (str): Path of the ZIP archive.
        path_output (str): Directory to extract into.
        remove (bool): Delete the archive after extraction.
    """
    with zipfile.ZipFile(path_zip, "r") as zip_ref:
        zip_ref.extractall(path_output)
    if remove:
        os.remove(path_zip)


def download_and_extract(url, path_output):
    """Download a ZIP archive and extract it.

    Args:
        url (str): URL of the ZIP archive.
        path_output (str): Directory to extract into; created if missing.

    Raises:
        requests.HTTPError: If the download fails.
        zipfile.BadZipFile: If the downloaded file is not a ZIP archive.
    """
    os.makedirs(path_output, exist_ok=True)
    path_zip = os.path.join(path_output, "_download.zip")

    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(path_zip, "wb") as file:
            for chunk in response.iter_content(chunk_size=1 << 20):
                file.write(chunk)

    extract_zip(path_zip, path_output)


def download_develop_data(data_root=DATA_ROOT, data_name="develop"):
    """Download the development dataset unless every machine folder exists.

    The downloaded archive holds one ZIP per machine, which are extracted too.

    Args:
        data_root (str): Directory that holds the dataset folder.
        data_name (str): Name of the dataset folder.

    Returns:
        str: Path of the dataset folder.
    """
    path_data = os.path.join(data_root, data_name)
    if all(os.path.isdir(os.path.join(path_data, m)) for m in DEVELOP_MACHINES):
        return path_data

    download_and_extract(DEVELOP_URL, path_data)
    machine_zips = sorted(f for f in os.listdir(path_data) if f.endswith(".zip"))
    for name in tqdm(machine_zips, desc=f"Unzipping {data_name} machine files"):
        extract_zip(os.path.join(path_data, name), path_data)

    return path_data


if __name__ == "__main__":
    print(download_develop_data())
