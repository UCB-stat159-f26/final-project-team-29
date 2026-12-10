"""Download the Berkeley Police Department use-of-force dataset."""

import argparse
from pathlib import Path

import pandas as pd
import requests


ITEM_ID = "589c81d7e33f49748525c9c9df751ab7"

SOURCE_URL = (
    "https://bpd-transparency-initiative-berkeleypd"
    ".hub.arcgis.com/datasets/" + ITEM_ID + "/explore"
)

DOWNLOAD_URL = (
    "https://www.arcgis.com/sharing/rest/content/items/"
    + ITEM_ID + "/data"
)

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = ROOT / "data" / "raw" / "use_of_force.csv"

REQUIRED_COLUMNS = {
    "OccurredDate",
    "Incident Number",
    "Use of Force Number",
    "Use of Force Level",
    "Use of Force Type",
    "NonBerkeley Address"
}


def fetch_force(output_path=OUTPUT_PATH, overwrite=False):
    """Download and validate the raw use-of-force dataset.

    Parameters
    ----------
    output_path : str or Path
        Destination of the downloaded CSV file.
    overwrite : bool
        Whether to replace an existing file.

    Returns
    -------
    pathlib.Path
        Path to the local CSV file.
    """
    output_path = Path(output_path)

    if output_path.exists() and not overwrite:
        print(f"Using existing dataset: {output_path}")
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = output_path.with_suffix(".tmp")

    print("Downloading Berkeley use-of-force data...")

    try:
        response = requests.get(
            DOWNLOAD_URL,
            timeout=180
        )
        response.raise_for_status()

        temp_path.write_bytes(response.content)

        data = pd.read_csv(temp_path)

        missing = REQUIRED_COLUMNS - set(data.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if data.empty:
            raise ValueError("Downloaded dataset is empty.")

        temp_path.replace(output_path)

        print(f"Downloaded {len(data):,} records.")
        print(f"Saved to: {output_path}")

    except Exception as error:
        raise RuntimeError(
            f"Download failed: {error}\n"
            f"Download the CSV manually from:\n{SOURCE_URL}"
        ) from error

    finally:
        temp_path.unlink(missing_ok=True)

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download Berkeley use-of-force data."
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the existing raw CSV file."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help="Destination CSV path."
    )

    args = parser.parse_args()

    fetch_force(
        output_path=args.output,
        overwrite=args.overwrite
    )