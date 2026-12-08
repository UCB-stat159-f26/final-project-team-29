"""Download Berkeley PD Calls for Service (2022-01-01 to 2025-12-31, Pacific time)
from the BPD Transparency Hub ArcGIS feature service and save as gzipped CSV.

Usage:
    python scripts/fetch_calls.py data/raw/calls_for_service_2022_2025.csv.gz

Source: https://bpd-transparency-initiative-berkeleypd.hub.arcgis.com/
Feature service: callsforservice_csv (item 3be134af40954e19a3d308779a65f175)
Note: the hub's separate "Calls for Service (2016 to 2021)" CSV does NOT cover 2022+.
"""
import json
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

URL = ("https://services7.arcgis.com/vIHhVXjE1ToSg0Fz/arcgis/rest/services/"
       "callsforservice_csv/FeatureServer/0/query")
# ArcGIS stores timestamps in UTC; pad the window by a day on each side and
# trim to Pacific-time dates afterwards.
WHERE = ("CreateDatetime >= TIMESTAMP '2021-12-31 00:00:00' "
         "AND CreateDatetime < TIMESTAMP '2026-01-02 00:00:00'")
FIELDS = ["Incident_Number", "CreateDatetime", "Call_Type", "Source", "Progress",
          "Priority", "Dispositions", "Block_Address", "City", "ZIP_Code"]
PAGE = 2000


def fetch_all():
    rows, offset = [], 0
    while True:
        q = urllib.parse.urlencode(dict(where=WHERE, outFields=",".join(FIELDS),
                                        orderByFields="ObjectId", resultOffset=offset,
                                        resultRecordCount=PAGE, f="json"))
        for attempt in range(5):
            try:
                d = json.load(urllib.request.urlopen(f"{URL}?{q}", timeout=120))
                break
            except Exception:
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"failed at offset {offset}")
        if "error" in d:
            raise RuntimeError(d["error"])
        feats = d["features"]
        rows += [f["attributes"] for f in feats]
        offset += len(feats)
        if not feats or not d.get("exceededTransferLimit"):
            return pd.DataFrame(rows, columns=FIELDS)


def main(out):
    df = fetch_all()
    ts = pd.to_datetime(df.CreateDatetime, unit="ms", utc=True).dt.tz_convert("America/Los_Angeles")
    df["CreateDatetime"] = ts.dt.strftime("%Y-%m-%d %H:%M:%S")  # local Pacific time
    keep = (ts >= "2022-01-01") & (ts < "2026-01-01")
    df = df[keep].sort_values("CreateDatetime").reset_index(drop=True)
    df.to_csv(out, index=False, compression="gzip")
    print(f"saved {len(df):,} rows to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/calls_for_service_2022_2025.csv.gz")
