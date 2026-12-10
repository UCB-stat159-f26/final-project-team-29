"""Download Berkeley PD traffic collisions (all years, 2011 to current) from the
BPD Transparency Hub ArcGIS feature service and save them as CSV.

Usage:
    python scripts/fetch_collisions.py data/raw/traffic_collisions.csv.gz

Source: https://bpd-transparency-initiative-berkeleypd.hub.arcgis.com/
"""
import json
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

URL = ("https://services7.arcgis.com/vIHhVXjE1ToSg0Fz/arcgis/rest/services/"
       "Collision_Data_(2011_to_Current)/FeatureServer/0/query")

FIELDS = {
    "DateTime": "DateTime", "Date": "Date", "Time": "Time", "Month": "Month",
    "Year": "Year", "Day_of_Week": "Day of Week", "Hour": "Hour",
    "Accident_Location": "Accident Location", "PCF_Description": "PCF Description",
    "PCF_Category": "PCF Category", "Involved_Objects": "Involved Objects",
    "Party_at_Fault": "Party at Fault",
    "Suspected_Serious_Injury": "Suspected Serious Injury",
    "Suspected_Minor_Injury": "Suspected Minor Injury",
    "Suspected_Possible_Injury": "Suspected Possible Injury",
    "Injury_Severity": "Injury Severity", "ObjectId": "ObjectId",
}
PAGE = 1000


def fetch_all():
    rows, offset = [], 0
    while True:
        q = urllib.parse.urlencode(dict(where="1=1", outFields=",".join(FIELDS),
                                        orderByFields="ObjectId", resultOffset=offset,
                                        resultRecordCount=PAGE, returnGeometry="true",
                                        outSR=102100, f="json"))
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
        for f in feats:
            geom = f.get("geometry") or {}
            rows.append({**f["attributes"], "x": geom.get("x"), "y": geom.get("y")})
        offset += len(feats)
        if not feats or not d.get("exceededTransferLimit"):
            return pd.DataFrame(rows, columns=list(FIELDS) + ["x", "y"])


def to_hub_layout(df):
    """Format the service records like the hub CSV download."""
    df = df.copy()
    utc = pd.to_datetime(df["DateTime"], unit="ms", utc=True)
    df["DateTime"] = utc.dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
    return df.rename(columns=FIELDS).sort_values("ObjectId").reset_index(drop=True)


def main(out):
    df = to_hub_layout(fetch_all())
    df.to_csv(out, index=False)
    print(f"saved {len(df):,} rows to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/traffic_collisions.csv.gz")