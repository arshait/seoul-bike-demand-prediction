"""Send an example request to a running bike demand service.

Usage:
    python test_client.py [http://127.0.0.1:9696]
"""

from __future__ import annotations

import json
import sys
import urllib.request

EXAMPLE = {
    "date": "2018-06-13",
    "hour": 18,
    "is_holiday": False,
    "functioning_day": True,
    "temperature_c": 26.0,
    "humidity_pct": 50,
    "wind_speed_ms": 2.0,
    "visibility_10m": 2000,
    "dew_point_c": 14.8,
    "solar_radiation_mj_m2": 1.2,
    "rainfall_mm": 0.0,
    "snowfall_cm": 0.0,
}


def main() -> None:
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:9696").rstrip("/")
    with urllib.request.urlopen(f"{base}/health", timeout=30) as response:
        print("GET /health ->", json.load(response))
    request = urllib.request.Request(
        f"{base}/predict",
        data=json.dumps(EXAMPLE).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        print("POST /predict ->", json.load(response))


if __name__ == "__main__":
    main()
