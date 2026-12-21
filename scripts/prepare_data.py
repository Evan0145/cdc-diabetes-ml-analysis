"""Fetch public UCI 891 only when absent. Never replace an existing file."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "cdc_diabetes_891.csv"
URL = "https://archive.ics.uci.edu/static/public/891/data.csv"
EXPECTED = "9f71fda9d4ae5f4878c99b9233b6a16accfa9a17c194116a6b78100540934964"


def validate(payload):
    # Allow only encoding and newline differences, keeping row order unchanged.
    lf = payload.removeprefix(b"\xef\xbb\xbf").replace(b"\r\n", b"\n")
    for data in (payload, lf, lf.replace(b"\n", b"\r\n")):
        if hashlib.sha256(data).hexdigest() == EXPECTED:
            return data
    raise ValueError("CSV 與本研究版本不同，請核對 UCI 891 來源；未覆寫檔案。")


if __name__ == "__main__":
    if CSV.exists():
        validate(CSV.read_bytes())
    else:
        with urlopen(URL, timeout=90) as response:
            data = validate(response.read(20_000_000))
        CSV.parent.mkdir(exist_ok=True)
        with CSV.open("xb") as f:
            f.write(data)
    print("PASS UCI 891", CSV.name)

