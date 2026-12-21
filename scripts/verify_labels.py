"""Cross-check the public binary and three-class files. Requires network or a local ZIP."""
import argparse
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from prepare_data import CSV, validate

URL = "https://www.kaggle.com/api/v1/datasets/download/alexteboul/diabetes-health-indicators-dataset"
BINARY = "diabetes_binary_health_indicators_BRFSS2015.csv"
THREE = "diabetes_012_health_indicators_BRFSS2015.csv"


def crosscheck(raw, binary, three):
    # Check exact row order BEFORE comparing outcomes. Never join on repeated feature sets.
    actual = raw.drop(columns="ID")
    features = actual.drop(columns="Diabetes_binary")
    pd.testing.assert_frame_equal(actual, binary[actual.columns], check_dtype=False, check_exact=True)
    pd.testing.assert_frame_equal(features, three[features.columns], check_dtype=False, check_exact=True)
    y = actual.Diabetes_binary
    z = three.Diabetes_012
    if not z.isin([0, 1, 2]).all() or not y.eq(z.eq(2).astype(int)).all():
        raise ValueError("三分類與二分類標籤的對應已變更，請重新檢查來源及研究定義。")
    counts = pd.crosstab(z.astype(int), y)
    if counts.values.tolist() != [[213703, 0], [4631, 0], [0, 35346]]:
        raise ValueError("標籤交叉表與已驗證版本不一致。")
    return counts


def read_public_file(archive, name):
    if archive.getinfo(name).file_size > 50_000_000:
        raise ValueError("來源檔案超出預期大小")
    with archive.open(name) as f:
        return pd.read_csv(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, help="Local Teboul dataset archive")
    args = parser.parse_args()
    validate(CSV.read_bytes())
    source = args.zip
    if source is None:
        with urlopen(URL, timeout=60) as response:
            source = io.BytesIO(response.read(35_000_000))
    if not zipfile.is_zipfile(source):
        raise ValueError("未取得有效 ZIP，請用 --zip 指定原作者公開資料壓縮檔。")
    with zipfile.ZipFile(source) as z:
        print(crosscheck(pd.read_csv(CSV), read_public_file(z, BINARY), read_public_file(z, THREE)))
    print("PASS: 253680 rows, 21 predictors; binary positive iff Diabetes_012 == 2")

