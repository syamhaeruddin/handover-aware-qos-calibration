"""Show the columns, types, number of missing values and sample rows of a Berlin V2X file.

python scripts/inspect_berlin_v2x.py --path data/raw/berlin_v2x/cellular_dataframe.parquet
"""
import argparse

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--path", required=True)
a = ap.parse_args()

df = pd.read_parquet(a.path) if a.path.endswith(".parquet") else pd.read_csv(a.path, nrows=200000)
print(f"Rows:{len(df):,}  Columns:{df.shape[1]}\n")
info = pd.DataFrame({"dtype": df.dtypes.astype(str), "null_%": (df.isna().mean() * 100).round(1)})
pd.set_option("display.max_rows", 500)
print(info)
print("\nFirst 5 rows:\n", df.head().T)
for c in df.columns:
    if df[c].dtype == object or df[c].nunique() < 15:
        print(f"\n{c}: {df[c].value_counts().head(10).to_dict()}")
