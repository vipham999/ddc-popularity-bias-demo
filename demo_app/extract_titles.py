"""(Tuỳ chọn) Tạo demo_app/item_titles.csv để app hiện tên sách thay cho mã ASIN.

Cần file Amazon_Books.item (nằm trong zip Amazon_Books mà data_manifest.json ghi nguồn).
    python demo_app/extract_titles.py /đường/dẫn/Amazon_Books.item
"""
import csv
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "item_titles.csv"

item_file = Path(sys.argv[1])
wanted = set(json.loads((ROOT / "artifacts/amazon-book/id_map.json").read_text(encoding="utf-8"))["item_id"][1:])
header = item_file.open(encoding="utf-8").readline().rstrip("\n").split("\t")
id_col = next(c for c in header if c.split(":")[0] == "item_id")
title_col = next(c for c in header if c.split(":")[0].lower() == "title")

found = []
for chunk in pd.read_csv(item_file, sep="\t", usecols=[id_col, title_col], dtype=str, chunksize=200_000,
                         quoting=csv.QUOTE_NONE, on_bad_lines="skip"):
    chunk = chunk[chunk[id_col].isin(wanted)].dropna()
    found.append(chunk.rename(columns={id_col: "item_id", title_col: "title"}))
df = pd.concat(found).drop_duplicates("item_id")
df.to_csv(OUT, index=False)
print(f"Đã ghi {len(df):,}/{len(wanted):,} tên sách vào {OUT}")
