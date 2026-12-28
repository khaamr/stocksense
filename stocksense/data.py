from pathlib import Path
import hashlib
import json
import urllib.request

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

keys = ["city_id", "store_id", "product_id"]
dataset = "Dingdong-Inc/FreshRetailNet-LT"
source = f"https://huggingface.co/api/datasets/{dataset}/parquet/default"
columns = keys + ["third_category_id", "dt", "sale_amount", "hours_sale",
                  "stock_hour6_22_cnt", "hours_stock_status",
                  "discount", "activity_flag", "holiday_flag", "avg_temperature"]


def download(directory):
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for split in ("train", "eval"):
        path = directory / f"{split}.parquet"
        url = f"{source}/{split}/0.parquet"
        if not path.exists():
            temporary = path.with_suffix(".partial")
            urllib.request.urlretrieve(url, temporary)
            temporary.replace(path)
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        metadata[split] = {"url": url, "sha256": checksum,
                           "rows": pq.ParquetFile(path).metadata.num_rows}
    return metadata


def sample(directory, config):
    evaluation = pd.read_parquet(directory / "eval.parquet", columns=columns)
    eligible = evaluation[keys].drop_duplicates().sort_values(keys)
    selected = eligible.sample(n=min(config["sample_series"], len(eligible)),
                               random_state=config["seed"]).sort_values(keys)
    evaluation = evaluation.merge(selected, on=keys)
    parquet = pq.ParquetFile(directory / "train.parquet")
    index = parquet.read(columns=keys + ["dt"]).to_pandas()
    chosen = index.merge(selected.assign(selected=True), on=keys, how="left", sort=False)
    keep = chosen["selected"].notna().to_numpy() & (index.dt >= config["history_start"]).to_numpy()
    parts, offset = [], 0
    for i in range(parquet.num_row_groups):
        length = parquet.metadata.row_group(i).num_rows
        mask = keep[offset:offset + length]
        if mask.any():
            parts.append(parquet.read_row_group(i, columns=columns).to_pandas().loc[mask])
        offset += length
    train = pd.concat(parts, ignore_index=True)
    data = pd.concat([train.assign(split="train"), evaluation.assign(split="eval")],
                     ignore_index=True).sort_values(keys + ["dt"])
    validate(data)
    return data


def validate(data):
    required = columns + ["split"]
    if data[required].isna().any().any():
        raise ValueError("null values in required columns")
    if data.duplicated(keys + ["dt"]).any():
        raise ValueError("duplicate store-product-date")
    if (data.sale_amount < 0).any() or not data.stock_hour6_22_cnt.between(0, 16).all():
        raise ValueError("invalid sales or stockout counts")
    for sales, stock, count in zip(data.hours_sale, data.hours_stock_status,
                                   data.stock_hour6_22_cnt):
        if len(sales) != 24 or len(stock) != 24 or not np.isin(stock, [0, 1]).all():
            raise ValueError("invalid hourly vectors")
        if np.any(np.asarray(sales) < 0) or sum(stock[6:22]) != count:
            raise ValueError("invalid hourly sales or inconsistent stockout count")
    if data.loc[data.split == "train", "dt"].max() >= data.loc[data.split == "eval", "dt"].min():
        raise ValueError("official splits overlap")
