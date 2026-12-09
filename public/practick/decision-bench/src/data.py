# src/data.py
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

def load_dataset(cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(cfg["data"]["path"])
    text_col, label_col = cfg["data"]["text_col"], cfg["data"]["label_col"]
    json_cols = cfg["data"].get("json_cols") or []
    if json_cols:
        def _join(row):
            parts = [str(row[text_col])]
            for c in json_cols:
                v = row[c]
                parts.append(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
            return "\n".join(parts)
        df["state"] = df.apply(_join, axis=1)
    else:
        df["state"] = df[text_col].astype(str)
    df["label"] = df[label_col].astype(str)
    return df[["state", "label"]].dropna().reset_index(drop=True)

def make_splits(df: pd.DataFrame, cfg: dict):
    seed = cfg["seed"]
    strat = df["label"] if cfg["data"]["stratify"] else None
    tv, test = train_test_split(
        df, test_size=cfg["data"]["test_size"], stratify=strat, random_state=seed)
    strat_tv = tv["label"] if cfg["data"]["stratify"] else None
    val_ratio = cfg["data"]["val_size"] / (1 - cfg["data"]["test_size"])
    train, val = train_test_split(
        tv, test_size=val_ratio, stratify=strat_tv, random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)

def subsample_train(train: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """Для гипотезы 10/25/100% — стратифицированный сабсэмпл train."""
    if frac >= 1.0:
        return train
    return (train.groupby("label", group_keys=False)
                 .apply(lambda g: g.sample(frac=frac, random_state=seed))
                 .reset_index(drop=True))