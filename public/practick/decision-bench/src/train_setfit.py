# src/train_setfit.py
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from setfit import SetFitModel, Trainer, TrainingArguments
from datasets import Dataset

def train_setfit(model_name: str, train_df: pd.DataFrame, val_df: pd.DataFrame,
                 out_dir: str, seed: int = 42):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model = SetFitModel.from_pretrained(model_name)
    ds_tr = Dataset.from_pandas(train_df[["state", "label"]].rename(columns={"state": "text"}))
    ds_va = Dataset.from_pandas(val_df[["state", "label"]].rename(columns={"state": "text"}))
    args = TrainingArguments(output_dir=out_dir, num_epochs=1, batch_size=32, seed=seed)
    trainer = Trainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_va)
    trainer.train()
    model.save_pretrained(out_dir)
    json.dump({"model_name": model_name}, open(f"{out_dir}/meta.json", "w"))
    return out_dir