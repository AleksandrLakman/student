# src/train_encoder.py
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
from src.models.encoders import EncoderClassifier

class TextClsDataset(Dataset):
    def __init__(self, states, y_idx, tok, max_len=512):
        self.states, self.y, self.tok, self.max_len = states, y_idx, tok, max_len
    def __len__(self): return len(self.states)
    def __getitem__(self, i):
        enc = self.tok(self.states[i], truncation=True, max_length=self.max_len,
                       padding="max_length", return_tensors="pt")
        return {k: v.squeeze(0) for k, v in enc.items()}, torch.tensor(self.y[i])

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

@torch.no_grad()
def eval_f1(model: EncoderClassifier, loader, device):
    model.eval_mode(); preds, gold = [], []
    for batch, y in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model.forward_logits_from_batch(batch)
        preds.extend(logits.argmax(-1).cpu().tolist()); gold.extend(y.tolist())
    return f1_score(gold, preds, average="macro", zero_division=0)

def train(model_name: str, train_df: pd.DataFrame, val_df: pd.DataFrame,
          labels: list[str], out_dir: str, seed: int = 42,
          epochs: int = 6, bs: int = 16, lr: float = 2e-5, patience: int = 2):
    set_seed(seed); Path(out_dir).mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = EncoderClassifier(model_name, labels, device=device)
    # размораживаем бэкбон для full FT
    for p in model.backbone.parameters(): p.requires_grad = True

    tok = model.tok
    y_tr = [labels.index(v) for v in train_df["label"]]
    y_va = [labels.index(v) for v in val_df["label"]]
    dl_tr = DataLoader(TextClsDataset(train_df["state"].tolist(), y_tr, tok),
                       batch_size=bs, shuffle=True)
    dl_va = DataLoader(TextClsDataset(val_df["state"].tolist(), y_va, tok),
                       batch_size=bs, shuffle=False)

    opt = torch.optim.AdamW(list(model.backbone.parameters()) + list(model.head.parameters()),
                            lr=lr, weight_decay=0.01)
    total = len(dl_tr) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    loss_fn = nn.CrossEntropyLoss()

    best_f1, best_state, bad = -1.0, None, 0
    history = []
    for ep in range(1, epochs + 1):
        model.train_mode(); run = 0.0
        for batch, y in dl_tr:
            batch = {k: v.to(device) for k, v in batch.items()}
            y = y.to(device)
            logits = model.forward_logits_from_batch(batch)
            loss = loss_fn(logits, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            run += loss.item()
        val_f1 = eval_f1(model, dl_va, device)
        history.append({"epoch": ep, "train_loss": run / len(dl_tr), "val_f1_macro": val_f1})
        print(f"ep {ep}: loss={run/len(dl_tr):.4f} val_f1={val_f1:.4f}")
        if val_f1 > best_f1 + 1e-4:
            best_f1, bad = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    # сохраняем лучший чекпойнт
    torch.save({"state_dict": best_state, "labels": labels, "model_name": model_name},
               f"{out_dir}/best.pt")
    json.dump({"history": history, "best_val_f1": best_f1},
              open(f"{out_dir}/train_log.json", "w"), indent=2)
    return best_f1