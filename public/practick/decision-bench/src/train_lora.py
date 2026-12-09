# src/train_lora.py
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd, torch
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
                          TrainingArguments, Trainer, DataCollatorForSeq2Seq)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def build_prompt(state: str, labels: list[str], system: str) -> str:
    opts = ", ".join(labels)
    return (f"{system}\nКлассы: {opts}\n\nТекст:\n{state}\n\nКласс:")

def train_lora_slm(model_name: str, train_df: pd.DataFrame, val_df: pd.DataFrame,
                   labels: list[str], out_dir: str, seed: int = 42,
                   epochs: int = 3, bs: int = 8, lr: float = 2e-4):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    system = "Ты — классификатор. Ответь ровно одним словом из списка классов."
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None: tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb,
                                                device_map="auto")
    base = prepare_model_for_kbit_training(base)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(base, lora)

    def tokenize(row):
        prompt = build_prompt(row["state"], labels, system)
        # ответ = метка + eos; учим только токены ответа
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        ans_ids = tok(" " + row["label"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        input_ids = prompt_ids + ans_ids
        labels_ids = [-100] * len(prompt_ids) + ans_ids
        return {"input_ids": input_ids, "labels": labels_ids}

    ds_tr = Dataset.from_pandas(train_df[["state", "label"]]).map(tokenize, remove_columns=["state", "label"])
    ds_va = Dataset.from_pandas(val_df[["state", "label"]]).map(tokenize, remove_columns=["state", "label"])

    collator = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)
    args = TrainingArguments(
        output_dir=out_dir, num_train_epochs=epochs, per_device_train_batch_size=bs,
        per_device_eval_batch_size=bs, learning_rate=lr, warmup_ratio=0.06,
        logging_steps=20, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False,
        bf16=torch.cuda.is_bf16_supported(), seed=seed, report_to="none",
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_va,
                      data_collator=collator)
    trainer.train()
    model.save_pretrained(f"{out_dir}/adapter"); tok.save_pretrained(f"{out_dir}/adapter")
    json.dump({"base_model": model_name, "labels": labels, "system": system},
              open(f"{out_dir}/adapter_meta.json", "w"), ensure_ascii=False, indent=2)