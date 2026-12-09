# src/models/slm.py
from __future__ import annotations
from typing import Sequence
import numpy as np
import torch
from src.models.base import DecisionModel

LABEL_TOKEN = {  # для меток за 1 токен; если метка многотокенная — берём первый токен префикса
    # заполняется в __init__ динамически по токенизатору
}

class SLMGuidedChoice(DecisionModel):
    """SLM с constrained decoding: генерируем ровно один токен из разрешённого набора
    (метки классов), берём logprobs по этим токенам, softmax -> распределение.

    Важно (для отчёта): маскирование при guided decoding искажает распределение,
    поэтому калибровку после softmax надо проверять отдельно (ECE до/после temperature).
    """
    def __init__(self, model_name: str, labels: list[str], device: str = "cuda",
                 system_prompt: str | None = None, use_vllm: bool = True):
        self.name = f"slm:{model_name}"
        self.labels = labels
        self.device = device
        self.system_prompt = system_prompt or (
            "Ты — классификатор. Ответь ровно одним словом из списка классов.")
        self.use_vllm = use_vllm
        if use_vllm:
            self._init_vllm(model_name)
        else:
            self._init_hf(model_name)

    # ---------- vLLM путь ----------
    def _init_vllm(self, model_name: str):
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        self._tok = AutoTokenizer.from_pretrained(model_name)
        self._llm = LLM(model=model_name, trust_remote_code=True)
        self._SamplingParams = SamplingParams
        # токены меток (первый токен с ведущим пробелом, как в чат-темплейте)
        self._label_tokens = {}
        for l in self.labels:
            toks = self._tok.encode(" " + l, add_special_tokens=False)
            self._label_tokens[l] = toks[0]
        self._allowed_ids = list(set(self._label_tokens.values()))

    def _build_prompt(self, state: str) -> str:
        opts = ", ".join(self.labels)
        return (f"{self.system_prompt}\nКлассы: {opts}\n\nТекст:\n{state}\n\nКласс:")

    def _predict_vllm(self, states: Sequence[str]) -> np.ndarray:
        from vllm import SamplingParams
        prompts = [self._build_prompt(s) for s in states]
        sp = SamplingParams(
            max_tokens=1, temperature=0.0, logprobs=len(self._allowed_ids) + 5,
        )
        outs = self._llm.generate(prompts, sp, use_tqdm=False)
        probs = np.zeros((len(states), len(self.labels)), dtype=np.float32)
        for i, o in enumerate(outs):
            lp = o.outputs[0].logprobs[0]  # dict token_id -> Logprob
            # собираем logprob по токенам меток
            row = np.full(len(self.labels), -1e9, dtype=np.float32)
            for j, l in enumerate(self.labels):
                tid = self._label_tokens[l]
                if tid in lp:
                    row[j] = lp[tid].logprob
            # softmax по разрешённым меткам
            m = row.max()
            e = np.exp(row - m); p = e / e.sum()
            probs[i] = p
        return probs

    # ---------- HF fallback (медленнее, без vLLM) ----------
    def _init_hf(self, model_name: str):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self._tok = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16).to(self.device).eval()
        self._label_tokens = {}
        for l in self.labels:
            toks = self._tok.encode(" " + l, add_special_tokens=False)
            self._label_tokens[l] = toks[0]

    @torch.no_grad()
    def _predict_hf(self, states: Sequence[str]) -> np.ndarray:
        probs = np.zeros((len(states), len(self.labels)), dtype=np.float32)
        for i, s in enumerate(states):
            prompt = self._build_prompt(s)
            enc = self._tok(prompt, return_tensors="pt").to(self.device)
            logits = self._model(**enc).logits[0, -1]  # логиты следующего токена
            row = np.array([logits[self._label_tokens[l]].item() for l in self.labels])
            m = row.max(); e = np.exp(row - m); probs[i] = e / e.sum()
        return probs

    def predict_proba(self, states: Sequence[str]) -> np.ndarray:
        return self._predict_vllm(states) if self.use_vllm else self._predict_hf(states)

    # добавь в src/models/slm.py
    class SLMLoRAChoice(DecisionModel):
        """Инференс SLM+LoRA: первый токен ответа ограничен токенами меток."""
        def __init__(self, adapter_dir: str, device: str = "cuda"):
            import json as _json
            from transformers import AutoTokenizer, AutoModelForCausalLM
            from peft import PeftModel
            meta = _json.load(open(f"{adapter_dir}/adapter_meta.json"))
            self.labels = meta["labels"]; self.system = meta["system"]
            self.name = f"slm-lora:{adapter_dir.split('/')[-2]}"
            self.device = device
            self.tok = AutoTokenizer.from_pretrained(adapter_dir)
            base = AutoModelForCausalLM.from_pretrained(meta["base_model"], torch_dtype=torch.float16).to(device)
            self.model = PeftModel.from_pretrained(base, adapter_dir).eval()
            self._label_tokens = {l: self.tok.encode(" " + l, add_special_tokens=False)[0] for l in self.labels}

    @torch.no_grad()
    def predict_proba(self, states):
        probs = np.zeros((len(states), len(self.labels)), dtype=np.float32)
        for i, s in enumerate(states):
            prompt = build_prompt(s, self.labels, self.system)
            enc = self.tok(prompt, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits[0, -1]
            row = np.array([logits[self._label_tokens[l]].item() for l in self.labels])
            m = row.max(); e = np.exp(row - m); probs[i] = e / e.sum()
        return probs