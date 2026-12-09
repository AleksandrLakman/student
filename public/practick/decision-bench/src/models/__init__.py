# src/models/__init__.py
from src.models.base import DecisionModel
from src.models.nli import NLIZeroShot
from src.models.reranker import RerankerClassifier
from src.models.encoders import EncoderClassifier, EmbeddingKNNBaseline
from src.models.slm import SLMGuidedChoice

def build_model(kind: str, **kw) -> DecisionModel:
    return {
        "nli": NLIZeroShot,
        "rerank": RerankerClassifier,
        "encoder": EncoderClassifier,
        "emb_logreg": lambda **k: EmbeddingKNNBaseline(clf="logreg", **k),
        "emb_knn": lambda **k: EmbeddingKNNBaseline(clf="knn", **k),
        "slm": SLMGuidedChoice,
    }[kind](**kw)