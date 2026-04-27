from dataclasses import dataclass

from sentence_transformers import CrossEncoder, SentenceTransformer
from rag.config import Settings


@dataclass(slots=True)
class LlamaIndexComponents:
    embedding_model_name: str
    embedding_model: SentenceTransformer
    reranker_model_name: str
    reranker_model: CrossEncoder


def build_llamaindex_components(settings: Settings) -> LlamaIndexComponents:
    embedding_model = SentenceTransformer(settings.embedding_model_name)
    reranker_model = CrossEncoder(settings.reranker_model_name)

    return LlamaIndexComponents(
        embedding_model_name=settings.embedding_model_name,
        embedding_model=embedding_model,
        reranker_model_name=settings.reranker_model_name,
        reranker_model=reranker_model,
    )
