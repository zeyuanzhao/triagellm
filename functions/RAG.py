from build_embeddings import EMBEDDING_MODEL


from chromadb.utils.embedding_functions import EmbeddingFunction
from sentence_transformers import SentenceTransformer


class SentenceTransformerEF(EmbeddingFunction):
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def __call__(self, texts):
        return self.model.encode(
            texts, convert_to_numpy=True, batch_size=64  # type: ignore
        )