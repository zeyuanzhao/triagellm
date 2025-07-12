from chromadb.utils.embedding_functions import EmbeddingFunction
from sentence_transformers import SentenceTransformer


class SentenceTransformerEF(EmbeddingFunction):
    def __init__(self, embedding_model="abhinand/MedEmbed-small-v0.1"):
        self.model = SentenceTransformer(embedding_model)

    def __call__(self, texts):
        return self.model.encode(
            texts, convert_to_numpy=True, batch_size=64  # type: ignore
        )
