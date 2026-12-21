"""Embed chunks locally and store them in embedded Qdrant."""

from fastembed import TextEmbedding
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.schema import TextNode
from llama_index.vector_stores.qdrant import QdrantVectorStore
from pydantic import PrivateAttr
from qdrant_client import QdrantClient

MODEL = "BAAI/bge-small-en-v1.5"
CACHE = ".models"
COLLECTION = "courses"


class LocalEmbedding(BaseEmbedding):
    """FastEmbed behind LlamaIndex's interface (its own add-on does not support Python 3.14)."""

    _model: TextEmbedding = PrivateAttr()

    def __init__(self):
        super().__init__(model_name=MODEL, embed_batch_size=64)
        self._model = TextEmbedding(MODEL, cache_dir=CACHE)

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.passage_embed(texts)]

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._get_text_embeddings([text])[0]

    def _get_query_embedding(self, query: str) -> list[float]:
        return next(iter(self._model.query_embed(query))).tolist()

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)


def build(nodes: list[TextNode], client: QdrantClient) -> VectorStoreIndex:
    """Replace the whole collection, so removed or re-chunked content cannot linger."""
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    context = StorageContext.from_defaults(vector_store=QdrantVectorStore(COLLECTION, client=client))
    return VectorStoreIndex(nodes, storage_context=context, embed_model=LocalEmbedding())
