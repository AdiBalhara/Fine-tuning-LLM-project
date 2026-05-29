"""
Retriever — ChromaDB-backed semantic search with optional category filtering.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

from src.rag.embedder import Embedder
from src.rag.ingestor import DocChunk

_CHROMA_PATH = os.getenv("CHROMA_PATH", "./data/chroma_db")
_COLLECTION   = "support_docs"


@dataclass
class RetrievedDoc:
    page_content: str
    metadata: dict = field(default_factory=dict)


class Retriever:
    def __init__(self, embedder: Optional[Embedder] = None):
        self.embedder = embedder or Embedder()
        self._client = None
        self._collection = None
        self.connected = False

    async def connect(self):
        """Open (or create) the ChromaDB collection."""
        import chromadb

        self._client = chromadb.PersistentClient(path=_CHROMA_PATH)
        self._collection = self._client.get_or_create_collection(
            name=_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self.connected = True
        print(f"✅  ChromaDB connected — {self.total_chunks} chunks indexed.")

    async def close(self):
        self.connected = False

    @property
    def total_chunks(self) -> int:
        if self._collection is None:
            return 0
        return self._collection.count()

    def add_chunks(self, chunks: list[DocChunk]) -> int:
        """Embed and upsert chunks into ChromaDB. Returns count added."""
        if not chunks:
            return 0

        texts     = [c.text for c in chunks]
        ids       = [c.id  for c in chunks]
        metadatas = [c.metadata for c in chunks]

        # Batch embed
        embeddings = self.embedder.embed(texts).tolist()

        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    async def retrieve(
        self,
        query: str,
        category: Optional[str] = None,
        top_k: int = 4,
    ) -> list[RetrievedDoc]:
        """Semantic search. Optionally filter by category metadata."""
        if self._collection is None:
            return []

        query_embedding = self.embedder.embed_query(query).tolist()

        where = {"category": category} if category else None

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, max(1, self.total_chunks)),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        docs = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            meta["score"] = round(1 - dist, 4)   # cosine → similarity
            docs.append(RetrievedDoc(page_content=doc, metadata=meta))

        return docs
