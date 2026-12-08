"""Qdrant Cloud: коллекция с dense-вектором и sparse(BM25)-вектором."""
from __future__ import annotations

import logging
import uuid

from app.errors import AppError
from app.rag.types import Candidate, InferenceDoc, SparseVec

log = logging.getLogger("app.qdrant")
DENSE, SPARSE = "dense", "bm25"


class QdrantStore:
    def __init__(self, url: str, api_key: str, collection: str, dim: int = 384, cloud_inference: bool = False):
        self.url, self.api_key, self.collection = url, api_key, collection
        self.dim, self.cloud_inference, self._client = dim, cloud_inference, None

    @property
    def client(self):
        if self._client is None:
            if not self.url:
                raise AppError("Не задан QDRANT_URL. Создайте бесплатный кластер Qdrant Cloud и заполните .env.")
            from qdrant_client import QdrantClient
            kwargs = {"url": self.url, "api_key": self.api_key or None, "timeout": 30}
            if self.cloud_inference:
                kwargs["cloud_inference"] = True
            self._client = QdrantClient(**kwargs)
        return self._client

    # --- helpers
    @staticmethod
    def _dense(v):
        from qdrant_client import models
        return models.Document(text=v.text, model=v.model) if isinstance(v, InferenceDoc) else v

    @staticmethod
    def _sparse(sv: SparseVec):
        from qdrant_client import models
        return models.SparseVector(indices=sv.indices, values=sv.values)

    @staticmethod
    def make_filter(category: str | None):
        if not category:
            return None
        from qdrant_client import models
        return models.Filter(must=[models.FieldCondition(key="category", match=models.MatchValue(value=category))])

    # --- schema
    def ensure_collection(self, recreate: bool = False) -> None:
        from qdrant_client import models
        c = self.client
        if c.collection_exists(self.collection) and recreate:
            c.delete_collection(self.collection)
        if not c.collection_exists(self.collection):
            c.create_collection(
                collection_name=self.collection,
                vectors_config={DENSE: models.VectorParams(size=self.dim, distance=models.Distance.COSINE)},
                sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
            log.info("создана коллекция %s (dense=%d, sparse=bm25)", self.collection, self.dim)
        for field in ("document_id", "category", "filename"):
            try:
                c.create_payload_index(self.collection, field_name=field,
                                       field_schema=models.PayloadSchemaType.KEYWORD)
            except Exception as exc:  # индекс уже есть
                log.debug("payload index %s: %s", field, exc)

    def count(self) -> int:
        try:
            return self.client.count(self.collection, exact=True).count
        except AppError:
            raise
        except Exception:
            return 0

    # --- write
    def upsert_chunks(self, chunks, dense_vectors, sparse_vectors) -> None:
        from qdrant_client import models
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, ch.chunk_id)),
                vector={DENSE: self._dense(dv), SPARSE: self._sparse(sv)},
                payload=ch.payload(),
            )
            for ch, dv, sv in zip(chunks, dense_vectors, sparse_vectors)
        ]
        self.client.upsert(self.collection, points=points, wait=True)

    def delete_document(self, document_id: str) -> None:
        from qdrant_client import models
        flt = models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))])
        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=flt), wait=True)

    # --- read
    def _to_candidates(self, points, dense: bool) -> list[Candidate]:
        out = []
        for p in points:
            payload = p.payload or {}
            out.append(Candidate(id=str(p.id), text=payload.get("text", ""), payload=payload,
                                 score=p.score, dense_score=p.score if dense else None))
        return out

    def search_dense(self, vector, limit: int, category: str | None = None) -> list[Candidate]:
        res = self.client.query_points(self.collection, query=self._dense(vector), using=DENSE, limit=limit,
                                       query_filter=self.make_filter(category), with_payload=True)
        return self._to_candidates(res.points, dense=True)

    def search_sparse(self, sparse: SparseVec, limit: int, category: str | None = None) -> list[Candidate]:
        res = self.client.query_points(self.collection, query=self._sparse(sparse), using=SPARSE, limit=limit,
                                       query_filter=self.make_filter(category), with_payload=True)
        return self._to_candidates(res.points, dense=False)
