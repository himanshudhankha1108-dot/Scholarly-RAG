import concurrent.futures
import hashlib
import queue
import re
import threading
import uuid
from collections import Counter
from typing import Dict, List, Optional
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from app.config import QDRANT_DB_DIR
from app.schemas.document import ChildChunk

COLLECTION_NAME = "academic_papers_stable"
MODEL_NAME = "all-MiniLM-L6-v2"


class QdrantWorkerThread(threading.Thread):
    """Dedicated single worker thread to execute all Qdrant SQLite operations safely."""
    def __init__(self, db_path: str):
        super().__init__(daemon=True)
        self.db_path = db_path
        self.task_queue = queue.Queue()
        self.client = None
        self.start()

    def run(self):
        # Initialized entirely within this single background thread!
        self.client = QdrantClient(path=self.db_path)
        while True:
            task = self.task_queue.get()
            if task is None:
                break
            func, args, kwargs, future = task
            try:
                result = func(self.client, *args, **kwargs)
                future.set_result(result)
            except Exception as e:
                future.set_exception(e)
            finally:
                self.task_queue.task_done()

    def submit(self, func, *args, **kwargs):
        future = concurrent.futures.Future()
        self.task_queue.put((func, args, kwargs, future))
        return future.result()


class HybridVectorStore:
    _worker: Optional[QdrantWorkerThread] = None
    _embed_model: Optional[SentenceTransformer] = None
    _lock = threading.Lock()

    def __init__(self):
        with HybridVectorStore._lock:
            if HybridVectorStore._worker is None:
                HybridVectorStore._worker = QdrantWorkerThread(str(QDRANT_DB_DIR))
        self.worker = HybridVectorStore._worker
        self._ensure_collection()

    @classmethod
    def get_embedder(cls) -> SentenceTransformer:
        if cls._embed_model is None:
            print(f"[EMBEDDER] Loading stable lightweight {MODEL_NAME}...")
            cls._embed_model = SentenceTransformer(MODEL_NAME, device="cpu")
        return cls._embed_model

    def _ensure_collection(self) -> None:
        def _task(client):
            existing = [c.name for c in client.get_collections().collections]
            if COLLECTION_NAME not in existing:
                client.create_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config={
                        "dense": models.VectorParams(size=384, distance=models.Distance.COSINE)
                    },
                    sparse_vectors_config={
                        "sparse": models.SparseVectorParams(index=models.SparseIndexParams(on_disk=False))
                    },
                )
        self.worker.submit(_task)

    @staticmethod
    def _compute_sparse_vector(text: str) -> models.SparseVector:
        tokens = re.findall(r"[a-zA-Z0-9_\-\.]+", text.lower())
        counts = Counter(tokens)
        indices_map: Dict[int, float] = {}
        for tok, freq in counts.items():
            if len(tok) <= 1:
                continue
            idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:7], 16)
            weight = 1.0 + (freq * 0.5)
            indices_map[idx] = max(indices_map.get(idx, 0.0), float(weight))
        return models.SparseVector(
            indices=list(indices_map.keys()),
            values=list(indices_map.values()),
        )

    def index_child_chunks(self, children: List[ChildChunk], batch_size: int = 64) -> int:
        if not children:
            return 0

        paper_id = children[0].paper_id
        embedder = self.get_embedder()
        texts = [c.text_to_embed for c in children]
        dense_vecs = embedder.encode(texts, batch_size=batch_size, show_progress_bar=False)

        points: List[models.PointStruct] = []
        for idx, child in enumerate(children):
            point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, child.child_id))
            points.append(
                models.PointStruct(
                    id=point_uuid,
                    vector={
                        "dense": dense_vecs[idx].tolist(),
                        "sparse": self._compute_sparse_vector(child.text_to_embed),
                    },
                    payload=child.model_dump(),
                )
            )

        def _task(client):
            client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[models.FieldCondition(key="paper_id", match=models.MatchValue(value=paper_id))]
                    )
                ),
            )
            client.upsert(collection_name=COLLECTION_NAME, points=points)
            return len(points)

        count = self.worker.submit(_task)
        print(f"[SUCCESS] Indexed {count} hybrid chunks into Local Qdrant for '{paper_id}'.")
        return count

    def hybrid_search(
        self,
        query: str,
        paper_id: Optional[str] = None,
        sections: Optional[List[str]] = None,
        top_k: int = 8,
    ) -> List[Dict]:
        embedder = self.get_embedder()
        q_dense = embedder.encode([query])[0].tolist()
        q_sparse = self._compute_sparse_vector(query)

        def _task(client):
            must_conditions = []
            if paper_id:
                must_conditions.append(
                    models.FieldCondition(key="paper_id", match=models.MatchValue(value=paper_id))
                )
            if sections:
                must_conditions.append(
                    models.FieldCondition(key="canonical_section", match=models.MatchAny(any=sections))
                )

            query_filter = models.Filter(must=must_conditions) if must_conditions else None

            results = client.query_points(
                collection_name=COLLECTION_NAME,
                prefetch=[
                    models.Prefetch(query=q_dense, using="dense", filter=query_filter, limit=top_k * 2),
                    models.Prefetch(query=q_sparse, using="sparse", filter=query_filter, limit=top_k * 2),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )
            return [{"score": pt.score, **pt.payload} for pt in results.points]

        return self.worker.submit(_task)