"""Tenant-isolated Knowledge & RAG service with document & long-text ingestion, boundary-aware chunking, embeddings, and retrieval."""
import hashlib
import io
import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

MAX_LONG_TEXT_CHARS = 250_000


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "what", "when", "where", "which", "who", "why", "will", "with",
}


def _tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in _STOPWORDS and len(t) > 1]


def compute_embedding(text: str, dim: int = 128) -> List[float]:
    """Deterministic normalized feature-hashing vector embedding (offline-safe)."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _tokenize(text)
    if not tokens:
        return vec.tolist()
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return [round(float(x), 6) for x in vec]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def parse_document_bytes(filename: str, content: bytes) -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if lower.endswith(".docx"):
        from docx import Document

        doc = Document(io.BytesIO(content))
        return "\n".join(p.text for p in doc.paragraphs)
    return content.decode("utf-8", errors="replace")


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 80) -> List[str]:
    """Split text into chunks while preserving paragraph and sentence boundaries where possible."""
    raw = text.strip()
    if not raw:
        return []

    paragraphs = [re.sub(r"[ \t]+", " ", p).strip() for p in re.split(r"\n\s*\n+", raw) if p.strip()]
    units: List[str] = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            units.append(para)
        else:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
            for sent in sentences:
                if len(sent) <= chunk_size:
                    units.append(sent)
                else:
                    # Fallback slice for very long single sentence
                    start = 0
                    while start < len(sent):
                        end = min(len(sent), start + chunk_size)
                        units.append(sent[start:end].strip())
                        if end == len(sent):
                            break
                        start = max(start + 1, end - overlap)

    chunks: List[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + 1 + len(unit) <= chunk_size:
            current = f"{current} {unit}"
        else:
            chunks.append(current)
            tail = current[-overlap:].strip() if overlap > 0 and len(current) > overlap else ""
            current = f"{tail} {unit}".strip() if tail and len(tail) + 1 + len(unit) <= chunk_size else unit
    if current:
        chunks.append(current)
    return chunks


class RagService:
    def __init__(self, db: Any) -> None:
        self.db = db

    def has_knowledge_sources(self, organization_id: str, project_id: str) -> bool:
        row = self.db.fetch_one(
            "SELECT COUNT(*) AS cnt FROM knowledge_chunks WHERE organization_id = ? AND project_id = ?",
            (organization_id, project_id),
        )
        return bool(row and int(row["cnt"]) > 0)

    def create_source(
        self,
        organization_id: str,
        project_id: str,
        name: str,
        description: str = "",
        source_type: str = "document_collection",
    ) -> Dict[str, Any]:
        now = _utc_now()
        source_id = str(uuid.uuid4())
        self.db.execute(
            """
            INSERT INTO knowledge_sources (id, organization_id, project_id, name, description, source_type, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (source_id, organization_id, project_id, name.strip(), description, source_type, now, now),
        )
        return self.db.fetch_one("SELECT * FROM knowledge_sources WHERE id = ?", (source_id,))

    def _get_or_create_default_text_source(self, organization_id: str, project_id: str) -> str:
        existing = self.db.fetch_one(
            """
            SELECT id FROM knowledge_sources
            WHERE organization_id = ? AND project_id = ? AND source_type = 'long_text'
            ORDER BY created_at ASC LIMIT 1
            """,
            (organization_id, project_id),
        )
        if existing:
            return existing["id"]
        src = self.create_source(
            organization_id,
            project_id,
            "Long Text Knowledge",
            "Knowledge entries added directly via long-text editor",
            source_type="long_text",
        )
        return src["id"]

    def _index_document_chunks(
        self,
        conn: Any,
        organization_id: str,
        project_id: str,
        source_id: str,
        doc_id: str,
        label: str,
        text: str,
        now: str,
    ) -> int:
        chunks = chunk_text(text)
        for idx, chunk in enumerate(chunks):
            emb = compute_embedding(chunk)
            conn.execute(
                """
                INSERT INTO knowledge_chunks (
                    id, organization_id, project_id, source_id, document_id,
                    chunk_index, content, embedding_json, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    organization_id,
                    project_id,
                    source_id,
                    doc_id,
                    idx,
                    chunk,
                    json.dumps(emb),
                    json.dumps({"filename": label, "chunk_index": idx}),
                    now,
                ),
            )
        return len(chunks)

    def ingest_document(
        self,
        organization_id: str,
        project_id: str,
        source_id: str,
        filename: str,
        raw_bytes: bytes,
        content_type: str = "text/plain",
    ) -> Dict[str, Any]:
        src = self.db.fetch_one(
            "SELECT id FROM knowledge_sources WHERE id = ? AND organization_id = ? AND project_id = ?",
            (source_id, organization_id, project_id),
        )
        if not src:
            raise ValueError("Knowledge source not found in this organization/project.")

        text = parse_document_bytes(filename, raw_bytes)
        if len(text) > MAX_LONG_TEXT_CHARS:
            raise ValueError(f"Extracted document text exceeds maximum limit of {MAX_LONG_TEXT_CHARS} characters.")
        word_count = len(text.split())
        doc_id = str(uuid.uuid4())
        now = _utc_now()

        self.db.execute(
            """
            INSERT INTO knowledge_documents (
                id, organization_id, project_id, source_id, filename, title, description,
                content_type, status, error_message, raw_text, chunk_count, char_count, word_count, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, '', ?, 'processing', '', ?, 0, ?, ?, ?, ?)
            """,
            (doc_id, organization_id, project_id, source_id, filename, filename, content_type, text, len(text), word_count, now, now),
        )

        try:
            with self.db.transaction() as conn:
                chunk_count = self._index_document_chunks(
                    conn, organization_id, project_id, source_id, doc_id, filename, text, now
                )
                conn.execute(
                    "UPDATE knowledge_documents SET status = 'completed', chunk_count = ?, updated_at = ? WHERE id = ?",
                    (chunk_count, _utc_now(), doc_id),
                )
        except Exception as exc:
            self.db.execute(
                "UPDATE knowledge_documents SET status = 'failed', error_message = ?, updated_at = ? WHERE id = ?",
                (str(exc), _utc_now(), doc_id),
            )
            raise

        return self.db.fetch_one("SELECT * FROM knowledge_documents WHERE id = ?", (doc_id,))

    def ingest_long_text(
        self,
        organization_id: str,
        project_id: str,
        title: str,
        text: str,
        description: str = "",
        source_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_title = title.strip()
        clean_text = text.strip()
        if not clean_title:
            raise ValueError("Title is required.")
        if not clean_text:
            raise ValueError("Knowledge text cannot be empty.")
        if len(clean_text) > MAX_LONG_TEXT_CHARS:
            raise ValueError(f"Text exceeds maximum allowed length of {MAX_LONG_TEXT_CHARS} characters.")

        if source_id:
            src = self.db.fetch_one(
                "SELECT id FROM knowledge_sources WHERE id = ? AND organization_id = ? AND project_id = ?",
                (source_id, organization_id, project_id),
            )
            if not src:
                raise ValueError("Knowledge source not found in this organization/project.")
            target_source_id = source_id
        else:
            target_source_id = self._get_or_create_default_text_source(organization_id, project_id)

        doc_id = str(uuid.uuid4())
        now = _utc_now()
        word_count = len(clean_text.split())

        self.db.execute(
            """
            INSERT INTO knowledge_documents (
                id, organization_id, project_id, source_id, filename, title, description,
                content_type, status, error_message, raw_text, chunk_count, char_count, word_count, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'text/plain', 'processing', '', ?, 0, ?, ?, ?, ?)
            """,
            (doc_id, organization_id, project_id, target_source_id, clean_title, clean_title, description.strip(), clean_text, len(clean_text), word_count, now, now),
        )

        try:
            with self.db.transaction() as conn:
                chunk_count = self._index_document_chunks(
                    conn, organization_id, project_id, target_source_id, doc_id, clean_title, clean_text, now
                )
                conn.execute(
                    "UPDATE knowledge_documents SET status = 'completed', chunk_count = ?, updated_at = ? WHERE id = ?",
                    (chunk_count, _utc_now(), doc_id),
                )
        except Exception as exc:
            self.db.execute(
                "UPDATE knowledge_documents SET status = 'failed', error_message = ?, updated_at = ? WHERE id = ?",
                (str(exc), _utc_now(), doc_id),
            )
            raise

        return self.db.fetch_one("SELECT * FROM knowledge_documents WHERE id = ?", (doc_id,))

    def list_documents(self, organization_id: str, project_id: str) -> List[Dict[str, Any]]:
        return self.db.fetch_all(
            """
            SELECT kd.id, kd.organization_id, kd.project_id, kd.source_id,
                   kd.filename, COALESCE(NULLIF(kd.title, ''), kd.filename) AS title,
                   kd.description, kd.content_type, kd.status, kd.error_message,
                   kd.raw_text, kd.chunk_count, kd.char_count, kd.word_count,
                   kd.created_at, kd.updated_at, ks.name AS source_name
            FROM knowledge_documents kd
            JOIN knowledge_sources ks ON ks.id = kd.source_id
            WHERE kd.organization_id = ? AND kd.project_id = ?
            ORDER BY kd.created_at DESC
            """,
            (organization_id, project_id),
        )

    def update_long_text_document(
        self,
        organization_id: str,
        project_id: str,
        document_id: str,
        title: Optional[str] = None,
        description: Optional[str] = None,
        text: Optional[str] = None,
    ) -> Dict[str, Any]:
        doc = self.db.fetch_one(
            "SELECT * FROM knowledge_documents WHERE id = ? AND organization_id = ? AND project_id = ?",
            (document_id, organization_id, project_id),
        )
        if not doc:
            raise ValueError("Knowledge document not found in this organization/project.")

        new_title = title.strip() if title is not None else (doc.get("title") or doc["filename"])
        new_desc = description.strip() if description is not None else (doc.get("description") or "")
        new_text = text.strip() if text is not None else (doc.get("raw_text") or "")

        if not new_title:
            raise ValueError("Title cannot be empty.")
        if text is not None and not new_text:
            raise ValueError("Knowledge text cannot be empty.")
        if len(new_text) > MAX_LONG_TEXT_CHARS:
            raise ValueError(f"Text exceeds maximum allowed length of {MAX_LONG_TEXT_CHARS} characters.")

        now = _utc_now()
        word_count = len(new_text.split())
        try:
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    UPDATE knowledge_documents
                    SET filename = ?, title = ?, description = ?, raw_text = ?,
                        char_count = ?, word_count = ?, status = 'processing', error_message = '', updated_at = ?
                    WHERE id = ?
                    """,
                    (new_title, new_title, new_desc, new_text, len(new_text), word_count, now, document_id),
                )
                conn.execute("DELETE FROM knowledge_chunks WHERE document_id = ?", (document_id,))
                chunk_count = self._index_document_chunks(
                    conn, organization_id, project_id, doc["source_id"], document_id, new_title, new_text, now
                )
                conn.execute(
                    "UPDATE knowledge_documents SET status = 'completed', chunk_count = ?, updated_at = ? WHERE id = ?",
                    (chunk_count, _utc_now(), document_id),
                )
        except Exception as exc:
            self.db.execute(
                "UPDATE knowledge_documents SET status = 'failed', error_message = ?, updated_at = ? WHERE id = ?",
                (str(exc), _utc_now(), document_id),
            )
            raise

        return self.db.fetch_one("SELECT * FROM knowledge_documents WHERE id = ?", (document_id,))

    def reprocess_document(self, organization_id: str, project_id: str, document_id: str) -> Dict[str, Any]:
        doc = self.db.fetch_one(
            "SELECT * FROM knowledge_documents WHERE id = ? AND organization_id = ? AND project_id = ?",
            (document_id, organization_id, project_id),
        )
        if not doc:
            raise ValueError("Knowledge document not found in this organization/project.")
        raw_text = (doc.get("raw_text") or "").strip()
        if not raw_text:
            raise ValueError("Document has no stored text to reprocess.")
        return self.update_long_text_document(organization_id, project_id, document_id, text=raw_text)

    def delete_document(self, organization_id: str, project_id: str, document_id: str) -> bool:
        doc = self.db.fetch_one(
            "SELECT id FROM knowledge_documents WHERE id = ? AND organization_id = ? AND project_id = ?",
            (document_id, organization_id, project_id),
        )
        if not doc:
            return False
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM knowledge_chunks WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM knowledge_documents WHERE id = ?", (document_id,))
        return True

    def retrieve(
        self,
        organization_id: str,
        project_id: str,
        query: str,
        top_k: int = 3,
        min_score: float = 0.05,
    ) -> List[Dict[str, Any]]:
        """Strictly tenant-isolated similarity retrieval."""
        rows = self.db.fetch_all(
            """
            SELECT kc.id, kc.source_id, kc.document_id, kc.chunk_index, kc.content,
                   kc.embedding_json, COALESCE(NULLIF(kd.title, ''), kd.filename) AS filename
            FROM knowledge_chunks kc
            JOIN knowledge_documents kd ON kd.id = kc.document_id
            WHERE kc.organization_id = ? AND kc.project_id = ? AND kd.status = 'completed'
            """,
            (organization_id, project_id),
        )
        if not rows:
            return []

        q_emb = compute_embedding(query)
        q_tokens = set(_tokenize(query))
        scored = []
        for r in rows:
            emb = json.loads(r["embedding_json"])
            vec_sim = max(0.0, cosine_similarity(q_emb, emb))
            c_tokens = set(_tokenize(r["content"]))
            overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            combined = round((0.50 * vec_sim + 0.50 * overlap) * (1.0 if overlap > 0 else 0.25), 4)
            if combined >= min_score:
                scored.append(
                    {
                        "chunk_id": r["id"],
                        "source_id": r["source_id"],
                        "document_id": r["document_id"],
                        "filename": r["filename"],
                        "chunk_index": r["chunk_index"],
                        "score": combined,
                        "content": r["content"],
                    }
                )
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]
