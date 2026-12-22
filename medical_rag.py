"""FAISS-backed Retrieval-Augmented Generation (RAG) medical knowledge retriever."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

APP_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = APP_DIR / "knowledge_base"


@dataclass
class KnowledgeChunk:
    """Single indexed text chunk with its source title and filename."""

    source: str
    heading: str
    text: str


class MedicalRAGRetriever:
    """Lightweight CPU-friendly FAISS vector retriever over local medical documents."""

    def __init__(self, knowledge_dir: Path = KNOWLEDGE_DIR) -> None:
        self.knowledge_dir = Path(knowledge_dir)
        self.chunks: List[KnowledgeChunk] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.index: faiss.IndexFlatIP | None = None
        self._build_index()

    def _load_and_chunk_documents(self) -> List[KnowledgeChunk]:
        chunks: List[KnowledgeChunk] = []
        if not self.knowledge_dir.exists():
            return chunks

        files = sorted(
            p for p in self.knowledge_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".md", ".txt"}
        )
        for path in files:
            content = path.read_text(encoding="utf-8").strip()
            if not content:
                continue

            current_heading = path.stem.replace("_", " ").title()
            buffer: List[str] = []

            for line in content.splitlines():
                stripped = line.strip()
                if stripped.startswith("#"):
                    if buffer:
                        text = " ".join(buffer).strip()
                        if len(text) > 30:
                            chunks.append(
                                KnowledgeChunk(source=path.name, heading=current_heading, text=text)
                            )
                        buffer = []
                    current_heading = stripped.lstrip("#").strip() or current_heading
                elif stripped:
                    buffer.append(stripped)
                elif buffer:
                    text = " ".join(buffer).strip()
                    if len(text) > 30:
                        chunks.append(
                            KnowledgeChunk(source=path.name, heading=current_heading, text=text)
                        )
                    buffer = []

            if buffer:
                text = " ".join(buffer).strip()
                if len(text) > 30:
                    chunks.append(
                        KnowledgeChunk(source=path.name, heading=current_heading, text=text)
                    )

        return chunks

    def _build_index(self) -> None:
        self.chunks = self._load_and_chunk_documents()
        if not self.chunks:
            return

        corpus = [f"{c.heading}. {c.text}" for c in self.chunks]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_features=2048,
        )
        matrix = self.vectorizer.fit_transform(corpus).astype(np.float32).toarray()
        faiss.normalize_L2(matrix)

        dim = matrix.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(matrix)

    def retrieve(self, query: str, top_k: int = 3) -> List[dict]:
        """Return top-k relevant educational medical chunks via FAISS cosine similarity."""
        if not self.chunks or self.vectorizer is None or self.index is None:
            return []

        q_vec = self.vectorizer.transform([query]).astype(np.float32).toarray()
        faiss.normalize_L2(q_vec)
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q_vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or float(score) <= 0.01:
                continue
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "source": chunk.source,
                    "heading": chunk.heading,
                    "text": chunk.text,
                    "score": float(score),
                }
            )
        return results
