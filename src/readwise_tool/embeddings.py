"""Embedding service for semantic search."""

from __future__ import annotations

import platform
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class AccelBackend(Enum):
    """Hardware acceleration backend."""

    CPU = "cpu"
    MPS = "mps"  # Metal Performance Shaders (Apple GPU)
    CUDA = "cuda"  # NVIDIA GPU


def detect_best_backend() -> AccelBackend:
    """Detect the best available acceleration backend."""
    import os

    # Allow forcing CPU mode via environment variable
    if os.environ.get("READWISE_FORCE_CPU", "").lower() in ("1", "true", "yes"):
        return AccelBackend.CPU

    if platform.system() == "Darwin" and platform.machine() == "arm64":
        # Apple Silicon detected
        try:
            import torch

            if torch.backends.mps.is_available():
                return AccelBackend.MPS
        except ImportError:
            pass
        return AccelBackend.CPU

    # Check for CUDA
    try:
        import torch

        if torch.cuda.is_available():
            return AccelBackend.CUDA
    except ImportError:
        pass

    return AccelBackend.CPU


def get_torch_device(backend: AccelBackend | None = None) -> str:
    """Get the torch device string for the given backend."""
    backend = backend or detect_best_backend()
    return {
        AccelBackend.CPU: "cpu",
        AccelBackend.MPS: "mps",
        AccelBackend.CUDA: "cuda",
    }[backend]


class EmbeddingService:
    """Manages text embeddings using sentence-transformers."""

    MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"
    DIMENSIONS = 768
    BATCH_SIZE = 8  # Small batch to avoid MPS OOM

    def __init__(
        self,
        cache_dir: Path | None = None,
        backend: AccelBackend | None = None,
    ):
        self._model: SentenceTransformer | None = None
        self._cache_dir = cache_dir
        self._backend = backend or detect_best_backend()

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the embedding model with appropriate device."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            device = get_torch_device(self._backend)

            self._model = SentenceTransformer(
                self.MODEL_NAME,
                cache_folder=str(self._cache_dir) if self._cache_dir else None,
                trust_remote_code=True,  # Required for nomic
                device=device,
            )
        return self._model

    def embed_texts(
        self,
        texts: list[str],
        show_progress: bool = True,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """
        Embed a list of texts.

        Args:
            texts: List of strings to embed
            show_progress: Show tqdm progress bar
            batch_size: Override default batch size

        Returns:
            numpy array of shape (len(texts), DIMENSIONS)
        """
        from tqdm import tqdm

        batch_size = batch_size or self.BATCH_SIZE
        all_embeddings = []

        batches = list(range(0, len(texts), batch_size))

        if show_progress:
            iterator = tqdm(
                batches,
                desc="Generating embeddings",
                unit="batch",
            )
        else:
            iterator = batches

        for i in iterator:
            batch = texts[i : i + batch_size]
            # nomic requires "search_document: " prefix for documents
            prefixed = [f"search_document: {t}" for t in batch]
            embeddings = self.model.encode(
                prefixed,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            all_embeddings.append(embeddings)

        return np.vstack(all_embeddings)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a search query.

        Args:
            query: Search query string

        Returns:
            numpy array of shape (DIMENSIONS,)
        """
        # nomic requires "search_query: " prefix for queries
        prefixed = f"search_query: {query}"
        return self.model.encode(
            [prefixed],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]

    @staticmethod
    def vector_to_blob(vector: np.ndarray) -> bytes:
        """Serialize vector to bytes for storage."""
        return vector.astype(np.float32).tobytes()

    @staticmethod
    def blob_to_vector(blob: bytes) -> np.ndarray:
        """Deserialize vector from bytes."""
        return np.frombuffer(blob, dtype=np.float32)

    @staticmethod
    def cosine_similarity(query_vec: np.ndarray, vectors: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between query and all vectors.

        Assumes vectors are already normalized.

        Args:
            query_vec: Query vector of shape (DIMENSIONS,)
            vectors: Matrix of shape (N, DIMENSIONS)

        Returns:
            Similarity scores of shape (N,)
        """
        # For normalized vectors, cosine similarity = dot product
        return vectors @ query_vec

    @property
    def backend(self) -> AccelBackend:
        """Get the current backend."""
        return self._backend

    @property
    def device_name(self) -> str:
        """Get a human-readable device name."""
        if self._backend == AccelBackend.MPS:
            return "Apple Silicon GPU (MPS)"
        elif self._backend == AccelBackend.CUDA:
            return "NVIDIA GPU (CUDA)"
        else:
            return "CPU"
