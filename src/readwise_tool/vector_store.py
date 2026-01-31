"""Memory-mapped vector storage for fast similarity search."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class QuantizationParams:
    """Parameters for int8 quantization."""

    scale: float
    zero_point: int = 0


@dataclass
class VectorStoreMeta:
    """Metadata for vector store."""

    version: int
    model_name: str
    dimensions: int
    dtype: str  # "float32" or "int8"
    count: int
    quantization: QuantizationParams | None
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "version": self.version,
            "model_name": self.model_name,
            "dimensions": self.dimensions,
            "dtype": self.dtype,
            "count": self.count,
            "quantization": (
                {"scale": self.quantization.scale, "zero_point": self.quantization.zero_point}
                if self.quantization
                else None
            ),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VectorStoreMeta:
        """Create from dictionary."""
        quant = data.get("quantization")
        return cls(
            version=data["version"],
            model_name=data["model_name"],
            dimensions=data["dimensions"],
            dtype=data["dtype"],
            count=data["count"],
            quantization=(
                QuantizationParams(scale=quant["scale"], zero_point=quant.get("zero_point", 0))
                if quant
                else None
            ),
            created_at=data["created_at"],
        )


class VectorStore:
    """Memory-mapped vector storage with int8 quantization."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.vectors_path = self.data_dir / "embeddings.bin"
        self.ids_path = self.data_dir / "embeddings_ids.bin"
        self.meta_path = self.data_dir / "embeddings_meta.json"

        self._vectors: np.memmap | None = None
        self._ids: np.memmap | None = None
        self._meta: VectorStoreMeta | None = None

    def exists(self) -> bool:
        """Check if the vector store exists."""
        return self.meta_path.exists() and self.vectors_path.exists()

    @property
    def meta(self) -> VectorStoreMeta:
        """Load metadata."""
        if self._meta is None:
            with open(self.meta_path) as f:
                self._meta = VectorStoreMeta.from_dict(json.load(f))
        return self._meta

    @property
    def vectors(self) -> np.memmap:
        """Lazy-load memory-mapped vectors."""
        if self._vectors is None:
            dtype = np.int8 if self.meta.dtype == "int8" else np.float32
            self._vectors = np.memmap(
                self.vectors_path,
                dtype=dtype,
                mode="r",
                shape=(self.meta.count, self.meta.dimensions),
            )
        return self._vectors

    @property
    def ids(self) -> np.memmap:
        """Lazy-load memory-mapped highlight IDs."""
        if self._ids is None:
            self._ids = np.memmap(
                self.ids_path,
                dtype=np.int64,
                mode="r",
                shape=(self.meta.count,),
            )
        return self._ids

    def search(
        self, query_vec: np.ndarray, top_k: int = 20
    ) -> list[tuple[int, float]]:
        """
        Search for similar vectors.

        Args:
            query_vec: Query vector (float32, normalized)
            top_k: Number of results

        Returns:
            List of (highlight_id, similarity_score) tuples
        """
        if not self.exists():
            return []

        if self.meta.dtype == "int8" and self.meta.quantization:
            # Quantize query to int8 for fast integer dot product
            q = self.meta.quantization
            query_int8 = np.clip(
                np.round(query_vec / q.scale) + q.zero_point,
                -128,
                127,
            ).astype(np.int8)

            # Integer dot product (SIMD-accelerated by numpy)
            scores = self.vectors.astype(np.int32) @ query_int8.astype(np.int32)

            # Convert back to approximate cosine similarity
            scores = scores.astype(np.float32) * (q.scale**2)
        else:
            scores = self.vectors @ query_vec

        # Get top-k using argpartition (faster than full sort)
        if len(scores) <= top_k:
            top_indices = np.argsort(scores)[::-1]
        else:
            # Partial sort: get indices of top_k largest elements
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
            # Sort those indices by score
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        return [(int(self.ids[i]), float(scores[i])) for i in top_indices]

    def rebuild(
        self,
        ids: list[int],
        vectors: np.ndarray,
        model_name: str,
        quantize: bool = True,
        show_progress: bool = True,
    ) -> None:
        """
        Rebuild the vector store from scratch.

        Args:
            ids: Highlight IDs
            vectors: Embedding vectors (float32, normalized)
            model_name: Model identifier
            quantize: Whether to quantize to int8
            show_progress: Show progress bar
        """
        from tqdm import tqdm

        self.data_dir.mkdir(parents=True, exist_ok=True)

        count, dims = vectors.shape

        # Compute quantization parameters if needed
        if quantize:
            # Symmetric quantization around 0
            max_abs = np.abs(vectors).max()
            scale = float(max_abs / 127.0) if max_abs > 0 else 1.0
            zero_point = 0

            # Quantize
            vectors_out = np.clip(
                np.round(vectors / scale),
                -128,
                127,
            ).astype(np.int8)
            dtype = "int8"
            quant_params = QuantizationParams(scale=scale, zero_point=zero_point)
        else:
            vectors_out = vectors.astype(np.float32)
            dtype = "float32"
            quant_params = None

        # Write vectors to temp file first (atomic)
        temp_vectors = self.vectors_path.with_suffix(".tmp")
        mmap_vectors = np.memmap(
            temp_vectors,
            dtype=vectors_out.dtype,
            mode="w+",
            shape=(count, dims),
        )

        batch_size = 10000
        batches = list(range(0, count, batch_size))

        if show_progress:
            iterator = tqdm(batches, desc="Writing vectors", unit="batch")
        else:
            iterator = batches

        for i in iterator:
            end = min(i + batch_size, count)
            mmap_vectors[i:end] = vectors_out[i:end]

        mmap_vectors.flush()
        del mmap_vectors

        # Write IDs
        temp_ids = self.ids_path.with_suffix(".tmp")
        mmap_ids = np.memmap(temp_ids, dtype=np.int64, mode="w+", shape=(count,))
        mmap_ids[:] = ids
        mmap_ids.flush()
        del mmap_ids

        # Write metadata
        meta = VectorStoreMeta(
            version=1,
            model_name=model_name,
            dimensions=dims,
            dtype=dtype,
            count=count,
            quantization=quant_params,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        temp_meta = self.meta_path.with_suffix(".tmp")
        with open(temp_meta, "w") as f:
            json.dump(meta.to_dict(), f, indent=2)

        # Atomic rename (move temp files to final location)
        temp_vectors.rename(self.vectors_path)
        temp_ids.rename(self.ids_path)
        temp_meta.rename(self.meta_path)

        # Clear cached references
        self._vectors = None
        self._ids = None
        self._meta = None

    def __len__(self) -> int:
        """Number of vectors in the store."""
        if not self.exists():
            return 0
        return self.meta.count

    def storage_size_mb(self) -> float:
        """Get total storage size in MB."""
        if not self.exists():
            return 0.0
        size = 0
        if self.vectors_path.exists():
            size += self.vectors_path.stat().st_size
        if self.ids_path.exists():
            size += self.ids_path.stat().st_size
        if self.meta_path.exists():
            size += self.meta_path.stat().st_size
        return size / (1024 * 1024)
