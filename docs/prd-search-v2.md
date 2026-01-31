# PRD: Search V2 - FTS5 + Semantic Search (Hyper-Performant)

**Status:** Draft
**Author:** Claude
**Date:** 2025-01-31
**Version:** 2.0

---

## 1. Overview

### 1.1 Problem Statement

The current search implementation uses SQL `LIKE '%query%'` which is:
- **Too permissive**: Returns substring matches anywhere in text (e.g., "learn" matches "unlearning")
- **No ranking**: Results sorted by date, not relevance
- **No semantic understanding**: Can't find conceptually related content without exact keyword matches

At scale (100-200K highlights), users need precise, relevant results quickly.

### 1.2 Solution Summary

Implement a two-tier search system:
1. **FTS5** (default): Fast lexical search with BM25 ranking
2. **Semantic search** (opt-in): Vector similarity using local embeddings

Both tiers must be:
- **Fully offline** after initial sync
- **Fast** (<100ms search time at 200K scale)
- **Self-contained** (no runtime API dependencies)

### 1.3 Success Metrics

| Metric | Current | Target |
|--------|---------|--------|
| FTS5 search latency (200K) | N/A | <10ms |
| Semantic search latency (200K) | N/A | <50ms |
| Vector loading time | N/A | <5ms (mmap) |
| Query embedding (Apple Silicon) | N/A | <15ms (MPS/CoreML) |
| Storage overhead (200K) | N/A | ~200MB (quantized) |
| Result relevance | Poor | Good |
| Offline capability | Yes | Yes |
| Semantic search support | No | Yes (opt-in) |

---

## 2. Requirements

### 2.1 Functional Requirements

#### FR-1: FTS5 Lexical Search (Default)
- Replace `LIKE` queries with SQLite FTS5 full-text search
- Support BM25 relevance ranking
- Support phrase queries (`"exact phrase"`)
- Support boolean operators (`word1 AND word2`, `word1 OR word2`, `NOT word`)
- Support prefix matching (`learn*`)
- Search both highlight text and notes
- Maintain backward compatibility with existing `--search` flag

#### FR-2: Semantic Search (Opt-in)
- Enable via `--semantic` or `-s` flag
- Use local embedding model (nomic-embed-text-v1.5, 768 dimensions)
- Pre-compute embeddings during sync
- Query-time embedding for search terms
- Return top-k results ranked by cosine similarity
- Default k=20, configurable via `--top-k`

#### FR-3: Embedding Management
- Generate embeddings for new highlights during sync
- Store embeddings in SQLite as BLOBs
- Track embedding model version for future migrations
- Support batch embedding with progress indication
- Lazy-load embedding model (only when needed)

#### FR-4: Index Management
- Automatic FTS5 index updates via SQLite triggers
- `reindex` command for manual rebuilding
- Migration path for existing databases
- Progress bars for long-running operations (tqdm)

#### FR-5: Hybrid Filtering
- Semantic search should respect existing filters:
  - `--category`
  - `--book-id`
  - `--since`
- Post-filter semantic results or pre-filter candidate set

#### FR-6: Apple Silicon Acceleration
- Detect Apple Silicon at runtime
- Use MPS (Metal Performance Shaders) backend for PyTorch by default
- Optional CoreML backend for maximum Neural Engine utilization
- Fallback gracefully to CPU on non-Apple hardware
- Configuration option to force specific backend

#### FR-7: Memory-Mapped Vector Storage
- Store embeddings in a binary file alongside SQLite database
- Use numpy memmap for zero-copy vector loading
- Rebuild memmap file during reindex or when schema changes
- Support atomic updates (write to temp, rename)

#### FR-8: Quantized Embeddings
- Support int8 quantization for 4x storage reduction
- Maintain float32 for sync-time embedding generation
- Quantize to int8 when storing to disk
- Dequantize on-the-fly during search (still fast with SIMD)
- Track quantization metadata for compatibility

#### FR-9: Search Daemon Mode (Optional)
- `readwise serve` command starts a local search daemon
- Keeps embedding model warm in memory
- Unix socket or localhost HTTP for IPC
- CLI auto-detects running daemon for instant queries
- Graceful shutdown, auto-timeout after idle period

### 2.2 Non-Functional Requirements

#### NFR-1: Performance

**Cold Start (no daemon):**
| Operation | CPU | MPS (Metal) | CoreML (ANE) |
|-----------|-----|-------------|--------------|
| Model load | ~3s | ~3s | ~500ms |
| Query embedding | ~50ms | ~15ms | ~8ms |
| Vector similarity (200K) | ~10ms | ~10ms | ~10ms |
| **Total semantic search** | **~3.1s first, ~60ms after** | **~3s first, ~25ms after** | **~500ms first, ~18ms after** |

**Warm Start (daemon running):**
| Operation | CPU | MPS (Metal) | CoreML (ANE) |
|-----------|-----|-------------|--------------|
| Query embedding | ~50ms | ~15ms | ~8ms |
| Vector load (mmap) | <5ms | <5ms | <5ms |
| Vector similarity | ~10ms | ~10ms | ~10ms |
| **Total semantic search** | **~65ms** | **~30ms** | **~23ms** |

**Other Operations:**
| Operation | Target Latency | Scale |
|-----------|---------------|-------|
| FTS5 search | <10ms | 200K highlights |
| Embedding generation (sync) | ~100 highlights/sec (MPS) | Batch |
| Index rebuild (FTS) | <30s | 200K highlights |
| Index rebuild (embeddings) | ~30 min CPU, ~10 min MPS | 200K highlights |

#### NFR-2: Storage

| Component | Size @ 200K (float32) | Size @ 200K (int8 quantized) |
|-----------|----------------------|------------------------------|
| FTS5 index | ~50-100MB | ~50-100MB |
| Embeddings (768d) | ~600MB | **~150MB** |
| Embedding metadata | ~5MB | ~5MB |
| **Total additional** | **~700MB** | **~250MB** |

#### NFR-3: Offline Operation
- All search operations must work without network
- Embedding model loaded from local cache
- No API calls during search

#### NFR-4: Resource Usage
- Embedding model lazy-loaded (not at startup)
- Memory usage during search: <1GB
- CPU: Single-threaded search acceptable

---

## 3. Technical Design

### 3.1 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         CLI Layer                               │
│  readwise list --search "query"                                 │
│  readwise list --search "query" --semantic                      │
│  readwise reindex --fts --embeddings                            │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                       Search Router                             │
│  ┌─────────────────┐              ┌─────────────────┐           │
│  │   FTS5 Search   │              │ Semantic Search │           │
│  │   (default)     │              │   (--semantic)  │           │
│  └────────┬────────┘              └────────┬────────┘           │
│           │                                │                    │
│           ▼                                ▼                    │
│  ┌─────────────────┐              ┌─────────────────┐           │
│  │ highlights_fts  │              │ EmbeddingService│           │
│  │ (FTS5 table)    │              │ (sentence-trans)│           │
│  └─────────────────┘              └─────────────────┘           │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      SQLite Database                            │
│  ┌──────────┐ ┌──────────┐ ┌───────────────┐ ┌───────────────┐  │
│  │highlights│ │  books   │ │highlights_fts │ │  embeddings   │  │
│  └──────────┘ └──────────┘ └───────────────┘ └───────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 Schema Changes

#### 3.2.1 FTS5 Virtual Table

```sql
-- FTS5 virtual table for full-text search
CREATE VIRTUAL TABLE IF NOT EXISTS highlights_fts USING fts5(
    text,
    note,
    content='highlights',
    content_rowid='id',
    tokenize='porter unicode61'  -- Stemming + unicode support
);

-- Sync triggers (keep FTS in sync with highlights table)
CREATE TRIGGER IF NOT EXISTS highlights_fts_insert
AFTER INSERT ON highlights BEGIN
    INSERT INTO highlights_fts(rowid, text, note)
    VALUES (new.id, new.text, new.note);
END;

CREATE TRIGGER IF NOT EXISTS highlights_fts_delete
AFTER DELETE ON highlights BEGIN
    INSERT INTO highlights_fts(highlights_fts, rowid, text, note)
    VALUES ('delete', old.id, old.text, old.note);
END;

CREATE TRIGGER IF NOT EXISTS highlights_fts_update
AFTER UPDATE OF text, note ON highlights BEGIN
    INSERT INTO highlights_fts(highlights_fts, rowid, text, note)
    VALUES ('delete', old.id, old.text, old.note);
    INSERT INTO highlights_fts(rowid, text, note)
    VALUES (new.id, new.text, new.note);
END;
```

#### 3.2.2 Embeddings Table

```sql
CREATE TABLE IF NOT EXISTS highlight_embeddings (
    highlight_id INTEGER PRIMARY KEY,
    embedding BLOB NOT NULL,
    model_name TEXT NOT NULL DEFAULT 'nomic-ai/nomic-embed-text-v1.5',
    model_version TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (highlight_id) REFERENCES highlights(id) ON DELETE CASCADE
);

-- Index for finding highlights without embeddings
CREATE INDEX IF NOT EXISTS idx_embeddings_model
ON highlight_embeddings(model_name);
```

#### 3.2.3 Schema Version Tracking

```sql
-- Add to sync_state or create new table
ALTER TABLE sync_state ADD COLUMN schema_version INTEGER DEFAULT 1;
ALTER TABLE sync_state ADD COLUMN fts_built INTEGER DEFAULT 0;
ALTER TABLE sync_state ADD COLUMN embeddings_model TEXT;
```

### 3.3 Apple Silicon Acceleration

#### 3.3.1 Backend Detection and Selection

```python
"""Hardware acceleration detection and configuration."""

import platform
from enum import Enum

class AccelBackend(Enum):
    CPU = "cpu"
    MPS = "mps"      # Metal Performance Shaders (Apple GPU)
    COREML = "coreml"  # Apple Neural Engine
    CUDA = "cuda"    # NVIDIA GPU (for non-Mac)

def detect_best_backend() -> AccelBackend:
    """Detect the best available acceleration backend."""
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        # Apple Silicon detected
        try:
            import torch
            if torch.backends.mps.is_available():
                return AccelBackend.MPS
        except ImportError:
            pass
        # Could check for CoreML availability here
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
        AccelBackend.COREML: "cpu",  # CoreML uses different path
    }[backend]
```

#### 3.3.2 CoreML Integration (Optional, Maximum Performance)

For users who want maximum Neural Engine utilization:

```python
"""CoreML backend for Apple Neural Engine acceleration."""

from pathlib import Path
import numpy as np

class CoreMLEmbedder:
    """Embedding using CoreML for Apple Neural Engine."""

    MODEL_PATH = Path("~/.cache/readwise-tool/nomic-embed.mlpackage").expanduser()

    def __init__(self):
        self._model = None

    @property
    def model(self):
        if self._model is None:
            import coremltools as ct
            self._model = ct.models.MLModel(str(self.MODEL_PATH))
        return self._model

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query using CoreML."""
        # Tokenize and prepare input
        # Run inference on Neural Engine
        # Return normalized embedding
        pass

    @classmethod
    def convert_model(cls, output_path: Path | None = None):
        """One-time conversion of PyTorch model to CoreML."""
        # Load sentence-transformers model
        # Export to ONNX
        # Convert ONNX to CoreML
        # Save to MODEL_PATH
        pass
```

**CoreML Conversion Script** (run once):
```bash
# Convert nomic model to CoreML format
readwise convert-model --to coreml
```

### 3.4 Memory-Mapped Vector Storage

#### 3.4.1 File Format

```
~/.local/share/readwise-tool/
├── readwise.db              # SQLite database
├── embeddings.bin           # Raw vectors (mmap)
├── embeddings_meta.json     # Metadata
└── embeddings_ids.bin       # Highlight ID mapping (mmap)
```

**embeddings_meta.json:**
```json
{
    "version": 1,
    "model_name": "nomic-ai/nomic-embed-text-v1.5",
    "dimensions": 768,
    "dtype": "int8",
    "count": 200000,
    "quantization": {
        "scale": 0.0078125,
        "zero_point": 0
    },
    "created_at": "2025-01-31T12:00:00Z",
    "checksum": "sha256:..."
}
```

#### 3.4.2 Vector Store Implementation

```python
"""Memory-mapped vector storage for fast similarity search."""

import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass

@dataclass
class QuantizationParams:
    scale: float
    zero_point: int

class VectorStore:
    """Memory-mapped vector storage with int8 quantization."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.vectors_path = data_dir / "embeddings.bin"
        self.ids_path = data_dir / "embeddings_ids.bin"
        self.meta_path = data_dir / "embeddings_meta.json"

        self._vectors: np.memmap | None = None
        self._ids: np.memmap | None = None
        self._meta: dict | None = None

    @property
    def meta(self) -> dict:
        if self._meta is None:
            with open(self.meta_path) as f:
                self._meta = json.load(f)
        return self._meta

    @property
    def vectors(self) -> np.memmap:
        """Lazy-load memory-mapped vectors."""
        if self._vectors is None:
            dtype = np.int8 if self.meta["dtype"] == "int8" else np.float32
            self._vectors = np.memmap(
                self.vectors_path,
                dtype=dtype,
                mode="r",
                shape=(self.meta["count"], self.meta["dimensions"])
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
                shape=(self.meta["count"],)
            )
        return self._ids

    def search(self, query_vec: np.ndarray, top_k: int = 20) -> list[tuple[int, float]]:
        """
        Search for similar vectors.

        Args:
            query_vec: Query vector (float32, normalized)
            top_k: Number of results

        Returns:
            List of (highlight_id, similarity_score) tuples
        """
        if self.meta["dtype"] == "int8":
            # Quantize query to int8 for fast integer dot product
            q = self.meta["quantization"]
            query_int8 = np.clip(
                np.round(query_vec / q["scale"]) + q["zero_point"],
                -128, 127
            ).astype(np.int8)

            # Integer dot product (SIMD-accelerated)
            scores = self.vectors @ query_int8

            # Convert back to approximate cosine similarity
            scores = scores.astype(np.float32) * (q["scale"] ** 2)
        else:
            scores = self.vectors @ query_vec

        # Get top-k
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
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
            vectors: Embedding vectors (float32)
            model_name: Model identifier
            quantize: Whether to quantize to int8
            show_progress: Show progress bar
        """
        from tqdm import tqdm

        count, dims = vectors.shape

        # Compute quantization parameters if needed
        if quantize:
            # Symmetric quantization around 0
            max_abs = np.abs(vectors).max()
            scale = max_abs / 127.0
            zero_point = 0

            # Quantize
            vectors_out = np.clip(
                np.round(vectors / scale),
                -128, 127
            ).astype(np.int8)
            dtype = "int8"
            quant_params = {"scale": float(scale), "zero_point": zero_point}
        else:
            vectors_out = vectors.astype(np.float32)
            dtype = "float32"
            quant_params = None

        # Write vectors
        temp_vectors = self.vectors_path.with_suffix(".tmp")
        mmap_vectors = np.memmap(
            temp_vectors,
            dtype=vectors_out.dtype,
            mode="w+",
            shape=(count, dims)
        )

        iterator = range(0, count, 10000)
        if show_progress:
            iterator = tqdm(iterator, desc="Writing vectors", unit="batch")

        for i in iterator:
            mmap_vectors[i:i+10000] = vectors_out[i:i+10000]

        mmap_vectors.flush()
        del mmap_vectors

        # Write IDs
        temp_ids = self.ids_path.with_suffix(".tmp")
        mmap_ids = np.memmap(temp_ids, dtype=np.int64, mode="w+", shape=(count,))
        mmap_ids[:] = ids
        mmap_ids.flush()
        del mmap_ids

        # Write metadata
        meta = {
            "version": 1,
            "model_name": model_name,
            "dimensions": dims,
            "dtype": dtype,
            "count": count,
            "quantization": quant_params,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        temp_meta = self.meta_path.with_suffix(".tmp")
        with open(temp_meta, "w") as f:
            json.dump(meta, f, indent=2)

        # Atomic rename
        temp_vectors.rename(self.vectors_path)
        temp_ids.rename(self.ids_path)
        temp_meta.rename(self.meta_path)

        # Clear cached references
        self._vectors = None
        self._ids = None
        self._meta = None
```

### 3.5 Search Daemon

#### 3.5.1 Daemon Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      readwise serve                             │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────────┐     ┌─────────────────┐                    │
│  │ Embedding Model │     │  Vector Store   │                    │
│  │ (kept in memory)│     │    (mmap)       │                    │
│  └────────┬────────┘     └────────┬────────┘                    │
│           │                       │                             │
│           └───────────┬───────────┘                             │
│                       │                                         │
│              ┌────────▼────────┐                                │
│              │  Unix Socket    │                                │
│              │ /tmp/readwise.sock                               │
│              └────────┬────────┘                                │
└───────────────────────┼─────────────────────────────────────────┘
                        │
        ┌───────────────┼───────────────┐
        │               │               │
   ┌────▼────┐    ┌─────▼────┐    ┌─────▼────┐
   │readwise │    │readwise  │    │readwise  │
   │list -s  │    │list -s   │    │list -s   │
   │"query1" │    │"query2"  │    │"query3"  │
   └─────────┘    └──────────┘    └──────────┘
```

#### 3.5.2 Protocol

Simple JSON-over-Unix-socket protocol:

**Request:**
```json
{
    "type": "semantic_search",
    "query": "productivity tips",
    "top_k": 20,
    "filters": {
        "category": "books",
        "since": "2024-01-01"
    }
}
```

**Response:**
```json
{
    "status": "ok",
    "results": [
        {"highlight_id": 12345, "score": 0.89},
        {"highlight_id": 67890, "score": 0.85}
    ],
    "timing_ms": 23
}
```

#### 3.5.3 CLI Integration

```python
@app.command()
def serve(
    socket_path: Path = Path("/tmp/readwise.sock"),
    idle_timeout: int = 3600,  # Auto-shutdown after 1 hour idle
    backend: AccelBackend | None = None,
):
    """Start the search daemon for fast semantic queries."""
    # Load model and vector store
    # Listen on Unix socket
    # Handle requests
    # Auto-shutdown after idle timeout

def _get_daemon_connection() -> socket.socket | None:
    """Try to connect to running daemon."""
    sock_path = Path("/tmp/readwise.sock")
    if not sock_path.exists():
        return None
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(str(sock_path))
        return sock
    except ConnectionRefusedError:
        return None

def search_semantic_via_daemon(query: str, top_k: int, filters: dict) -> list | None:
    """Try to search via daemon, return None if daemon not running."""
    conn = _get_daemon_connection()
    if conn is None:
        return None

    # Send request, get response
    # Return results or None on error
```

### 3.6 New Module: `embeddings.py`

```python
"""Embedding service for semantic search."""

from __future__ import annotations

import numpy as np
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

class EmbeddingService:
    """Manages text embeddings using sentence-transformers."""

    MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"
    DIMENSIONS = 768
    BATCH_SIZE = 32

    def __init__(self, cache_dir: Path | None = None, backend: AccelBackend | None = None):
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

        iterator = range(0, len(texts), batch_size)
        if show_progress:
            iterator = tqdm(
                iterator,
                desc="Generating embeddings",
                unit="batch",
                total=(len(texts) + batch_size - 1) // batch_size,
            )

        for i in iterator:
            batch = texts[i:i + batch_size]
            # nomic requires "search_document: " prefix for documents
            prefixed = [f"search_document: {t}" for t in batch]
            embeddings = self.model.encode(prefixed, normalize_embeddings=True)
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
        return self.model.encode([prefixed], normalize_embeddings=True)[0]

    @staticmethod
    def vector_to_blob(vector: np.ndarray) -> bytes:
        """Serialize vector to bytes for SQLite storage."""
        return vector.astype(np.float32).tobytes()

    @staticmethod
    def blob_to_vector(blob: bytes) -> np.ndarray:
        """Deserialize vector from SQLite BLOB."""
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
```

### 3.4 Database Layer Changes (`db.py`)

#### 3.4.1 New Methods

```python
class Database:
    # ... existing methods ...

    def init_fts(self) -> None:
        """Create FTS5 table and triggers."""
        # Execute schema from 3.2.1

    def rebuild_fts_index(self, show_progress: bool = True) -> int:
        """
        Rebuild FTS5 index from highlights table.

        Returns:
            Number of highlights indexed
        """
        from tqdm import tqdm

        # Clear existing FTS data
        self.conn.execute("DELETE FROM highlights_fts")

        # Get all non-deleted highlights
        rows = self.conn.execute(
            "SELECT id, text, note FROM highlights WHERE deleted = 0"
        ).fetchall()

        iterator = rows
        if show_progress:
            iterator = tqdm(rows, desc="Building FTS index", unit="highlight")

        for row in iterator:
            self.conn.execute(
                "INSERT INTO highlights_fts(rowid, text, note) VALUES (?, ?, ?)",
                (row["id"], row["text"], row["note"])
            )

        self.conn.commit()
        return len(rows)

    def search_fts(
        self,
        query: str,
        category: str | None = None,
        book_id: int | None = None,
        since: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[HighlightWithBook], int]:
        """
        Full-text search using FTS5 with BM25 ranking.

        Args:
            query: FTS5 query string (supports phrases, boolean, prefix)
            category: Filter by book category
            book_id: Filter by book ID
            since: Filter by highlighted_at date
            limit: Maximum results
            offset: Pagination offset

        Returns:
            (highlights, total_count)
        """
        # Build query with filters
        base_query = """
            SELECT h.*, b.title as book_title, b.author as book_author,
                   b.category as book_category, b.source as book_source,
                   bm25(highlights_fts) as rank
            FROM highlights h
            JOIN highlights_fts fts ON h.id = fts.rowid
            JOIN books b ON h.book_id = b.id
            WHERE highlights_fts MATCH ?
              AND h.deleted = 0
              AND b.deleted = 0
        """

        count_query = """
            SELECT COUNT(*)
            FROM highlights h
            JOIN highlights_fts fts ON h.id = fts.rowid
            JOIN books b ON h.book_id = b.id
            WHERE highlights_fts MATCH ?
              AND h.deleted = 0
              AND b.deleted = 0
        """

        params = [query]

        if book_id:
            base_query += " AND h.book_id = ?"
            count_query += " AND h.book_id = ?"
            params.append(book_id)

        if category:
            base_query += " AND b.category = ?"
            count_query += " AND b.category = ?"
            params.append(category)

        if since:
            base_query += " AND h.highlighted_at >= ?"
            count_query += " AND h.highlighted_at >= ?"
            params.append(since.isoformat())

        # Get total count
        total = self.conn.execute(count_query, params).fetchone()[0]

        # Get ranked results
        base_query += " ORDER BY rank LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        rows = self.conn.execute(base_query, params).fetchall()

        return self._rows_to_highlights(rows), total

    def init_embeddings_table(self) -> None:
        """Create embeddings table."""
        # Execute schema from 3.2.2

    def get_highlights_needing_embedding(
        self,
        model_name: str = "nomic-ai/nomic-embed-text-v1.5"
    ) -> list[tuple[int, str]]:
        """
        Get highlights that don't have embeddings yet.

        Returns:
            List of (highlight_id, text) tuples
        """
        rows = self.conn.execute("""
            SELECT h.id, h.text || ' ' || COALESCE(h.note, '') as full_text
            FROM highlights h
            LEFT JOIN highlight_embeddings e ON h.id = e.highlight_id
            WHERE h.deleted = 0
              AND (e.highlight_id IS NULL OR e.model_name != ?)
        """, (model_name,)).fetchall()

        return [(row["id"], row["full_text"]) for row in rows]

    def store_embeddings_batch(
        self,
        embeddings: list[tuple[int, bytes, str]]
    ) -> None:
        """
        Store multiple embeddings.

        Args:
            embeddings: List of (highlight_id, embedding_blob, model_name)
        """
        self.conn.executemany("""
            INSERT OR REPLACE INTO highlight_embeddings
            (highlight_id, embedding, model_name, created_at)
            VALUES (?, ?, ?, datetime('now'))
        """, embeddings)
        self.conn.commit()

    def get_all_embeddings(self) -> tuple[list[int], np.ndarray]:
        """
        Load all embeddings for similarity search.

        Returns:
            (highlight_ids, embedding_matrix)
        """
        from .embeddings import EmbeddingService

        rows = self.conn.execute("""
            SELECT e.highlight_id, e.embedding
            FROM highlight_embeddings e
            JOIN highlights h ON e.highlight_id = h.id
            WHERE h.deleted = 0
        """).fetchall()

        if not rows:
            return [], np.array([])

        ids = [row["highlight_id"] for row in rows]
        vectors = np.vstack([
            EmbeddingService.blob_to_vector(row["embedding"])
            for row in rows
        ])

        return ids, vectors

    def search_semantic(
        self,
        query: str,
        top_k: int = 20,
        category: str | None = None,
        book_id: int | None = None,
        since: datetime | None = None,
    ) -> list[HighlightWithBook]:
        """
        Semantic similarity search.

        Args:
            query: Natural language query
            top_k: Number of results to return
            category: Filter by book category
            book_id: Filter by book ID
            since: Filter by highlighted_at date

        Returns:
            List of highlights ranked by similarity
        """
        from .embeddings import EmbeddingService

        embedder = EmbeddingService()
        query_vec = embedder.embed_query(query)

        ids, vectors = self.get_all_embeddings()
        if len(ids) == 0:
            return []

        similarities = EmbeddingService.cosine_similarity(query_vec, vectors)

        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k * 2:][::-1]  # Over-fetch for filtering

        # Fetch highlights and apply filters
        candidate_ids = [ids[i] for i in top_indices]
        highlights = self.get_highlights_by_ids(candidate_ids)

        # Apply filters
        results = []
        for h in highlights:
            if category and h.book["category"] != category:
                continue
            if book_id and h.book["id"] != book_id:
                continue
            if since and h.highlighted_at < since:
                continue
            results.append(h)
            if len(results) >= top_k:
                break

        return results
```

### 3.5 Sync Changes (`sync.py`)

```python
def sync(
    # ... existing params ...
    embed: bool = True,
    show_progress: bool = True,
) -> SyncResult:
    """
    Sync highlights with Readwise API.

    Args:
        embed: Generate embeddings for new highlights
        show_progress: Show progress bars
    """
    # ... existing sync logic ...

    # After pulling highlights, generate embeddings
    if embed and result.highlights_synced > 0:
        _embed_new_highlights(db, show_progress=show_progress)

    return result


def _embed_new_highlights(db: Database, show_progress: bool = True) -> int:
    """
    Generate embeddings for highlights that don't have them.

    Returns:
        Number of highlights embedded
    """
    from .embeddings import EmbeddingService

    pending = db.get_highlights_needing_embedding()
    if not pending:
        return 0

    ids, texts = zip(*pending)
    embedder = EmbeddingService()

    vectors = embedder.embed_texts(list(texts), show_progress=show_progress)

    batch = [
        (id, embedder.vector_to_blob(vec), embedder.MODEL_NAME)
        for id, vec in zip(ids, vectors)
    ]
    db.store_embeddings_batch(batch)

    return len(batch)
```

### 3.6 CLI Changes (`cli.py`)

```python
@app.command(name="list")
def list_highlights(
    book_id: Annotated[int | None, typer.Option("--book-id", "-b")] = None,
    category: Annotated[str | None, typer.Option("--category", "-c")] = None,
    since: Annotated[str | None, typer.Option("--since")] = None,
    search: Annotated[str | None, typer.Option("--search", "-q")] = None,
    semantic: Annotated[bool, typer.Option(
        "--semantic", "-s",
        help="Use semantic similarity search instead of keyword matching"
    )] = False,
    top_k: Annotated[int, typer.Option(
        "--top-k", "-k",
        help="Number of results for semantic search"
    )] = 20,
    limit: Annotated[int, typer.Option("--limit", "-l")] = 50,
    offset: Annotated[int, typer.Option("--offset", "-o")] = 0,
    format: Annotated[OutputFormat, typer.Option("--format", "-f")] = OutputFormat.json,
):
    """List and search highlights."""
    db = get_database()
    since_dt = parse_since(since) if since else None

    if search:
        if semantic:
            highlights = db.search_semantic(
                query=search,
                top_k=top_k,
                category=category,
                book_id=book_id,
                since=since_dt,
            )
            total = len(highlights)
        else:
            highlights, total = db.search_fts(
                query=search,
                category=category,
                book_id=book_id,
                since=since_dt,
                limit=limit,
                offset=offset,
            )
    else:
        highlights, total = db.get_highlights(
            book_id=book_id,
            category=category,
            since=since_dt,
            limit=limit,
            offset=offset,
        )

    output_highlights(highlights, total, format)


@app.command()
def reindex(
    fts: Annotated[bool, typer.Option("--fts", help="Rebuild FTS5 index")] = False,
    embeddings: Annotated[bool, typer.Option(
        "--embeddings",
        help="Regenerate all embeddings"
    )] = False,
    force: Annotated[bool, typer.Option(
        "--force",
        help="Force regeneration even if up-to-date"
    )] = False,
):
    """Rebuild search indexes."""
    if not fts and not embeddings:
        console.print("[yellow]Specify --fts and/or --embeddings[/yellow]")
        raise typer.Exit(1)

    db = get_database()

    if fts:
        console.print("Rebuilding FTS5 index...")
        count = db.rebuild_fts_index(show_progress=True)
        console.print(f"[green]Indexed {count} highlights[/green]")

    if embeddings:
        if force:
            # Clear existing embeddings
            db.conn.execute("DELETE FROM highlight_embeddings")
            db.conn.commit()

        console.print("Generating embeddings...")
        from .sync import _embed_new_highlights
        count = _embed_new_highlights(db, show_progress=True)
        console.print(f"[green]Embedded {count} highlights[/green]")
```

---

## 4. Migration Plan

### 4.1 Database Migration

```python
def migrate_database(db: Database) -> None:
    """Migrate existing database to v2 schema."""
    version = db.get_schema_version()

    if version < 2:
        console.print("Migrating database to v2...")

        # Create FTS5 table and triggers
        db.init_fts()

        # Create embeddings table
        db.init_embeddings_table()

        # Build FTS index
        console.print("Building FTS index...")
        db.rebuild_fts_index(show_progress=True)

        # Update schema version
        db.set_schema_version(2)

        console.print("[green]Migration complete[/green]")
        console.print("[dim]Run 'readwise reindex --embeddings' to enable semantic search[/dim]")
```

### 4.2 First-Run Experience

1. User runs `readwise sync` after upgrade
2. Migration runs automatically (FTS index built)
3. User prompted about semantic search capability
4. Embeddings generated in background or on next sync

---

## 5. Testing Strategy

### 5.1 Unit Tests

| Test Area | Coverage |
|-----------|----------|
| FTS5 queries | Phrase, boolean, prefix, ranking |
| Embedding serialization | Round-trip blob conversion |
| Cosine similarity | Correctness, edge cases |
| Filter combinations | FTS + filters, semantic + filters |

### 5.2 Integration Tests

| Scenario | Validation |
|----------|------------|
| Fresh install | FTS + embeddings created |
| Migration from v1 | FTS populated, embeddings empty |
| Sync with new highlights | FTS + embeddings updated |
| Search with no results | Empty response, no errors |

### 5.3 Performance Tests

| Test | Target |
|------|--------|
| FTS search @ 200K | <10ms |
| Semantic search @ 200K | <100ms |
| Embedding generation | ~50/sec |
| Index rebuild | <60 sec @ 200K |

---

## 6. Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Torch dependency bloat | Large install size (~2GB) | Document, consider fastembed alternative |
| Model download on first use | Slow first search | Pre-download during sync, show progress |
| Embedding model changes | Incompatible vectors | Track model version, force re-embed on change |
| FTS5 query syntax errors | User confusion | Fallback to LIKE, helpful error messages |
| Memory usage with 200K vectors | OOM on low-RAM devices | Batch loading, warn if >100K |

---

## 7. Implementation Phases

### Branch Strategy

```
main
├── feature/search-v2-python    ← Phases 1-4 (Python implementation)
│   └── Preserved as stable Python version
│
└── feature/search-v2-rust      ← Phases 5-8 (Rust implementation)
    └── Full Rust CLI with CoreML
```

Both implementations will be maintained. The Python version serves as:
- Fallback for platforms without Rust toolchain
- Reference implementation
- Easier contribution path for Python developers

---

## Part A: Python Implementation (feature/search-v2-python)

### Phase 1: Core Search (MVP)
**Goal:** Replace LIKE search with FTS5, add basic semantic search

| Task | Effort | Priority |
|------|--------|----------|
| FTS5 schema + triggers | 2h | P0 |
| FTS5 search method | 2h | P0 |
| Migration from v1 schema | 2h | P0 |
| Basic EmbeddingService (CPU) | 3h | P0 |
| Embeddings table in SQLite | 1h | P0 |
| `--semantic` flag in CLI | 1h | P0 |
| `reindex` command | 2h | P0 |
| Progress bars (tqdm) | 1h | P0 |
| **Total** | **~14h** | |

**Deliverable:** Working FTS5 + semantic search, CPU-only, vectors in SQLite

### Phase 2: Performance Optimizations
**Goal:** Achieve <50ms semantic search on 200K highlights

| Task | Effort | Priority |
|------|--------|----------|
| Memory-mapped vector storage | 4h | P0 |
| Int8 quantization | 3h | P0 |
| Apple Silicon detection | 1h | P1 |
| MPS backend for PyTorch | 2h | P1 |
| VectorStore class | 3h | P0 |
| Update reindex for mmap | 2h | P0 |
| **Total** | **~15h** | |

**Deliverable:** <50ms semantic search, ~200MB storage at 200K

### Phase 3: Search Daemon (Optional)
**Goal:** Instant semantic search via warm model

| Task | Effort | Priority |
|------|--------|----------|
| Daemon server (`readwise serve`) | 4h | P2 |
| Unix socket protocol | 2h | P2 |
| CLI daemon detection | 2h | P2 |
| Auto-shutdown on idle | 1h | P2 |
| Launchd/systemd integration | 2h | P2 |
| **Total** | **~11h** | |

**Deliverable:** <25ms semantic search with daemon running

### Phase 4: CoreML Integration (Python)
**Goal:** Maximum performance on Apple Silicon via Neural Engine

| Task | Effort | Priority |
|------|--------|----------|
| Model conversion script | 4h | P2 |
| CoreMLEmbedder class | 4h | P2 |
| Backend selection in CLI | 2h | P2 |
| Documentation | 2h | P2 |
| **Total** | **~12h** | |

**Deliverable:** <20ms semantic search on Apple Silicon (Python version)

---

## Part B: Rust Implementation (feature/search-v2-rust)

### Phase 5: Rust Core Crate Setup
**Goal:** Establish Rust project structure with Parquet + tantivy

| Task | Effort | Priority |
|------|--------|----------|
| Create `readwise-core` Rust crate | 1h | P0 |
| Cargo workspace setup | 1h | P0 |
| Parquet schema definition | 2h | P0 |
| Arrow-rs integration for zero-copy reads | 3h | P0 |
| Basic tantivy FTS index | 3h | P0 |
| Unit tests for storage layer | 2h | P0 |
| **Total** | **~12h** | |

**Crate structure:**
```
readwise-core/
├── Cargo.toml
├── src/
│   ├── lib.rs
│   ├── storage/
│   │   ├── mod.rs
│   │   ├── parquet.rs      # Vector storage
│   │   └── schema.rs       # Arrow schemas
│   ├── search/
│   │   ├── mod.rs
│   │   ├── fts.rs          # tantivy FTS
│   │   └── vector.rs       # SIMD similarity
│   └── embeddings/
│       ├── mod.rs
│       └── coreml.rs       # CoreML backend
└── tests/
```

**Deliverable:** Rust crate that can store/load vectors from Parquet, basic FTS

### Phase 6: Vector Search Engine
**Goal:** SIMD-optimized vector similarity search

| Task | Effort | Priority |
|------|--------|----------|
| SIMD dot product (AVX2/NEON) | 4h | P0 |
| Int8 quantized search | 3h | P0 |
| Top-k selection (partial sort) | 2h | P0 |
| Benchmarks vs Python/numpy | 2h | P0 |
| Memory-mapped Parquet loading | 3h | P0 |
| Concurrent search support | 2h | P1 |
| **Total** | **~16h** | |

**Target performance:**
```rust
// 200K vectors, 768 dims, int8 quantized
// Target: <5ms for similarity search
pub fn search_similar(
    query: &[f32],
    vectors: &ParquetVectorStore,
    top_k: usize,
) -> Vec<(i64, f32)>;
```

**Deliverable:** Vector search matching or exceeding numpy performance

### Phase 7: CoreML Embedding Integration
**Goal:** Neural Engine acceleration for embeddings in Rust

| Task | Effort | Priority |
|------|--------|----------|
| CoreML model conversion (nomic → mlpackage) | 4h | P0 |
| coreml-rs bindings setup | 3h | P0 |
| Tokenizer in Rust (tokenizers crate) | 3h | P0 |
| CoreMLEmbedder implementation | 4h | P0 |
| Fallback to CPU (candle) | 4h | P1 |
| Batch embedding with progress | 2h | P0 |
| **Total** | **~20h** | |

**Architecture:**
```rust
pub enum EmbeddingBackend {
    CoreML(CoreMLEmbedder),    // Apple Neural Engine
    Candle(CandleEmbedder),    // CPU/Metal fallback
}

impl EmbeddingBackend {
    pub fn embed_query(&self, text: &str) -> Vec<f32>;
    pub fn embed_batch(&self, texts: &[String], progress: impl Fn(usize)) -> Vec<Vec<f32>>;
}
```

**Deliverable:** <10ms query embedding on Apple Silicon

### Phase 8: Rust CLI
**Goal:** Full Rust CLI replacing Python entirely

| Task | Effort | Priority |
|------|--------|----------|
| clap CLI structure | 3h | P0 |
| `readwise sync` (Readwise API client) | 4h | P0 |
| `readwise list` with FTS + semantic | 3h | P0 |
| `readwise auth` token management | 2h | P0 |
| `readwise reindex` | 2h | P0 |
| `readwise export` (Markdown) | 3h | P1 |
| Config file (TOML) handling | 2h | P0 |
| Rich terminal output (indicatif, comfy-table) | 3h | P1 |
| JSON output mode | 1h | P0 |
| Error handling + user-friendly messages | 2h | P0 |
| **Total** | **~25h** | |

**CLI structure:**
```
readwise
├── auth <token>           # Store API token
├── sync                   # Sync with Readwise API
│   ├── --pull-only
│   ├── --push-only
│   └── --force
├── list                   # Search highlights
│   ├── --search <query>
│   ├── --semantic / -s
│   ├── --category
│   ├── --book-id
│   ├── --since
│   ├── --limit
│   └── --format json|table
├── get <id>               # Get single highlight
├── books                  # List books
├── reindex                # Rebuild indexes
│   ├── --fts
│   └── --embeddings
├── export <dir>           # Markdown export
└── info                   # Version, paths, stats
```

**Deliverable:** Fully functional Rust CLI, single binary distribution

### Phase 9: Polish + Distribution
**Goal:** Production-ready release

| Task | Effort | Priority |
|------|--------|----------|
| CI/CD for Rust builds (GitHub Actions) | 3h | P0 |
| Cross-compilation (x86_64, aarch64) | 2h | P1 |
| Binary signing (macOS) | 2h | P1 |
| Homebrew formula | 2h | P1 |
| Migration tool (Python DB → Rust DB) | 3h | P0 |
| Documentation | 3h | P0 |
| Benchmarks + performance docs | 2h | P1 |
| **Total** | **~17h** | |

**Distribution:**
```bash
# Homebrew (macOS)
brew install readwise-tool

# Cargo (cross-platform)
cargo install readwise-tool

# Direct download
curl -L https://github.com/.../releases/latest/download/readwise-darwin-arm64 -o readwise
```

**Deliverable:** Single binary, zero dependencies, <5ms startup

---

## Implementation Summary

| Phase | Branch | Effort | Cumulative |
|-------|--------|--------|------------|
| Phase 1: Python Core | feature/search-v2-python | ~14h | 14h |
| Phase 2: Python Perf | feature/search-v2-python | ~15h | 29h |
| Phase 3: Python Daemon | feature/search-v2-python | ~11h | 40h |
| Phase 4: Python CoreML | feature/search-v2-python | ~12h | 52h |
| Phase 5: Rust Setup | feature/search-v2-rust | ~12h | 64h |
| Phase 6: Rust Vectors | feature/search-v2-rust | ~16h | 80h |
| Phase 7: Rust CoreML | feature/search-v2-rust | ~20h | 100h |
| Phase 8: Rust CLI | feature/search-v2-rust | ~25h | 125h |
| Phase 9: Rust Polish | feature/search-v2-rust | ~17h | 142h |

**Total: ~142 hours across both implementations**

---

## Final Performance Targets

| Metric | Python Version | Rust Version |
|--------|---------------|--------------|
| CLI startup | ~500ms | **<5ms** |
| FTS search (200K) | <10ms | **<3ms** |
| Semantic search (warm) | <25ms | **<12ms** |
| Semantic search (cold) | ~3s | **<200ms** |
| Binary size | ~2GB (with deps) | **<50MB** |
| Memory baseline | ~200MB | **<20MB** |
| Storage (200K, quantized) | ~230MB | **<100MB** |

---

## 8. Future Considerations

### 8.1 Potential Enhancements

- **Hybrid search**: Combine FTS5 BM25 and semantic scores with configurable weights
- **Field boosting**: Weight title/source matches higher than body
- **Faceted search**: Return category/source aggregations with result counts
- **Search history**: Remember and suggest past queries
- **Incremental embedding**: Only re-embed changed text (track text hash)
- **Batch daemon requests**: Queue multiple queries for throughput

### 8.2 Alternative Implementations

- **sqlite-vec extension**: Native vector operations in SQLite (simpler than mmap, but native dependency)
- **ONNX Runtime**: Smaller embedding runtime than torch (~200MB vs ~2GB)
- **Rust/Go core**: Could provide 10x startup improvement, marginal search improvement
- **MLX**: Apple's ML framework, potentially better M-chip integration than PyTorch MPS

### 8.3 Scaling Beyond 1M Highlights

If the dataset grows beyond 1M highlights:

| Component | Current Design | Scaling Solution |
|-----------|---------------|------------------|
| Vector search | Brute force O(n) | HNSW index (hnswlib, usearch) |
| Storage | Single mmap file | Sharded files by date/category |
| FTS5 | Single table | Partitioned by date range |
| Daemon | Single process | Worker pool |

---

## 8. Appendix

### 8.1 FTS5 Query Syntax Examples

```bash
# Simple word search
readwise list --search "productivity"

# Phrase search
readwise list --search '"deep work"'

# Boolean AND
readwise list --search "productivity AND habits"

# Boolean OR
readwise list --search "productivity OR efficiency"

# NOT
readwise list --search "productivity NOT morning"

# Prefix matching
readwise list --search "learn*"

# Combined
readwise list --search '"deep work" AND focus*'
```

### 8.2 Semantic Search Examples

```bash
# Find conceptually similar content
readwise list --search "how to be more productive" --semantic

# With filters
readwise list --search "mindfulness practices" --semantic --category books

# More results
readwise list --search "startup advice" --semantic --top-k 50
```

### 9.3 Python Dependencies

```toml
[project]
dependencies = [
    "typer>=0.9.0",
    "httpx>=0.27.0",
    "pydantic>=2.0",
    "rich>=13.0",
    "jinja2>=3.1",
    "sentence-transformers>=2.2.0",
    "tqdm>=4.65.0",
    "numpy>=1.24.0",
]
```

### 9.4 Rust Dependencies

```toml
[package]
name = "readwise-tool"
version = "0.1.0"
edition = "2021"

[dependencies]
# CLI
clap = { version = "4", features = ["derive"] }
indicatif = "0.17"           # Progress bars
comfy-table = "7"            # Table output
colored = "2"                # Terminal colors

# Storage
arrow = "53"                 # Arrow format
parquet = { version = "53", features = ["zstd"] }
tantivy = "0.22"             # Full-text search

# Embeddings
tokenizers = "0.20"          # HuggingFace tokenizers
coreml = "0.1"               # CoreML bindings (macOS)
candle-core = "0.8"          # Fallback inference
candle-transformers = "0.8"

# Networking
reqwest = { version = "0.12", features = ["json", "rustls-tls"] }
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }

# Serialization
serde = { version = "1", features = ["derive"] }
serde_json = "1"
toml = "0.8"

# Utilities
thiserror = "2"              # Error handling
chrono = { version = "0.4", features = ["serde"] }
directories = "5"            # XDG paths
rayon = "1.10"               # Parallel iterators

[target.'cfg(target_os = "macos")'.dependencies]
metal = "0.29"               # Metal GPU (fallback)

[dev-dependencies]
criterion = "0.5"            # Benchmarks
tempfile = "3"

[profile.release]
lto = true                   # Link-time optimization
codegen-units = 1            # Better optimization
strip = true                 # Strip symbols
```

### 9.5 Rust Crate Rationale

| Crate | Purpose | Why This One |
|-------|---------|--------------|
| **clap** | CLI parsing | De facto standard, derive macros |
| **tantivy** | Full-text search | Rust's Lucene, very fast |
| **arrow/parquet** | Columnar storage | Apache official, zero-copy |
| **tokenizers** | Text tokenization | HuggingFace official, fast |
| **candle** | ML inference | HuggingFace Rust, Metal support |
| **reqwest** | HTTP client | Async, rustls for TLS |
| **indicatif** | Progress bars | Best in class for Rust |
| **rayon** | Parallelism | Easy data parallelism |
