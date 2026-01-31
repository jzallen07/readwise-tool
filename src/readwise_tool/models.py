"""Pydantic models for Readwise API responses and internal data structures."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Tag(BaseModel):
    """A tag associated with a highlight."""

    id: int | None = None
    name: str


class Highlight(BaseModel):
    """A single highlight from Readwise."""

    id: int
    text: str
    note: str | None = None
    location: int | None = None
    location_type: str | None = None
    color: str | None = None
    highlighted_at: datetime | None = None
    url: str | None = None
    updated: datetime | None = None
    tags: list[Tag] = Field(default_factory=list)
    book_id: int | None = None


class Book(BaseModel):
    """A book/source from Readwise."""

    id: int
    title: str
    author: str | None = None
    category: str | None = None
    source: str | None = None
    source_url: str | None = None
    cover_image_url: str | None = None
    num_highlights: int | None = None
    last_highlight_at: datetime | None = None
    updated: datetime | None = None
    highlights: list[Highlight] = Field(default_factory=list)


class ExportPage(BaseModel):
    """A page of results from the Readwise export API."""

    model_config = ConfigDict(populate_by_name=True)

    count: int
    next_page_cursor: int | str | None = Field(None, alias="nextPageCursor")
    results: list[Book]


class SyncState(BaseModel):
    """Tracks sync progress and state."""

    last_sync_at: datetime | None = None
    last_cursor: str | None = None
    sync_in_progress: bool = False


class PendingChange(BaseModel):
    """A local change pending push to Readwise."""

    id: int
    highlight_id: int
    change_type: str  # 'update', 'create', 'delete'
    field_name: str | None = None
    old_value: str | None = None
    new_value: str | None = None
    created_at: datetime
    pushed_at: datetime | None = None


class HighlightWithBook(BaseModel):
    """A highlight with its associated book metadata."""

    id: int
    text: str
    note: str | None = None
    location: int | None = None
    location_type: str | None = None
    color: str | None = None
    highlighted_at: datetime | None = None
    url: str | None = None
    updated_at: datetime | None = None
    tags: list[str] = Field(default_factory=list)
    pending_changes: bool = False
    book: dict[str, Any] | None = None


class ListResponse(BaseModel):
    """Response format for list commands."""

    highlights: list[HighlightWithBook]
    total: int
    limit: int
    offset: int


class BooksResponse(BaseModel):
    """Response format for books command."""

    books: list[Book]
    total: int


class StatusResponse(BaseModel):
    """Response format for status command."""

    last_sync_at: datetime | None = None
    pending_changes_count: int = 0
    total_highlights: int = 0
    total_books: int = 0
    sync_in_progress: bool = False
    database_path: str = ""


class CreateHighlightRequest(BaseModel):
    """Request to create a new highlight."""

    text: str
    title: str
    author: str | None = None
    source_url: str | None = None
    source_type: str | None = None
    category: str | None = None
    note: str | None = None
    location: int | None = None
    location_type: str | None = None
    highlighted_at: datetime | None = None
